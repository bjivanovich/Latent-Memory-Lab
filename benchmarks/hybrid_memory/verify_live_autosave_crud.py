"""
Live RTX 3090 End-to-End Verification for Tasks 1, 2, and 3:
- Task 1: Live Auto-Save (SSE streaming + non-streaming capture) & Pre-Compaction Flush
- Task 2: Controlled Forgetting, PINNED protection (403 -> 200), Inspect, Remember
- Task 3: Multi-Topic Query Decomposition + RRF over real multilingual-e5-base embeddings

Uses an isolated temporary cartridge under `experiments/results/live_autosave_verify/`
so existing project cartridges (`unme`, `qwen_memory_lab`, `aibot`) remain untouched.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from typing import Any, Dict, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.hybrid_memory.long_doc_benchmark import (
    LLAMA_SERVER_EXE,
    MODEL_PROFILES,
    wait_for_server,
)
from memory.ingestion.live_session_writer import LiveSessionWriter
from memory.retrieval.multi_project_router import MultiProjectMemoryHub
from tools.memory_proxy_server import create_proxy_handler
from training.datasets.builder import CanonicalTextEncoder


def _http_json(
    url: str,
    method: str = "GET",
    payload: Dict[str, Any] | None = None,
    timeout: int = 180,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        return exc.code, json.loads(body) if body else {}


def _http_sse(url: str, payload: Dict[str, Any], timeout: int = 180) -> Tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="ignore")
        pieces = []
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                d = line[5:].strip()
                if d and d != "[DONE]":
                    try:
                        ev = json.loads(d)
                        delta = (ev.get("choices") or [{}])[0].get("delta") or {}
                        if isinstance(delta.get("content"), str):
                            pieces.append(delta["content"])
                    except Exception:
                        pass
        return resp.status, "".join(pieces)


def main() -> None:
    out_root = REPO_ROOT / "experiments/results/live_autosave_verify"
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    cart_dir = out_root / "temp_live_test"
    reg_path = out_root / "temp_registry.json"

    up_port = 8089
    proxy_port = 8090
    up_url = f"http://127.0.0.1:{up_port}"
    proxy_url = f"http://127.0.0.1:{proxy_port}"

    model_cfg = MODEL_PROFILES["qwen38"]
    log_path = out_root / "llama_server_live_verify.log"
    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m",
        str(model_cfg["gguf"]),
        "--host",
        "127.0.0.1",
        "--port",
        str(up_port),
        "-ngl",
        "99",
        "-c",
        "8192",
        "-b",
        "2048",
        "-ub",
        "512",
        "--no-webui",
        "--parallel",
        "1",
    ]
    print(f"[LiveVerify] Starting llama-server (Qwen3.8-27B) on {up_url}...", flush=True)
    log_fh = open(log_path, "w", encoding="utf-8")
    srv_proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    proxy_server = None
    report: Dict[str, Any] = {"status": "started"}
    try:
        wait_for_server(up_url, timeout_sec=180.0)
        print("[LiveVerify] llama-server is healthy. Loading multilingual-e5-base + Proxy...", flush=True)

        encoder = CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512)
        hub = MultiProjectMemoryHub(reg_path, encoder=encoder)
        hub.register_project(
            "temp_live_test",
            str(cart_dir),
            description="Ephemeral live verification cartridge",
        )
        writer = LiveSessionWriter(
            hub=hub,
            upstream_url=up_url,
            flush_token_threshold=6000,
            flush_turn_threshold=8,
            enabled=True,
        )
        handler_cls = create_proxy_handler(
            hub=hub,
            upstream_url=up_url,
            default_project="temp_live_test",
            writer=writer,
            verbose=True,
        )
        proxy_server = ThreadingHTTPServer(("127.0.0.1", proxy_port), handler_cls)
        th = threading.Thread(target=proxy_server.serve_forever, daemon=True)
        th.start()

        # 1. Turn 1 via SSE Streaming (verifies live SSE capture)
        print("[LiveVerify] Turn 1 (SSE streaming): introducing port 7777 + SQLite WAL...", flush=True)
        c1, a1 = _http_sse(
            f"{proxy_url}/v1/chat/completions",
            {
                "model": "qwen38@temp_live_test",
                "stream": True,
                "temperature": 0.0,
                "max_tokens": 180,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Para el proyecto temp_live_test, decidimos usar el puerto 7777 en localhost "
                            "y base de datos SQLite en modo WAL para guardar sesiones. Confirma brevemente."
                        ),
                    }
                ],
            },
        )
        assert c1 == 200, f"Turn 1 failed with HTTP {c1}"
        _, buf1 = _http_json(f"{proxy_url}/memory/buffer?project=temp_live_test")
        assert buf1["buffers"]["temp_live_test"]["buffered_turns"] == 1
        print(f"[LiveVerify] Turn 1 SSE captured. Buffer turns=1. Reply: {a1[:100]!r}", flush=True)

        # 2. Turn 2 via Non-Streaming (superseding port 7777 + SQLite -> port 9090 + DuckDB)
        print("[LiveVerify] Turn 2 (non-streaming): superseding to port 9090 + DuckDB...", flush=True)
        c2, r2 = _http_json(
            f"{proxy_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "qwen38@temp_live_test",
                "stream": False,
                "temperature": 0.0,
                "max_tokens": 180,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Cambio de arquitectura definitivo en temp_live_test: descartamos el puerto 7777 "
                            "y SQLite WAL; a partir de hoy el servidor usa el puerto 9090 con DuckDB embebido. "
                            "Confirma brevemente."
                        ),
                    }
                ],
            },
        )
        assert c2 == 200, f"Turn 2 failed with HTTP {c2}"
        assert r2["qml_memory"]["autosave"]["buffered_turns"] == 2
        print("[LiveVerify] Turn 2 captured. Buffer turns=2.", flush=True)

        # 3. Pre-compaction Flush (Qwen3.8-27B consolidates live turns autonomously!)
        print("[LiveVerify] Calling POST /memory/flush (sync=true) -> Qwen3.8-27B consolidation...", flush=True)
        cf, flush_res = _http_json(
            f"{proxy_url}/memory/flush",
            method="POST",
            payload={"project": "temp_live_test", "sync": True},
        )
        assert cf == 200 and flush_res["status"] == "ok", f"Flush failed: {flush_res}"
        print(f"[LiveVerify] Flush OK: {flush_res}", flush=True)

        # 4. Inspect consolidated decisions
        ci, insp = _http_json(f"{proxy_url}/memory/inspect?project=temp_live_test&include_history=true")
        assert ci == 200 and insp["active_count"] >= 1, f"Inspect empty: {insp}"
        print(
            f"[LiveVerify] Active decisions ({insp['active_count']}): "
            f"{[d['decision_id'] for d in insp['decisions']]}",
            flush=True,
        )

        # 5. Turn 3 (Clean chat, 0 conversation history) -> verifies hot-reload & recall of 9090 + DuckDB
        print("[LiveVerify] Turn 3 (clean 0-history chat): querying active port & DB...", flush=True)
        c3, r3 = _http_json(
            f"{proxy_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "qwen38@temp_live_test",
                "stream": False,
                "temperature": 0.0,
                "max_tokens": 200,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": "En temp_live_test, que puerto y que motor de base de datos quedaron activos finalmente?",
                    }
                ],
            },
        )
        assert c3 == 200
        ans3 = r3["choices"][0]["message"]["content"]
        ans3_low = ans3.lower()
        assert r3["qml_memory"]["triggered"] is True, f"Memory did not trigger on Turn 3: {r3['qml_memory']}"
        assert "9090" in ans3_low and "duckdb" in ans3_low, f"Turn 3 missed 9090/DuckDB: {ans3}"
        print(f"[LiveVerify] Turn 3 recalled accurately! triggered=True | reply: {ans3[:160]!r}", flush=True)

        # 6. Pin + Protected Forget (403) + Unpin + Forget (200) on ALL active decisions
        first_id = insp["decisions"][0]["decision_id"]
        cp, pin_res = _http_json(
            f"{proxy_url}/memory/pin",
            method="POST",
            payload={"project": "temp_live_test", "decision_id": first_id, "pinned": True},
        )
        assert cp == 200 and pin_res["is_pinned"] is True

        cfg_block, block_res = _http_json(
            f"{proxy_url}/memory/forget",
            method="POST",
            payload={"project": "temp_live_test", "decision_id": first_id, "reason": "verify_protection"},
        )
        assert cfg_block == 403, f"Expected 403 on pinned forget, got {cfg_block}: {block_res}"
        print(f"[LiveVerify] PINNED protection verified (HTTP 403 on '{first_id}').", flush=True)

        # Unpin & forget all active decisions
        for d in insp["decisions"]:
            did = d["decision_id"]
            if did == first_id:
                _http_json(
                    f"{proxy_url}/memory/pin",
                    method="POST",
                    payload={"project": "temp_live_test", "decision_id": did, "pinned": False},
                )
            cfg_ok, _ = _http_json(
                f"{proxy_url}/memory/forget",
                method="POST",
                payload={"project": "temp_live_test", "decision_id": did, "reason": "verify_forget"},
            )
            assert cfg_ok == 200

        _, insp_after = _http_json(f"{proxy_url}/memory/inspect?project=temp_live_test&include_history=true")
        assert insp_after["active_count"] == 0
        assert insp_after["forgotten_count"] == len(insp["decisions"])
        print(
            f"[LiveVerify] Controlled forget verified: active=0, forgotten={insp_after['forgotten_count']}.",
            flush=True,
        )

        # 7. Multi-Topic RRF Live Check via /memory/remember + /memory/search (real E5-base)
        for did, top, summ in [
            ("dec_auth_live", "auth", "La autenticacion usa tokens JWT EdDSA firmados por Vault cada 12 horas."),
            ("dec_cache_live", "cache", "La cache distribuida corre sobre Valkey 8 en el puerto 6380 con politica LRU."),
            ("dec_deploy_live", "deploy", "El despliegue en produccion usa contenedores Podman detras de Caddy TLS."),
        ]:
            cr, _ = _http_json(
                f"{proxy_url}/memory/remember",
                method="POST",
                payload={"project": "temp_live_test", "topic": top, "decision_id": did, "summary": summ},
            )
            assert cr == 200

        cs, s_rrf = _http_json(
            f"{proxy_url}/memory/search",
            method="POST",
            payload={
                "project": "temp_live_test",
                "query": (
                    "Resumen completo de temp_live_test: como funciona la autenticacion JWT EdDSA con Vault, "
                    "que servidor y puerto usa la cache Valkey LRU y como se despliega con Podman y Caddy TLS?"
                ),
            },
        )
        assert cs == 200 and s_rrf["triggered"] is True
        rrf_ids = set(s_rrf["primary_atomic_ids"])
        assert {"dec_auth_live", "dec_cache_live", "dec_deploy_live"}.issubset(rrf_ids), f"RRF missed: {rrf_ids}"
        print(f"[LiveVerify] Multi-topic RRF retrieved all 3 topics: {s_rrf['primary_atomic_ids']}", flush=True)

        report = {
            "status": "PASSED",
            "turn1_sse_buffered": True,
            "turn2_nonstream_buffered": True,
            "flush_result": flush_res,
            "consolidated_ids": [d["decision_id"] for d in insp["decisions"]],
            "turn3_triggered": r3["qml_memory"]["triggered"],
            "turn3_memory_tokens": r3["qml_memory"]["total_memory_tokens"],
            "turn3_retrieval_ms": r3["qml_memory"]["retrieval_ms"],
            "turn3_reply": ans3,
            "pinned_forget_http_code": cfg_block,
            "post_forget_active_count": insp_after["active_count"],
            "post_forget_forgotten_count": insp_after["forgotten_count"],
            "rrf_multi_topic_ids": s_rrf["primary_atomic_ids"],
        }
        (out_root / "verify_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        print("[LiveVerify] ALL CHECKS PASSED! Report saved.", flush=True)
    finally:
        if proxy_server is not None:
            proxy_server.shutdown()
            proxy_server.server_close()
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=15)
        except Exception:
            srv_proc.kill()
        log_fh.close()


if __name__ == "__main__":
    main()
