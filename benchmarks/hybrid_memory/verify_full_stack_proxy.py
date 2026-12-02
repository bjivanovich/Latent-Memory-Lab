"""
Full-Stack Live Proxy Verification on RTX 3090 (Tasks 1-5 unified):
  [Client] -> [MemoryProxyServer :8088 (Native C++ Gate + RRF + Auto-Save + CRUD)]
           -> [llama-server.exe :8080 (Qwen3.8-27B + --qml-weights qwen38-27b-l14-l16-v2-null.qmlw)]

Also verifies standalone import of `dist/unme_memory_sdk` outside `Qwen-Memory-Lab`.
Does NOT flush synthetic test turns into production cartridges (`unme`, `aibot`, `qwen_memory_lab`).
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import threading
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
from memory.retrieval.native_gate_client import NativeQmlGateClient
from tools.memory_proxy_server import create_proxy_handler
from training.datasets.builder import CanonicalTextEncoder


def _http_json(url: str, payload: Dict[str, Any] | None = None, timeout: int = 180) -> Tuple[int, Dict[str, Any]]:
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_sse(url: str, payload: Dict[str, Any], timeout: int = 180) -> Tuple[int, str, Dict[str, str]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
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
        return resp.status, "".join(pieces), headers


def main() -> None:
    out_dir = REPO_ROOT / "experiments/results/full_stack_proxy_verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    registry_path = REPO_ROOT / "experiments/results/cartridges_registry.json"
    weights_path = REPO_ROOT / "experiments/results/qwen38_dense_l16/adapter_v2_null/qwen38-27b-l14-l16-v2-null.qmlw"

    # 0. Verify standalone import of dist/unme_memory_sdk from C:\Windows\Temp (outside repo)
    sdk_dir = REPO_ROOT / "dist/unme_memory_sdk"
    sdk_check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, r'{sdk_dir}'); "
                "from memory.engine import MemoryEngine; "
                f"eng = MemoryEngine(r'{registry_path}', default_project='unme', encoder=None, use_native_gate=False); "
                "m = eng.get_manifest('unme'); "
                "print('SDK_OK', m['schema_version'], m['project_id'], m['tiers']['tier2a_atomic']['active_count'])"
            ),
        ],
        cwd=r"C:\Windows\Temp",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert sdk_check.returncode == 0 and "SDK_OK 1 unme" in sdk_check.stdout, (
        f"Standalone SDK check failed:\nSTDOUT: {sdk_check.stdout}\nSTDERR: {sdk_check.stderr}"
    )
    print(f"[FullStack] Standalone SDK check passed: {sdk_check.stdout.strip()}", flush=True)

    up_port = 8080
    proxy_port = 8088
    up_url = f"http://127.0.0.1:{up_port}"
    proxy_url = f"http://127.0.0.1:{proxy_port}"

    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m",
        str(MODEL_PROFILES["qwen38"]["gguf"]),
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
        "--qml-weights",
        str(weights_path),
    ]
    print(f"[FullStack] Starting llama-server (Qwen3.8-27B + --qml-weights) on {up_url}...", flush=True)
    log_fh = (out_dir / "llama_server_fullstack.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    proxy_srv = None

    try:
        wait_for_server(up_url, timeout_sec=180.0)
        _, qml_st = _http_json(f"{up_url}/qml/status")
        assert qml_st.get("loaded") is True
        print(
            f"[FullStack] Native C++ /qml/status OK: layer={qml_st['query_layer']} "
            f"d_model={qml_st['d_model']} tensor={qml_st['query_tensor']}",
            flush=True,
        )

        encoder = CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512)
        hub = MultiProjectMemoryHub(registry_path, encoder=encoder)
        writer = LiveSessionWriter(
            hub=hub,
            upstream_url=up_url,
            flush_token_threshold=99999,
            flush_turn_threshold=99,
            enabled=True,
        )
        gate_client = NativeQmlGateClient(up_url)
        gate_client.check_status()
        assert gate_client.is_available is True

        handler_cls = create_proxy_handler(
            hub=hub,
            upstream_url=up_url,
            default_project="unme",
            writer=writer,
            gate_client=gate_client,
            verbose=True,
        )
        proxy_srv = ThreadingHTTPServer(("127.0.0.1", proxy_port), handler_cls)
        threading.Thread(target=proxy_srv.serve_forever, daemon=True).start()

        # 1. Proxy /health
        c_h, health = _http_json(f"{proxy_url}/health")
        assert c_h == 200 and health["native_qml_gate"] is True and health["autosave_enabled"] is True
        print(f"[FullStack] Proxy /health OK: {health}", flush=True)

        # 2. Negative control on qwen38@unme -> Native C++ Gate + Dual Gate abstain (0 tokens)
        _, neg_resp = _http_json(
            f"{proxy_url}/v1/chat/completions",
            {
                "model": "qwen38@unme",
                "stream": False,
                "temperature": 0.0,
                "max_tokens": 120,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "user", "content": "En redes, cual es la diferencia principal entre TCP y UDP?"}
                ],
            },
        )
        neg_meta = neg_resp["qml_memory"]
        assert neg_meta["native_gate_used"] is True
        assert neg_meta["triggered"] is False
        assert neg_meta["total_memory_tokens"] == 0
        print(
            f"[FullStack] Negative control OK: triggered=False, mem_tok=0, "
            f"native_null_prob={neg_meta['native_gate_null_prob']} ({neg_meta['native_gate_ms']} ms)",
            flush=True,
        )

        # 3. Cross-project read-only query (unme -> linked qwen_memory_lab ADR-002)
        _, cross_resp = _http_json(
            f"{proxy_url}/v1/chat/completions",
            {
                "model": "qwen38@unme",
                "stream": False,
                "temperature": 0.0,
                "max_tokens": 220,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Segun ADR-002 de Qwen-Memory-Lab, cuales son las 3 etapas de la arquitectura de memoria "
                            "y cuanto tarda la restauracion nativa de KV cache en Inkling, Gyro-Coder y Qwen3.8?"
                        ),
                    }
                ],
            },
        )
        cross_meta = cross_resp["qml_memory"]
        cross_ans = cross_resp["choices"][0]["message"]["content"]
        assert cross_meta["native_gate_used"] is True
        assert cross_meta["triggered"] is True
        assert "qwen_memory_lab" in cross_meta["reference_projects_hit"]
        print(
            f"[FullStack] Linked read-only OK: triggered=True, refs={cross_meta['reference_projects_hit']}, "
            f"mem_tok={cross_meta['total_memory_tokens']}, native_gate={cross_meta['native_gate_ms']} ms\n"
            f"  Reply: {cross_ans[:220]!r}",
            flush=True,
        )

        # 4. Streaming SSE query on unme primary cartridge -> verifies SSE headers + live buffer capture
        c_s, sse_ans, sse_hdrs = _http_sse(
            f"{proxy_url}/v1/chat/completions",
            {
                "model": "qwen38@unme",
                "stream": True,
                "temperature": 0.0,
                "max_tokens": 160,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": "En unme, cual es nuestra politica de aislamiento de cartuchos entre proyectos?",
                    }
                ],
            },
        )
        assert c_s == 200 and sse_hdrs.get("x-qml-memory-triggered") == "true"
        _, buf_st = _http_json(f"{proxy_url}/memory/buffer?project=unme")
        assert buf_st["buffers"]["unme"]["buffered_turns"] == 3
        print(
            f"[FullStack] SSE streaming OK: triggered={sse_hdrs.get('x-qml-memory-triggered')}, "
            f"mem_tok={sse_hdrs.get('x-qml-memory-tokens')}, buffered_turns={buf_st['buffers']['unme']['buffered_turns']}\n"
            f"  Reply: {sse_ans[:180]!r}",
            flush=True,
        )

        report = {
            "status": "PASSED",
            "sdk_standalone_check": sdk_check.stdout.strip(),
            "native_qml_status": qml_st,
            "proxy_health": health,
            "negative_control": neg_meta,
            "linked_readonly_cross_project": {
                "meta": cross_meta,
                "reply": cross_ans,
            },
            "sse_streaming": {
                "headers": {
                    "x-qml-memory-triggered": sse_hdrs.get("x-qml-memory-triggered"),
                    "x-qml-memory-tokens": sse_hdrs.get("x-qml-memory-tokens"),
                },
                "buffered_turns": buf_st["buffers"]["unme"]["buffered_turns"],
                "reply": sse_ans,
            },
        }
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
        print("[FullStack] ALL CHECKS PASSED! Report saved.", flush=True)
    finally:
        if proxy_srv is not None:
            proxy_srv.shutdown()
            proxy_srv.server_close()
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_fh.close()


if __name__ == "__main__":
    main()
