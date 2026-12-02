"""
Task 4 Benchmark:
1. Validates the new native C++ `llama-server.exe` hooks (`--qml-weights`, `--qml-bank`,
   `GET /qml/status`, `POST /qml/gate`) live on RTX 3090 with Inkling 2 Mini.
2. Benchmarks Inkling 2 Mini (IQ4_XS, ~2.8 GB VRAM) as a fast low-VRAM background Step-B
   consolidator against real ADD / SUPERSEDE / APPEND_DETAIL windows (comparing speed & JSON
   fidelity against Qwen3.8-27B's 20.75s baseline).
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.hybrid_memory.long_doc_benchmark import (
    LLAMA_SERVER_EXE,
    MODEL_PROFILES,
    wait_for_server,
)
from memory.ingestion.auto_ingestor import LocalOpenAIConsolidator
from memory.retrieval.native_gate_client import NativeQmlGateClient


def _http_get(url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


CONSOLIDATION_CASES: List[Dict[str, Any]] = [
    {
        "name": "case1_supersede_port_db",
        "living_index": "(empty - no decisions recorded yet)",
        "window_text": (
            "### User (turn 1)\n"
            "Para el proyecto temp_live_test, decidimos usar el puerto 7777 en localhost y SQLite en modo WAL.\n"
            "### Assistant (turn 1)\n"
            "Confirmado: puerto 7777 y SQLite WAL.\n\n---\n\n"
            "### User (turn 2)\n"
            "Cambio de arquitectura definitivo: descartamos el puerto 7777 y SQLite WAL; "
            "a partir de hoy el servidor usa el puerto 9090 con DuckDB embebido.\n"
            "### Assistant (turn 2)\n"
            "Actualizado a puerto 9090 con DuckDB embebido."
        ),
        "must_contain": ["9090", "duckdb"],
    },
    {
        "name": "case2_supersede_existing_decision",
        "living_index": "- [cache_engine_v1] (caching) Cache backend runs Redis 7 on port 6379.",
        "window_text": (
            "### User (turn 1)\n"
            "Reemplazamos cache_engine_v1: migramos de Redis 7 a Valkey 8.0 en el puerto 6380 "
            "con politica LRU en cache/valkey_store.py para evitar problemas de licencia.\n"
            "### Assistant (turn 1)\n"
            "Listo, cache_engine_v1 queda reemplazado por Valkey 8.0 en puerto 6380 (cache/valkey_store.py)."
        ),
        "must_contain": ["valkey", "6380"],
    },
    {
        "name": "case3_multi_decision_extract",
        "living_index": "- [auth_jwt_v1] (auth) Tokens JWT usan HS256.",
        "window_text": (
            "### User (turn 1)\n"
            "Dos acuerdos clave hoy: primero, en auth_jwt_v1 cambiamos HS256 por EdDSA con rotacion cada 12h "
            "en security/jwt_signer.py; segundo, definimos que el build en Windows usa Ninja y MSVC 17.\n"
            "### Assistant (turn 1)\n"
            "Registrados ambos acuerdos: EdDSA 12h en security/jwt_signer.py y build Windows con Ninja + MSVC 17."
        ),
        "must_contain": ["eddsa", "ninja"],
    },
]


def main() -> None:
    out_dir = REPO_ROOT / "experiments/results/task4_native_gate_inkling"
    out_dir.mkdir(parents=True, exist_ok=True)

    inkling_cfg = MODEL_PROFILES["inkling"]
    weights_path = REPO_ROOT / "experiments/results/inkling_l5/adapter_v3_null/inkling-2-mini-l5-prelude-v3-null.qmlw"
    bank_path = REPO_ROOT / "experiments/results/step8_deep_50/stage1_gate_50/eval_memories.qmlm"
    npz_path = REPO_ROOT / "experiments/results/step8_deep_50/atomic_memory_bank.npz"
    port = 8091
    base_url = f"http://127.0.0.1:{port}"

    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m",
        str(inkling_cfg["gguf"]),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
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
        "--qml-bank",
        str(bank_path),
    ]
    print(f"[Task4] Starting Inkling 2 Mini llama-server with --qml-weights on {base_url}...", flush=True)
    log_fh = (out_dir / "llama_server_inkling.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        wait_for_server(base_url, timeout_sec=120.0)

        # 1. Verify GET /qml/status
        status = _http_get(f"{base_url}/qml/status")
        assert status.get("loaded") is True, f"/qml/status not loaded: {status}"
        print(f"[Task4] /qml/status OK: layer={status['query_layer']} d_model={status['d_model']} tensor={status['query_tensor']}", flush=True)

        # 2. Verify POST /qml/gate latency + null_prob separation on positive vs negative queries
        gate_tests = [
            ("pos_colab", "Que hiperparametros QLoRA exactos y precision BF16 se fijaron en Colab A100 para aibot?", True),
            ("pos_sqlite", "Cuantas filas tiene la tabla devices de phonedb.net en SQLite de aibot?", True),
            ("neg_git", "En Git estandar, cual es la diferencia principal entre git merge y git rebase?", False),
            ("neg_tcp", "Cual es la diferencia fundamental entre los protocolos TCP y UDP?", False),
        ]
        gate_results = []
        for name, q, is_pos in gate_tests:
            r = _http_post(f"{base_url}/qml/gate", {"query": q, "top_k": 3, "return_query_vec": True})
            assert r.get("ok") is True and len(r.get("q_hat", [])) == 768
            gate_results.append(
                {
                    "name": name,
                    "is_positive": is_pos,
                    "capture_ms": round(float(r["capture_ms"]), 2),
                    "null_prob": round(float(r.get("null_prob", 1.0)), 4),
                    "best_slot": r.get("best_slot"),
                    "best_prob": round(float(r.get("best_prob", 0.0)), 4),
                    "n_tokens": r.get("n_tokens"),
                }
            )
            print(
                f"  [Gate] {name:12s} | capture={r['capture_ms']:6.2f} ms | "
                f"null_prob={r.get('null_prob', 1.0):.4f} | best_slot={r.get('best_slot')} ({r.get('best_prob', 0.0):.3f})",
                flush=True,
            )

        # Also test NativeQmlGateClient wrapper (both C++ .qmlm bank AND live atomic_memory_bank.npz)
        import numpy as np
        with np.load(npz_path, allow_pickle=False) as b:
            atomic_vecs = b["vectors"].astype(np.float32)
        client = NativeQmlGateClient(base_url)
        assert client.is_available is True
        probe_cpp = client.probe_query(gate_tests[0][1])
        assert probe_cpp.available and probe_cpp.null_prob is not None
        probe_live_pos = client.probe_query(gate_tests[0][1], atomic_vecs=atomic_vecs)
        probe_live_neg = client.probe_query(gate_tests[2][1], atomic_vecs=atomic_vecs)
        assert probe_live_pos.available and probe_live_pos.null_prob is not None
        print(
            f"  [Client Live NPZ] pos_null={probe_live_pos.null_prob:.4f} (best_slot={probe_live_pos.best_slot}) | "
            f"neg_null={probe_live_neg.null_prob:.4f}",
            flush=True,
        )

        # 3. Benchmark Inkling 2 Mini as Step-B background consolidator
        consolidator = LocalOpenAIConsolidator(
            base_url=base_url,
            model="inkling-2-mini",
            temperature=0.0,
            max_tokens=1500,
            timeout_seconds=120.0,
            disable_thinking=True,
            max_retries=1,
        )
        consol_results = []
        for idx, case in enumerate(CONSOLIDATION_CASES):
            t0 = time.perf_counter()
            res = consolidator(idx, len(CONSOLIDATION_CASES), case["living_index"], case["window_text"])
            elapsed = round(time.perf_counter() - t0, 2)
            updates = res.get("updates", [])
            valid_json = isinstance(updates, list) and len(updates) > 0 and not res.get("parse_error")
            blob = json.dumps(updates, ensure_ascii=True).lower()
            hits = [k for k in case["must_contain"] if k in blob]
            consol_results.append(
                {
                    "name": case["name"],
                    "elapsed_sec": elapsed,
                    "valid_json": valid_json,
                    "num_updates": len(updates) if isinstance(updates, list) else 0,
                    "expected_hits": f"{len(hits)}/{len(case['must_contain'])}",
                    "hits": hits,
                    "parse_error": res.get("parse_error", ""),
                    "updates": updates,
                }
            )
            print(
                f"  [Inkling Consolidator] {case['name']:32s} | {elapsed:5.2f}s | "
                f"valid={valid_json} | updates={len(updates)} | facts={len(hits)}/{len(case['must_contain'])}",
                flush=True,
            )

        mean_ms = round(sum(x["capture_ms"] for x in gate_results) / len(gate_results), 2)
        mean_sec = round(sum(x["elapsed_sec"] for x in consol_results) / len(consol_results), 2)
        valid_rate = sum(1 for x in consol_results if x["valid_json"])
        total_facts_hit = sum(len(x["hits"]) for x in consol_results)
        total_facts = sum(len(c["must_contain"]) for c in CONSOLIDATION_CASES)

        report = {
            "qml_status": status,
            "native_gate_mean_ms": mean_ms,
            "native_gate_results": gate_results,
            "inkling_consolidator": {
                "mean_elapsed_sec": mean_sec,
                "qwen38_baseline_sec": 20.75,
                "speedup_vs_qwen38": round(20.75 / max(mean_sec, 0.01), 2),
                "valid_json_cases": f"{valid_rate}/{len(consol_results)}",
                "facts_recalled": f"{total_facts_hit}/{total_facts}",
                "cases": consol_results,
            },
        }
        (out_dir / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        print(
            f"[Task4] DONE! Native C++ /qml/gate mean={mean_ms} ms | "
            f"Inkling Step-B mean={mean_sec}s ({report['inkling_consolidator']['speedup_vs_qwen38']}x vs Qwen3.8 20.75s) | "
            f"JSON valid={valid_rate}/{len(consol_results)} | facts={total_facts_hit}/{total_facts}",
            flush=True,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_fh.close()


if __name__ == "__main__":
    main()
