"""
Live RTX 3090 End-to-End Smoke Test for ADR-003 in MemoryProxyServer:
- Native C++ /qml/gate + calibrated ResidualUncertaintyProbe (`uncertainty_probe_qwen38.json`)
- Adaptive Tier-2A -> Tier-3 Opening-Entropy Escalation (`adaptive_tier3_threshold=0.50`)
- Verified on real Qwen3.8-27B EXL3 4bpw (`llama-server.exe`) for both non-streaming and SSE streaming.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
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
from benchmarks.hybrid_memory.real_project_qa_50 import AUDIT_50_QUESTIONS
from memory.retrieval.multi_project_router import MultiProjectMemoryHub
from memory.retrieval.native_gate_client import NativeQmlGateClient
from memory.retrieval.uncertainty_probe import ResidualUncertaintyProbe
from tools.memory_proxy_server import create_proxy_handler


def _post_chat(
    proxy_url: str,
    query: str,
    stream: bool = False,
    max_tokens: int = 80,
) -> Tuple[Dict[str, str], str]:
    payload = {
        "model": "qwen38@step8",
        "stream": stream,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "system",
                "content": "Responde de forma directa y factual con el dato exacto en la primera frase.",
            },
            {"role": "user", "content": query},
        ],
    }
    req = urllib.request.Request(
        f"{proxy_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        body = resp.read().decode("utf-8", errors="replace")
        return hdrs, body


def _parse_sse_text(raw_sse: str) -> str:
    parts = []
    for line in raw_sse.splitlines():
        s = line.strip()
        if not s.startswith("data:"):
            continue
        d = s[5:].strip()
        if not d or d == "[DONE]":
            continue
        try:
            ev = json.loads(d)
            c = ((ev.get("choices") or [{}])[0].get("delta") or {}).get("content")
            if isinstance(c, str):
                parts.append(c)
        except Exception:
            pass
    return "".join(parts)


def main() -> None:
    profile = MODEL_PROFILES["qwen38"]
    probe_path = REPO_ROOT / "experiments/results/adr003_uncertainty_probe/probes/uncertainty_probe_qwen38.json"
    cart_dir = REPO_ROOT / "experiments/results/step8_deep_50"
    up_port = 18095
    up_url = f"http://127.0.0.1:{up_port}"

    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m",
        str(profile["gguf"]),
        "--host",
        "127.0.0.1",
        "--port",
        str(up_port),
        "--no-webui",
        "--parallel",
        "1",
        "--qml-weights",
        str(profile["adapter"]),
    ] + list(profile["extra_args"])

    out_dir = REPO_ROOT / "experiments/results/adr003_uncertainty_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_fh = (out_dir / "llama_server_live_e2e_qwen38.log").open("w", encoding="utf-8")

    print("[ADR-003 E2E] Launching Qwen3.8-27B llama-server...", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        wait_for_server(up_url, timeout_sec=180.0)
        print("[ADR-003 E2E] Server healthy. Starting MemoryProxyServer with probe + adaptive Tier-3...", flush=True)

        with tempfile.TemporaryDirectory() as tmp:
            reg_path = pathlib.Path(tmp) / "reg.json"
            hub = MultiProjectMemoryHub(reg_path)
            hub.register_project("step8", str(cart_dir), description="Step-8 real history")

            probe = ResidualUncertaintyProbe.load(probe_path)
            gate_client = NativeQmlGateClient(up_url, uncertainty_probe=probe, uncertainty_probe_weight=1.0)
            st = gate_client.check_status()
            assert st.get("loaded") is True, f"Native gate not loaded: {st}"

            proxy_cls = create_proxy_handler(
                hub=hub,
                upstream_url=up_url,
                default_project="step8",
                gate_client=gate_client,
                adaptive_tier3_threshold=0.50,
                adaptive_tier3_window=12,
                adaptive_tier3_raw_k=2,
                verbose=True,
            )
            px_srv = ThreadingHTTPServer(("127.0.0.1", 0), proxy_cls)
            px_port = px_srv.server_address[1]
            px_url = f"http://127.0.0.1:{px_port}"
            threading.Thread(target=px_srv.serve_forever, daemon=True).start()

            try:
                q_by_id = {q.qid: q.question_es for q in AUDIT_50_QUESTIONS}
                q_gen = "En nuestro servidor HTTP local, cual es la diferencia exacta entre responder 502 Bad Gateway y 503 Service Unavailable?"
                q_easy = q_by_id["q06_gguf_push_cascade"]
                q_hard = q_by_id["q01_colab_disk_upgrade"]

                results: Dict[str, Any] = {}

                # 1. Adversarial first-person general question -> Stage-1 probe abstains (0 tokens)
                h1, b1 = _post_chat(px_url, q_gen, stream=False)
                d1 = json.loads(b1)
                m1 = d1["qml_memory"]
                results["1_adv_general_abstention"] = {
                    "triggered": m1["triggered"],
                    "mem_tokens": m1["total_memory_tokens"],
                    "uncertainty_score": m1["uncertainty_score"],
                    "uncertainty_prob": m1["uncertainty_prob"],
                    "tier3_escalated": m1["tier3_escalated"],
                }
                print("[Case 1 - Adv General]:", results["1_adv_general_abstention"], flush=True)

                # 2. Clear project question -> Tier-2A only (no Tier-3 escalation)
                h2, b2 = _post_chat(px_url, q_easy, stream=False)
                d2 = json.loads(b2)
                m2 = d2["qml_memory"]
                results["2_clear_project_tier2a_only"] = {
                    "triggered": m2["triggered"],
                    "mem_tokens": m2["total_memory_tokens"],
                    "uncertainty_prob": m2["uncertainty_prob"],
                    "tier2a_opening_entropy": m2.get("tier2a_opening_entropy"),
                    "tier3_escalated": m2["tier3_escalated"],
                    "header_escalated": h2.get("x-qml-tier3-escalated"),
                    "answer_preview": d2["choices"][0]["message"]["content"][:140],
                }
                print("[Case 2 - Clear Project]:", results["2_clear_project_tier2a_only"], flush=True)

                # 3. High-entropy project question (non-stream) -> auto-escalates to Tier-2A+3
                h3, b3 = _post_chat(px_url, q_hard, stream=False)
                d3 = json.loads(b3)
                m3 = d3["qml_memory"]
                results["3_uncertain_project_non_stream_escalation"] = {
                    "triggered": m3["triggered"],
                    "tier2a_mem_tokens": m3.get("tier2a_memory_tokens"),
                    "final_mem_tokens": m3["total_memory_tokens"],
                    "uncertainty_prob": m3["uncertainty_prob"],
                    "tier2a_opening_entropy": m3.get("tier2a_opening_entropy"),
                    "tier3_escalated": m3["tier3_escalated"],
                    "header_escalated": h3.get("x-qml-tier3-escalated"),
                    "answer_preview": d3["choices"][0]["message"]["content"][:160],
                }
                print("[Case 3 - Escalated Non-Stream]:", results["3_uncertain_project_non_stream_escalation"], flush=True)

                # 4. High-entropy project question (SSE streaming) -> head-buffered escalation
                h4, b4 = _post_chat(px_url, q_hard, stream=True)
                s4_text = _parse_sse_text(b4)
                results["4_uncertain_project_sse_escalation"] = {
                    "header_triggered": h4.get("x-qml-memory-triggered"),
                    "header_mem_tokens": h4.get("x-qml-memory-tokens"),
                    "header_escalated": h4.get("x-qml-tier3-escalated"),
                    "answer_preview": s4_text[:160],
                }
                print("[Case 4 - Escalated SSE Stream]:", results["4_uncertain_project_sse_escalation"], flush=True)

                out_path = out_dir / "report_live_e2e_qwen38.json"
                out_path.write_text(json.dumps(results, indent=2, ensure_ascii=True), encoding="utf-8")
                print(f"[ADR-003 E2E] Saved report to {out_path}", flush=True)
            finally:
                px_srv.shutdown()
                px_srv.server_close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_fh.close()


if __name__ == "__main__":
    main()
