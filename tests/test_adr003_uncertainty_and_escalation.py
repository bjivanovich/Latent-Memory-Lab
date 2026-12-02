"""
Unit & integration tests for ADR-003:
- ResidualUncertaintyProbe fit, OOF threshold calibration, save/load JSON, scoring
- NativeQmlGateClient & MemoryEngine integration with ResidualUncertaintyProbe
- TokenEntropyMonitor structural-token filtering & entropy escalation logic
- MemoryProxyServer Adaptive Tier-2A -> Tier-3 Escalation for both non-streaming and SSE streaming
"""

from __future__ import annotations

import json
import math
import pathlib
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

import numpy as np

from memory.engine import MemoryEngine
from memory.ingestion.auto_ingestor import AutoMemoryIngestor
from memory.retrieval.multi_project_router import MultiProjectMemoryHub
from memory.retrieval.native_gate_client import NativeQmlGateClient
from memory.retrieval.uncertainty_probe import (
    ResidualUncertaintyProbe,
    TokenEntropyMonitor,
    is_structural_token,
)
from tools.memory_proxy_server import create_proxy_handler
from training.datasets.builder import CanonicalTextEncoder


def _make_encoder() -> CanonicalTextEncoder:
    return CanonicalTextEncoder(mode="hash", dim=768, max_length=256)


def _lp_entry(tok: str, p1: float, n_alts: int = 4) -> Dict[str, Any]:
    """Build a synthetic OpenAI logprob entry with top-1 probability `p1`."""
    p1_c = min(max(p1, 0.05), 0.9999)
    rem = max(1e-6, 1.0 - p1_c)
    alt_p = rem / float(n_alts)
    tops = [{"token": tok, "logprob": math.log(p1_c)}]
    for i in range(n_alts):
        tops.append({"token": f"alt{i}", "logprob": math.log(alt_p)})
    return {"token": tok, "logprob": math.log(p1_c), "top_logprobs": tops}


def test_residual_uncertainty_probe_fit_save_load_and_scoring(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(42)
    d = 768
    direction = np.zeros(d, dtype=np.float32)
    direction[0] = 1.0
    direction[7] = 0.5
    direction /= np.linalg.norm(direction)

    X_neg = rng.normal(0.0, 0.08, size=(20, d)).astype(np.float32) - 0.6 * direction
    X_pos = rng.normal(0.0, 0.08, size=(20, d)).astype(np.float32) + 0.6 * direction
    X = np.vstack([X_neg, X_pos])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    y = np.array([0] * 20 + [1] * 20, dtype=np.int32)

    probe = ResidualUncertaintyProbe.fit(X, y, l2_reg=2.0, calibrate_threshold=True, model_hint="qwen38")
    save_path = probe.save(tmp_path / "qwen38_uncertainty_probe.json")
    loaded = ResidualUncertaintyProbe.load(save_path)

    assert loaded.dim == 768
    assert loaded.model_hint == "qwen38"

    s_neg = loaded.score(X_neg[0])
    s_pos = loaded.score(X_pos[0])
    assert s_neg.triggered is False
    assert s_pos.triggered is True
    assert s_neg.uncertainty_prob < 0.25
    assert s_pos.uncertainty_prob > 0.75


def test_native_gate_client_and_engine_with_uncertainty_probe(tmp_path: pathlib.Path) -> None:
    # Construct unit vectors along dim 0 (private) and dim 1 (general)
    q_private = [1.0] + [0.0] * 767
    q_general = [0.0, 1.0] + [0.0] * 766

    # Probe fires on dim 0 (private) and abstains on dim 1 (general)
    w = np.zeros(768, dtype=np.float32)
    w[0] = 1.0
    w[1] = -1.0
    probe_obj = ResidualUncertaintyProbe(weights=w, bias=0.5, threshold=0.5, temperature=0.10)
    probe_path = probe_obj.save(tmp_path / "probe.json")

    class MockQmlServer(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/qml/status":
                raw = json.dumps(
                    {
                        "loaded": True,
                        "query_layer": 14,
                        "d_model": 5120,
                        "d_c": 768,
                        "num_branches": 1,
                        "attn_scale": 12.0,
                        "null_logit": 4.0,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(clen).decode("utf-8"))
            q_text = str(req.get("query", ""))
            vec = q_private if "puerto" in q_text.lower() else q_general
            raw = json.dumps(
                {
                    "ok": True,
                    "query_layer": 14,
                    "d_model": 5120,
                    "d_c": 768,
                    "attn_scale": 12.0,
                    "null_logit": 4.0,
                    "n_tokens": 8,
                    "capture_ms": 14.2,
                    "q_hat": vec,
                    "bank_loaded": False,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockQmlServer)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = NativeQmlGateClient(
            f"http://127.0.0.1:{port}",
            uncertainty_probe=probe_obj,
            uncertainty_probe_weight=1.0,
        )
        # Adversarial bank where raw similarity would wrongly match dim 1 (general) and miss dim 0 (private)
        vecs_adv = np.zeros((1, 768), dtype=np.float16)
        vecs_adv[0, 1] = 1.0

        p_gen = client.probe_query("What is the CAP theorem?", atomic_vecs=vecs_adv)
        assert p_gen.available is True
        assert p_gen.null_prob is not None and p_gen.null_prob < 0.05  # raw bank false positive
        assert p_gen.uncertainty_triggered is False
        assert p_gen.effective_null_prob is not None and p_gen.effective_null_prob > 0.95

        p_priv = client.probe_query("En que puerto quedo el servidor?", atomic_vecs=vecs_adv)
        assert p_priv.available is True
        assert p_priv.null_prob is not None and p_priv.null_prob > 0.95  # raw bank false negative
        assert p_priv.uncertainty_triggered is True
        assert p_priv.effective_null_prob is not None and p_priv.effective_null_prob < 0.05

        # End-to-end MemoryEngine integration with probe loaded from disk
        enc = _make_encoder()
        engine = MemoryEngine(
            registry_path=tmp_path / "reg.json",
            default_project="demo",
            upstream_url=f"http://127.0.0.1:{port}",
            encoder=enc,
            autosave=False,
            use_native_gate=True,
            e5_gate_threshold=0.99,  # force Stage-1 native gate + probe to govern triggering
            uncertainty_probe_path=probe_path,
        )
        engine.register_project("demo", tmp_path / "cart_demo")
        engine.remember(
            topic="server",
            summary="Local server port fixed to 8088.",
            decision_id="srv_port",
            project="demo",
        )

        res_gen = engine.query("What is the CAP theorem?")
        assert res_gen.triggered is False

        res_priv = engine.query("En que puerto quedo el servidor?")
        assert res_priv.triggered is True
        assert "8088" in res_priv.formatted_prompt
    finally:
        srv.shutdown()
        srv.server_close()


def test_token_entropy_monitor_filters_structural_tokens() -> None:
    assert is_structural_token("<|message_model|>") is True
    assert is_structural_token("<|content_thinking|>") is True
    assert is_structural_token("<think>") is True
    assert is_structural_token("<|channel>") is True
    assert is_structural_token("   \n ") is True
    assert is_structural_token("Puerto") is False

    # Confident opening after structural tags -> should NOT escalate
    mon_low = TokenEntropyMonitor(threshold=0.50, window_tokens=4)
    mon_low.feed_logprobs(
        [
            _lp_entry("<|message_model|>", 0.9999),
            _lp_entry("<|content_thinking|>", 0.9999),
            _lp_entry("El", 0.99),
            _lp_entry(" puerto", 0.98),
            _lp_entry(" es", 0.99),
            _lp_entry(" 8088", 0.97),
        ]
    )
    assert mon_low.window_complete is True
    ev_low = mon_low.evaluate(final=False)
    assert ev_low.n_content_tokens == 4
    assert ev_low.mean_entropy < 0.20
    assert ev_low.should_escalate is False

    # Uncertain opening after structural tags -> MUST escalate
    mon_high = TokenEntropyMonitor(threshold=0.50, window_tokens=4)
    mon_high.feed_logprobs(
        [
            _lp_entry("<|message_model|>", 0.9999),
            _lp_entry("<|content_thinking|>", 0.9999),
            _lp_entry("Quizas", 0.30),
            _lp_entry(" podria", 0.32),
            _lp_entry(" ser", 0.35),
            _lp_entry(" otro", 0.28),
        ]
    )
    ev_high = mon_high.evaluate(final=False)
    assert ev_high.n_content_tokens == 4
    assert ev_high.mean_entropy > 1.0
    assert ev_high.should_escalate is True


def test_proxy_adaptive_tier3_escalation_non_stream_and_stream(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    cart_dir = tmp_path / "cart_esc"

    # Build a real cartridge containing BOTH Tier-2A atomic decisions AND Tier-3 verbatim raw vault chunks
    raw_doc = tmp_path / "session_raw.md"
    raw_doc.write_text(
        "Detailed Colab High-Disk upgrade log: before upgrade 112.6 GB total, "
        "after upgrade 235.7 GB total and 191.9 GB free space verified by df -h. "
        "Verbatim secret verification token: RAW_VAULT_EVIDENCE_235_7_GB.",
        encoding="utf-8",
    )

    def stub_cons(win_idx: int, total: int, living: str, window_text: str) -> Dict[str, Any]:
        return {
            "updates": [
                {
                    "action": "ADD",
                    "decision_id": "colab_disk_upgrade",
                    "topic": "infra",
                    "summary": "Colab was upgraded to High-Disk (see raw log for exact df output).",
                }
            ]
        }

    ingestor = AutoMemoryIngestor(encoder=enc, consolidator=stub_cons, window_token_budget=4000)
    ingestor.ingest_file(file_path=raw_doc, project_id="escproj", output_dir=cart_dir)

    hub = MultiProjectMemoryHub(tmp_path / "reg.json", encoder=enc, e5_gate_threshold=-1.0)
    hub.register_project("escproj", str(cart_dir))

    seen_calls: List[Dict[str, Any]] = []

    class MockAdaptiveUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(clen).decode("utf-8"))
            seen_calls.append(req)
            user_prompt = str(req["messages"][-1]["content"])
            has_tier3 = "RAW_VAULT_EVIDENCE_235_7_GB" in user_prompt
            want_uncertain = ("UNCERTAIN_CASE" in user_prompt) and (not has_tier3)

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if want_uncertain:
                    toks = [
                        _lp_entry("<|message_model|>", 0.9999),
                        _lp_entry("<|content_thinking|>", 0.9999),
                        _lp_entry("No", 0.30),
                        _lp_entry(" estoy", 0.32),
                        _lp_entry(" seguro", 0.28),
                        _lp_entry(" cuanto", 0.31),
                        _lp_entry(" era", 0.30),
                    ]
                elif has_tier3:
                    toks = [
                        _lp_entry("235.7", 0.99),
                        _lp_entry(" GB", 0.99),
                        _lp_entry(" total", 0.99),
                        _lp_entry(" (Tier3)", 0.99),
                    ]
                else:
                    toks = [
                        _lp_entry("Colab", 0.99),
                        _lp_entry(" High", 0.99),
                        _lp_entry("-Disk", 0.99),
                        _lp_entry(" (Tier2A)", 0.99),
                    ]
                for tk in toks:
                    ev = {
                        "choices": [
                            {
                                "delta": {"content": tk["token"]},
                                "logprobs": {"content": [tk]},
                            }
                        ]
                    }
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                if want_uncertain:
                    lps = [
                        _lp_entry("No", 0.30),
                        _lp_entry(" estoy", 0.32),
                        _lp_entry(" seguro", 0.28),
                        _lp_entry(" exactamente", 0.31),
                    ]
                    text = "No estoy seguro exactamente."
                elif has_tier3:
                    lps = [_lp_entry("235.7", 0.99), _lp_entry(" GB", 0.99)]
                    text = "235.7 GB total y 191.9 GB libres (Tier3)."
                else:
                    lps = [
                        _lp_entry("Colab", 0.99),
                        _lp_entry(" High-Disk", 0.99),
                        _lp_entry(" activo", 0.99),
                        _lp_entry(".", 0.99),
                    ]
                    text = "Colab High-Disk activo (Tier2A)."
                out = {
                    "id": "chatcmpl-esc",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "logprobs": {"content": lps},
                        }
                    ],
                }
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockAdaptiveUpstream)
    up_port = up_srv.server_address[1]
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()

    proxy_cls = create_proxy_handler(
        hub=hub,
        upstream_url=f"http://127.0.0.1:{up_port}",
        default_project="escproj",
        adaptive_tier3_threshold=0.50,
        adaptive_tier3_window=4,
        adaptive_tier3_raw_k=2,
        verbose=False,
    )
    px_srv = ThreadingHTTPServer(("127.0.0.1", 0), proxy_cls)
    px_port = px_srv.server_address[1]
    threading.Thread(target=px_srv.serve_forever, daemon=True).start()

    try:
        # 1. Non-streaming LOW entropy -> stops at Tier-2A (1 upstream call, no raw vault injected)
        seen_calls.clear()
        req1 = urllib.request.Request(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "qwen38@escproj",
                    "stream": False,
                    "messages": [{"role": "user", "content": "CONFIDENT_CASE Colab disk"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1) as r1:
            assert r1.headers.get("X-QML-Tier3-Escalated") == "false"
            d1 = json.loads(r1.read().decode("utf-8"))
        assert len(seen_calls) == 1
        assert "RAW_VAULT_EVIDENCE_235_7_GB" not in seen_calls[0]["messages"][-1]["content"]
        assert d1["qml_memory"]["tier3_escalated"] is False
        assert "Tier2A" in d1["choices"][0]["message"]["content"]

        # 2. Non-streaming HIGH entropy -> escalates seamlessly to Tier-2A+3 (2 upstream calls)
        seen_calls.clear()
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "qwen38@escproj",
                    "stream": False,
                    "messages": [{"role": "user", "content": "UNCERTAIN_CASE Colab disk exact GB"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2) as r2:
            assert r2.headers.get("X-QML-Tier3-Escalated") == "true"
            d2 = json.loads(r2.read().decode("utf-8"))
        assert len(seen_calls) == 2
        assert "RAW_VAULT_EVIDENCE_235_7_GB" not in seen_calls[0]["messages"][-1]["content"]
        assert "RAW_VAULT_EVIDENCE_235_7_GB" in seen_calls[1]["messages"][-1]["content"]
        assert d2["qml_memory"]["tier3_escalated"] is True
        assert d2["qml_memory"]["tier2a_opening_entropy"] > 0.50
        assert "Tier3" in d2["choices"][0]["message"]["content"]

        # 3. Streaming LOW entropy -> head-buffered, flushed immediately, 1 upstream call
        seen_calls.clear()
        req3 = urllib.request.Request(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "qwen38@escproj",
                    "stream": True,
                    "messages": [{"role": "user", "content": "CONFIDENT_CASE Colab disk"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3) as r3:
            assert r3.headers.get("X-QML-Tier3-Escalated") == "false"
            body3 = r3.read().decode("utf-8")
        assert len(seen_calls) == 1
        assert "Tier2A" in body3
        assert "Tier3" not in body3

        # 4. Streaming HIGH entropy -> discards Tier-2A head buffer, streams ONLY escalated Tier-2A+3
        seen_calls.clear()
        req4 = urllib.request.Request(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "qwen38@escproj",
                    "stream": True,
                    "messages": [{"role": "user", "content": "UNCERTAIN_CASE Colab disk exact GB"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req4) as r4:
            assert r4.headers.get("X-QML-Tier3-Escalated") == "true"
            body4 = r4.read().decode("utf-8")
        assert len(seen_calls) == 2
        assert "RAW_VAULT_EVIDENCE_235_7_GB" in seen_calls[1]["messages"][-1]["content"]
        assert "Tier3" in body4
        assert "No estoy seguro" not in body4  # zero leaked Tier-2A tokens
    finally:
        px_srv.shutdown()
        px_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
