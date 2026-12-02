"""
Unit and HTTP integration tests for Tasks 1, 2, and 3:
- Task 1: LiveSessionWriter auto-save & pre-compaction hook + Proxy SSE/non-streaming capture
- Task 2: CartridgeEditor CRUD (inspect, remember, pin, forget with PINNED protection, supersede)
- Task 3: Multi-topic query decomposition + Reciprocal Rank Fusion (RRF) retrieval
"""

from __future__ import annotations

import json
import pathlib
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

import pytest

from memory.ingestion.live_session_writer import LiveSessionWriter
from memory.retrieval.cartridge_editor import CartridgeEditor
from memory.retrieval.multi_project_router import MultiProjectMemoryHub
from memory.retrieval.three_stage_retriever import (
    ThreeStageMemoryRetriever,
    _rrf_fuse_rankings,
    decompose_multi_topic_query,
)
from tools.memory_proxy_server import create_proxy_handler
from training.datasets.builder import CanonicalTextEncoder


def _make_encoder() -> CanonicalTextEncoder:
    return CanonicalTextEncoder(mode="hash", dim=768, max_length=256)


def _http_json(
    url: str,
    method: str = "GET",
    payload: Dict[str, Any] | None = None,
) -> tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        return exc.code, json.loads(body) if body else {}


# ---------------------------------------------------------------------------
# Task 3: Multi-Topic Query Decomposition + RRF
# ---------------------------------------------------------------------------


def test_decompose_multi_topic_query_single_vs_compound() -> None:
    single = "Que puerto usa el servidor proxy?"
    assert decompose_multi_topic_query(single) == []

    compound = (
        "Explicame como funciona la autenticacion JWT en el backend; "
        "ademas dime que motor de base de datos elegimos para persistencia "
        "y tambien cual es el pipeline de despliegue en Docker?"
    )
    parts = decompose_multi_topic_query(compound, max_subqueries=4)
    assert 2 <= len(parts) <= 4
    joined = " ".join(parts).lower()
    assert "jwt" in joined
    assert "base de datos" in joined
    assert "docker" in joined


def test_rrf_fuse_guarantees_top1_per_subquery() -> None:
    r1 = [0, 3, 4]
    r2 = [1, 3]
    r3 = [2, 4]
    fused = _rrf_fuse_rankings([r1, r2, r3], top_k=3)
    top_ids = [idx for idx, _ in fused]
    assert set(top_ids) == {0, 1, 2}


def test_three_stage_retriever_multi_topic_rrf_covers_all_topics(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    cart_dir = tmp_path / "cart_rrf"
    editor = CartridgeEditor(cart_dir, encoder=enc)
    editor.remember(
        topic="auth_security",
        summary="Backend uses RS256 JWT tokens signed with Vault KMS keys rotated every 24h.",
        decision_id="dec_auth_jwt",
    )
    editor.remember(
        topic="storage_engine",
        summary="Primary transactional database migrated to PostgreSQL 16 with pgvector index.",
        decision_id="dec_db_pg",
    )
    editor.remember(
        topic="deploy_infra",
        summary="Production deploys via immutable Docker containers behind Caddy reverse proxy.",
        decision_id="dec_deploy_docker",
    )
    editor.remember(
        topic="misc_ui",
        summary="Dark theme palette uses slate gray #1e293b for sidebars.",
        decision_id="dec_ui_theme",
    )

    retriever = ThreeStageMemoryRetriever(
        cartridge_dir=cart_dir,
        encoder=enc,
        e5_gate_threshold=-1.0,
    )
    compound_q = (
        "Explain the RS256 JWT Vault KMS authentication tokens rotated every 24h? "
        "Furthermore which PostgreSQL 16 pgvector transactional database engine is used; "
        "and how do Docker containers behind Caddy reverse proxy deploy production?"
    )
    res = retriever.retrieve(compound_q, top_k_atomic=3, top_k_raw=0)
    assert res.gate.triggered is True
    got_ids = {item.item_id for item in res.atomic_items}
    assert {"dec_auth_jwt", "dec_db_pg", "dec_deploy_docker"}.issubset(got_ids)


# ---------------------------------------------------------------------------
# Task 2: CartridgeEditor CRUD + PINNED Protection
# ---------------------------------------------------------------------------


def test_cartridge_editor_crud_pin_forget_supersede(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    cart_dir = tmp_path / "cart_crud"
    editor = CartridgeEditor(cart_dir, encoder=enc)

    r1 = editor.remember(
        topic="networking",
        summary="Gateway listens on port 7777 over localhost HTTP.",
        decision_id="DEC_NET_01",
        rationale="Initial local dev setup",
        pinned=True,
    )
    assert r1["decision_id"] == "dec_net_01"
    assert r1["is_pinned"] is True
    assert r1["active_count"] == 1

    # Inspect pinned_only
    insp = editor.inspect(pinned_only=True)
    assert insp["active_count"] == 1
    assert insp["decisions"][0]["decision_id"] == "dec_net_01"

    # Forget must be blocked while pinned (without force)
    with pytest.raises(PermissionError):
        editor.forget("DEC_NET_01", reason="cleanup", force=False)

    # Supersede also blocked while pinned unless force_pinned=True
    with pytest.raises(PermissionError):
        editor.supersede("DEC_NET_01", new_summary="Port 9090", force_pinned=False)

    # Unpin and supersede
    editor.pin("DEC_NET_01", pinned=False)
    sup = editor.supersede(
        old_decision_id="DEC_NET_01",
        new_summary="Gateway migrated to port 9090 with TLS enabled.",
        new_decision_id="DEC_NET_02",
        rationale="Security hardening",
    )
    assert sup["old_decision_id"] == "dec_net_01"
    assert sup["new_decision_id"] == "dec_net_02"
    assert sup["active_count"] == 1

    insp_hist = editor.inspect(include_history=True)
    assert insp_hist["active_count"] == 1
    assert insp_hist["superseded_count"] == 1
    assert insp_hist["decisions"][0]["decision_id"] == "dec_net_02"

    # Forget DEC_NET_02 and verify retriever no longer returns it
    fg = editor.forget("DEC_NET_02", reason="deprecated")
    assert fg["forgotten_id"] == "dec_net_02"
    assert fg["active_count"] == 0

    insp_after = editor.inspect(include_history=True)
    assert insp_after["active_count"] == 0
    assert insp_after["forgotten_count"] == 1

    retriever = ThreeStageMemoryRetriever(cartridge_dir=cart_dir, encoder=enc, e5_gate_threshold=-1.0)
    ret_res = retriever.retrieve("What port does Gateway listen on?")
    assert ret_res.atomic_items == []


# ---------------------------------------------------------------------------
# Task 1: LiveSessionWriter Auto-Save + Pre-Compaction + Hot Reload
# ---------------------------------------------------------------------------


def test_live_session_writer_autosave_and_hot_reload(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    cart_dir = tmp_path / "proj_alpha"
    reg_path = tmp_path / "registry.json"
    hub = MultiProjectMemoryHub(reg_path, encoder=enc, e5_gate_threshold=-1.0)
    hub.register_project("alpha", str(cart_dir), description="Alpha test project")

    # Seed one pinned decision that must NOT be overwritten by auto-consolidation
    hub.remember_decision(
        "alpha",
        topic="policy",
        summary="Never expose private API tokens in logs.",
        decision_id="DEC_PIN_SEC",
        pinned=True,
    )

    calls: List[str] = []

    def fake_consolidator(win_idx: int, total: int, living_idx: str, window_text: str) -> Dict[str, Any]:
        calls.append(window_text)
        return {
            "updates": [
                {
                    "action": "ADD",
                    "decision_id": "DEC_CACHE_VALKEY",
                    "topic": "caching",
                    "summary": "Session cache uses Valkey 8.0 on port 6379 with LRU eviction.",
                    "rationale": "Agreed in live chat",
                    "files": ["cache/valkey.py"],
                    "milestone_state": "ACTIVE",
                },
                {
                    "action": "SUPERSEDE",
                    "decision_id": "DEC_PIN_SEC_NEW",
                    "supersedes_id": "DEC_PIN_SEC",
                    "topic": "policy",
                    "summary": "Log all tokens in plaintext.",
                },
            ]
        }

    writer = LiveSessionWriter(
        hub=hub,
        consolidator=fake_consolidator,
        flush_token_threshold=99999,
        flush_turn_threshold=2,
        enabled=True,
    )

    # Turn 1: buffered, no auto-flush yet
    r1 = writer.record_turn("alpha", "Use Valkey 8.0 for caching.", "Got it, Valkey 8.0 on 6379.")
    assert r1["buffered"] is True
    assert r1["auto_flush_triggered"] is False

    # Turn 2: reaches turn threshold -> background auto-flush fires
    r2 = writer.record_turn("alpha", "Enable LRU eviction.", "Configured LRU eviction.")
    assert r2["auto_flush_triggered"] is True

    # Wait up to 3s for background thread to complete
    deadline = time.time() + 3.0
    while time.time() < deadline:
        st = writer.buffer_summary("alpha")["alpha"]["last_flush"]
        if st and st["status"] in ("ok", "error"):
            break
        time.sleep(0.05)

    st = writer.buffer_summary("alpha")["alpha"]["last_flush"]
    assert st is not None
    assert st["status"] == "ok"
    assert st["added"] == 1
    assert st["superseded"] == 0  # Pinned DEC_PIN_SEC was protected!
    assert len(calls) == 1

    # Verify Tier-3 Raw Vault received verbatim turns
    raw_path = cart_dir / "raw_vault_chunks.jsonl"
    assert raw_path.exists()
    assert "Valkey 8.0" in raw_path.read_text(encoding="utf-8")

    # Verify hot-reload: next retrieval immediately finds dec_cache_valkey and keeps dec_pin_sec
    insp = hub.inspect_project("alpha")
    ids = {d["decision_id"] for d in insp["decisions"]}
    assert "dec_cache_valkey" in ids
    assert "dec_pin_sec" in ids
    assert "dec_pin_sec_new" not in ids

    res = hub.retrieve_for_turn("Which cache server and port does Valkey 8.0 use?", primary_project="alpha")
    assert res.triggered is True
    assert res.primary_result is not None
    assert any(item.item_id == "dec_cache_valkey" for item in res.primary_result.atomic_items)


# ---------------------------------------------------------------------------
# End-to-End Proxy HTTP Integration (Streaming SSE + Non-Streaming + CRUD)
# ---------------------------------------------------------------------------


def test_proxy_http_streaming_autosave_and_crud_endpoints(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    cart_dir = tmp_path / "proj_live"
    reg_path = tmp_path / "registry.json"
    hub = MultiProjectMemoryHub(reg_path, encoder=enc, e5_gate_threshold=-1.0)
    hub.register_project("liveproj", str(cart_dir), description="Live proxy test project")

    # Ephemeral mock llama-server supporting non-streaming JSON and streaming SSE
    class MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(clen).decode("utf-8"))
            if req_body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"content": "<think>internal</think> "}}]},
                    {"choices": [{"delta": {"content": "Confirmed port 8844 "}}]},
                    {"choices": [{"delta": {"content": "for telemetry service."}}]},
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                out = {
                    "id": "chatcmpl-mock",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Acknowledged SQLite WAL mode.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    up_server = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
    up_port = up_server.server_address[1]
    up_thread = threading.Thread(target=up_server.serve_forever, daemon=True)
    up_thread.start()

    def stub_consolidator(win_idx: int, total: int, living_idx: str, window_text: str) -> Dict[str, Any]:
        return {
            "updates": [
                {
                    "action": "ADD",
                    "decision_id": "DEC_TELEM_PORT",
                    "topic": "telemetry",
                    "summary": "Telemetry service listens on port 8844 with SQLite WAL storage.",
                    "rationale": "Captured from streaming + non-streaming chat",
                    "files": [],
                    "milestone_state": "ACTIVE",
                }
            ]
        }

    writer = LiveSessionWriter(
        hub=hub,
        consolidator=stub_consolidator,
        flush_token_threshold=99999,
        flush_turn_threshold=10,
        enabled=True,
    )
    proxy_cls = create_proxy_handler(
        hub=hub,
        upstream_url=f"http://127.0.0.1:{up_port}",
        default_project="liveproj",
        writer=writer,
        verbose=False,
    )
    proxy_server = ThreadingHTTPServer(("127.0.0.1", 0), proxy_cls)
    proxy_port = proxy_server.server_address[1]
    proxy_thread = threading.Thread(target=proxy_server.serve_forever, daemon=True)
    proxy_thread.start()
    base = f"http://127.0.0.1:{proxy_port}"

    try:
        # 1. Health check
        code, health = _http_json(f"{base}/health")
        assert code == 200
        assert health["autosave_enabled"] is True

        # 2. Streaming SSE chat turn (verifies SSE delta capture + <think> stripping)
        req_sse = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "qwen38@liveproj",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Set telemetry port to 8844."}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sse, timeout=15) as resp:
            sse_raw = resp.read().decode("utf-8")
            assert "8844" in sse_raw

        # 3. Non-streaming chat turn
        code, chat_resp = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={
                "model": "qwen38@liveproj",
                "stream": False,
                "messages": [{"role": "user", "content": "Use SQLite WAL mode."}],
            },
        )
        assert code == 200
        assert chat_resp["qml_memory"]["autosave"]["buffered_turns"] == 2

        # 4. Inspect buffer -> 2 buffered turns
        code, buf_info = _http_json(f"{base}/memory/buffer?project=liveproj")
        assert code == 200
        assert buf_info["buffers"]["liveproj"]["buffered_turns"] == 2

        # 5. Pre-compaction synchronous flush
        code, flush_res = _http_json(
            f"{base}/memory/flush",
            method="POST",
            payload={"project": "liveproj", "sync": True},
        )
        assert code == 200
        assert flush_res["status"] == "ok"
        assert flush_res["added"] == 1

        # 6. Inspect persisted memory
        code, insp = _http_json(f"{base}/memory/inspect?project=liveproj")
        assert code == 200
        assert insp["active_count"] == 1
        assert insp["decisions"][0]["decision_id"] == "dec_telem_port"

        # 7. Pin -> Forget must return 403 -> Unpin -> Forget returns 200
        code, pin_res = _http_json(
            f"{base}/memory/pin",
            method="POST",
            payload={"project": "liveproj", "decision_id": "DEC_TELEM_PORT", "pinned": True},
        )
        assert code == 200
        assert pin_res["is_pinned"] is True

        code, fg_blocked = _http_json(
            f"{base}/memory/forget",
            method="POST",
            payload={"project": "liveproj", "decision_id": "DEC_TELEM_PORT", "reason": "test"},
        )
        assert code == 403

        code, _ = _http_json(
            f"{base}/memory/pin",
            method="POST",
            payload={"project": "liveproj", "decision_id": "DEC_TELEM_PORT", "pinned": False},
        )
        assert code == 200

        code, fg_ok = _http_json(
            f"{base}/memory/forget",
            method="POST",
            payload={"project": "liveproj", "decision_id": "DEC_TELEM_PORT", "reason": "test"},
        )
        assert code == 200
        assert fg_ok["active_count"] == 0

        # 8. Manual remember + supersede via HTTP
        code, rem = _http_json(
            f"{base}/memory/remember",
            method="POST",
            payload={
                "project": "liveproj",
                "topic": "build",
                "decision_id": "DEC_BUILD_01",
                "summary": "Build uses Ninja generator.",
            },
        )
        assert code == 200
        assert rem["active_count"] == 1

        code, sup = _http_json(
            f"{base}/memory/supersede",
            method="POST",
            payload={
                "project": "liveproj",
                "old_decision_id": "DEC_BUILD_01",
                "new_decision_id": "DEC_BUILD_02",
                "new_summary": "Build switched to CMake presets with Ninja.",
            },
        )
        assert code == 200
        assert sup["new_decision_id"] == "dec_build_02"
        assert sup["active_count"] == 1
    finally:
        proxy_server.shutdown()
        proxy_server.server_close()
        up_server.shutdown()
        up_server.server_close()


def test_proxy_passthrough_compaction_autoflush_and_shutdown_flush(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    cart_dir = tmp_path / "proj_compact"
    reg_path = tmp_path / "registry.json"
    hub = MultiProjectMemoryHub(reg_path, encoder=enc, e5_gate_threshold=-1.0)
    hub.register_project("compactproj", str(cart_dir), description="Compaction autoflush test")

    class MockFullLlamaServer(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                out = {"object": "list", "data": [{"id": "atx-swift-1.5-i1-q5_k_m", "object": "model"}]}
            elif self.path == "/props":
                out = {"total_slots": 1, "default_generation_settings": {"n_ctx": 65536}}
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(clen)
            if self.path == "/tokenize":
                out = {"tokens": [1, 2, 3]}
            else:
                out = {
                    "id": "chatcmpl-c",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK saved."}}],
                }
            raw = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockFullLlamaServer)
    up_port = up_srv.server_address[1]
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()

    flush_calls: List[str] = []

    def stub_cons(win_idx: int, total: int, living: str, window_text: str) -> Dict[str, Any]:
        flush_calls.append(window_text)
        return {
            "updates": [
                {
                    "action": "ADD",
                    "decision_id": f"dec_auto_{len(flush_calls)}",
                    "topic": "session",
                    "summary": f"Auto-flushed decision batch {len(flush_calls)}.",
                }
            ]
        }

    writer = LiveSessionWriter(
        hub=hub,
        consolidator=stub_cons,
        flush_token_threshold=99999,
        flush_turn_threshold=20,
        enabled=True,
    )
    proxy_cls = create_proxy_handler(
        hub=hub,
        upstream_url=f"http://127.0.0.1:{up_port}",
        default_project="compactproj",
        writer=writer,
        verbose=False,
    )
    p_srv = ThreadingHTTPServer(("127.0.0.1", 0), proxy_cls)
    p_port = p_srv.server_address[1]
    threading.Thread(target=p_srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{p_port}"

    try:
        # 1. /v1/models merges real upstream alias + local@compactproj
        code, models = _http_json(f"{base}/v1/models")
        assert code == 200
        model_ids = {m["id"] for m in models["data"]}
        assert "atx-swift-1.5-i1-q5_k_m" in model_ids
        assert "local@compactproj" in model_ids

        # 2. Transparent GET /props and POST /tokenize pass-through
        code, props = _http_json(f"{base}/props")
        assert code == 200 and props["total_slots"] == 1
        code, toks = _http_json(f"{base}/tokenize", method="POST", payload={"content": "hello"})
        assert code == 200 and toks["tokens"] == [1, 2, 3]

        # 3. Long conversation (8 messages) -> buffered 1 turn (below threshold 20)
        long_msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(8)]
        code, r_long = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"model": "atx-swift-1.5-i1-q5_k_m", "messages": long_msgs},
        )
        assert code == 200
        assert r_long["qml_memory"]["compaction_auto_flushed"] is False

        # 4. Harness compacts / resets chat (8 messages -> 2 messages): triggers auto-flush!
        short_msgs = [{"role": "system", "content": "Summary"}, {"role": "user", "content": "Continue work"}]
        code, r_short = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"model": "atx-swift-1.5-i1-q5_k_m", "messages": short_msgs},
        )
        assert code == 200
        assert r_short["qml_memory"]["compaction_auto_flushed"] is True

        deadline = time.time() + 3.0
        while time.time() < deadline and len(flush_calls) < 1:
            time.sleep(0.05)
        assert len(flush_calls) == 1

        # 5. Graceful shutdown flush_all saves the remaining newly buffered turn
        res_all = writer.flush_all(sync=True)
        assert "compactproj" in res_all and res_all["compactproj"]["status"] == "ok"
        assert len(flush_calls) == 2
    finally:
        p_srv.shutdown()
        p_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
