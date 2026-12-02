"""
Unit & HTTP integration tests for the 4 production improvements:
1. Past-conversation backfill + persistent deduplication (`seen_turn_hashes.json`)
2. Agent `tool_calls` + `role='tool'` capture in BOTH SSE streaming and non-streaming modes
3. Automatic Tier-2B `WorkspaceWatcher` file change detection & hot-reload
4. Idle-aware background flush (`is_upstream_busy`)
"""

from __future__ import annotations

import json
import pathlib
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

from memory.ingestion.live_session_writer import (
    LiveSessionWriter,
    extract_completed_turns_from_messages,
)
from memory.ingestion.workspace_watcher import WorkspaceWatcher
from memory.retrieval.multi_project_router import MultiProjectMemoryHub
from tools.memory_proxy_server import apply_rolling_window, create_proxy_handler
from training.datasets.builder import CanonicalTextEncoder


def _make_encoder() -> CanonicalTextEncoder:
    return CanonicalTextEncoder(mode="hash", dim=768, max_length=256)


def test_extract_completed_turns_with_tool_calls_and_tool_outputs() -> None:
    msgs = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Change server port to 9191 in config.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": '{"path":"config.py","port":9191}'},
                }
            ],
        },
        {"role": "tool", "name": "edit_file", "content": "Updated config.py line 12 to PORT = 9191."},
        {"role": "assistant", "content": "Done, port updated to 9191."},
        {"role": "user", "content": "Now run the tests."},
    ]
    turns = extract_completed_turns_from_messages(msgs, exclude_last_user_turn=True)
    assert len(turns) == 1
    u_txt, a_txt = turns[0]
    assert "9191" in u_txt
    assert "[Tool Call: edit_file(" in a_txt
    assert "[Tool Result (edit_file):" in a_txt
    assert "Done, port updated to 9191." in a_txt


def test_past_chat_backfill_and_persistent_deduplication_via_proxy(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    cart_dir = tmp_path / "proj_backfill"
    reg_path = tmp_path / "registry.json"
    hub = MultiProjectMemoryHub(reg_path, encoder=enc, e5_gate_threshold=-1.0)
    hub.register_project("backfillproj", str(cart_dir), description="Backfill test")

    class MockToolUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(clen).decode("utf-8"))
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                # Pure tool_calls SSE stream (empty delta.content!)
                events = [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "function": {"name": "run_tests", "arguments": '{"suite":'}}
                                    ]
                                }
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "function": {"arguments": '"unit"}'}}
                                    ]
                                }
                            }
                        ]
                    },
                ]
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                out = {
                    "id": "chatcmpl-bf",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Confirmed DuckDB migration.",
                            },
                        }
                    ],
                }
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockToolUpstream)
    up_port = up_srv.server_address[1]
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()

    seen_windows: List[str] = []

    def stub_cons(win_idx: int, total: int, living: str, window_text: str) -> Dict[str, Any]:
        seen_windows.append(window_text)
        return {
            "updates": [
                {
                    "action": "ADD",
                    "decision_id": f"dec_bf_{len(seen_windows)}",
                    "topic": "history",
                    "summary": "Captured pre-existing history and new turn.",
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
        default_project="backfillproj",
        writer=writer,
        verbose=False,
    )
    p_srv = ThreadingHTTPServer(("127.0.0.1", 0), proxy_cls)
    p_port = p_srv.server_address[1]
    threading.Thread(target=p_srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{p_port}"

    try:
        # Open an ALREADY-STARTED conversation with 2 past turns + new turn 3
        existing_chat = [
            {"role": "user", "content": "Past turn 1: we picked port 7070."},
            {"role": "assistant", "content": "Noted port 7070."},
            {"role": "user", "content": "Past turn 2: we added Redis cache."},
            {"role": "assistant", "content": "Added Redis cache."},
            {"role": "user", "content": "New turn 3: switch storage to DuckDB."},
        ]
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "local@backfillproj", "stream": False, "messages": existing_chat}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            r1 = json.loads(resp.read().decode("utf-8"))

        # Backfilled BOTH past turns (2) + recorded new turn (1) = 3 buffered turns!
        assert r1["qml_memory"]["backfilled_turns"] == 2
        assert r1["qml_memory"]["autosave"]["buffered_turns"] == 3

        # Streaming pure tool_calls turn (turn 4) with full prior history
        turn4_chat = existing_chat + [
            {"role": "assistant", "content": "Confirmed DuckDB migration."},
            {"role": "user", "content": "Run unit tests now."},
        ]
        req_sse = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "local@backfillproj", "stream": True, "messages": turn4_chat}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sse, timeout=15) as resp:
            _ = resp.read()

        # Total buffered must be 4 (past 1, past 2, turn 3, turn 4 tool_call) -> ZERO duplicates!
        assert writer.buffer_summary("backfillproj")["backfillproj"]["buffered_turns"] == 4

        fl = writer.flush("backfillproj", sync=True)
        assert fl["status"] == "ok"
        assert fl["turns_flushed"] == 4
        assert "Past turn 1" in seen_windows[0]
        assert "Past turn 2" in seen_windows[0]
        assert "[Tool Call: run_tests(" in seen_windows[0]
        assert (cart_dir / "seen_turn_hashes.json").exists()

        # Simulate restart with a brand-new LiveSessionWriter reloading seen_turn_hashes.json:
        # Re-sending the same prior history must backfill 0 duplicates!
        writer2 = LiveSessionWriter(hub=hub, consolidator=stub_cons, enabled=True)
        bf_again = writer2.backfill_history("backfillproj", turn4_chat)
        assert bf_again["backfilled_turns"] == 0
    finally:
        p_srv.shutdown()
        p_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()


def test_workspace_watcher_detects_file_changes_and_hot_reloads(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    cart_dir = tmp_path / "cart_watch"
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    (ws_dir / "initial_mod.py").write_text("def initial_helper():\n    return 1\n", encoding="utf-8")

    reg_path = tmp_path / "registry.json"
    hub = MultiProjectMemoryHub(reg_path, encoder=enc, e5_gate_threshold=-1.0)
    hub.register_project("watchproj", str(cart_dir), description="Watcher test")

    watcher = WorkspaceWatcher(hub=hub, interval_sec=10.0, verbose=False)
    watcher.watch("watchproj", ws_dir)

    # First scan with unchanged snapshot -> no reindex needed
    assert watcher.scan_once() == {}

    # Add a brand-new Python file -> watcher detects and re-indexes Tier-2B automatically!
    (ws_dir / "quantum_router.py").write_text(
        "class QuantumRouter:\n    def dispatch_packet(self, pkt):\n        return pkt\n",
        encoding="utf-8",
    )
    reindexed = watcher.scan_once()
    assert "watchproj" in reindexed
    assert reindexed["watchproj"]["records"] >= 2

    # Second scan with no further changes -> no-op
    assert watcher.scan_once() == {}

    # Hot-reloaded retriever immediately finds QuantumRouter in Tier-2B
    res = hub.retrieve_for_turn("Where is QuantumRouter dispatch_packet defined?", primary_project="watchproj")
    assert res.triggered is True
    assert res.primary_result is not None
    struct_blob = " ".join(x.text for x in res.primary_result.structural_items)
    assert "QuantumRouter" in struct_blob


def test_apply_rolling_window_preserves_system_and_tool_chains() -> None:
    msgs = [
        {"role": "system", "content": "System instructions."},
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Reply 1"},
        {"role": "user", "content": "Turn 2"},
        {"role": "assistant", "content": "Reply 2"},
        {"role": "user", "content": "Turn 3 with tool"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "name": "read", "content": "file content"},
        {"role": "assistant", "content": "Reply 3 after tool"},
        {"role": "user", "content": "Turn 4 latest"},
    ]
    # Disabled (0) -> completely unchanged
    kept0, ev0 = apply_rolling_window(msgs, keep_turns=0)
    assert kept0 == msgs and ev0 == []

    # Enabled (2) -> keeps [system] + Turn 3 (including tool_calls + tool + reply) + Turn 4
    kept2, ev2 = apply_rolling_window(msgs, keep_turns=2)
    assert len(ev2) == 4  # Turn 1 (2 msgs) + Turn 2 (2 msgs)
    assert kept2[0]["role"] == "system"
    assert kept2[1]["content"] == "Turn 3 with tool"
    assert any(m.get("role") == "tool" for m in kept2)
    assert kept2[-1]["content"] == "Turn 4 latest"


def test_proxy_rolling_window_toggle_off_vs_on(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    cart_dir = tmp_path / "proj_rw"
    reg_path = tmp_path / "registry.json"
    hub = MultiProjectMemoryHub(reg_path, encoder=enc, e5_gate_threshold=-1.0)
    hub.register_project("rwproj", str(cart_dir), description="Rolling window test")

    received_lengths: List[int] = []

    class CaptureUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(clen).decode("utf-8"))
            received_lengths.append(len(body.get("messages", [])))
            out = {
                "id": "chatcmpl-rw",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Ack."}}],
            }
            raw = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), CaptureUpstream)
    up_port = up_srv.server_address[1]
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()

    long_chat = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "U2"},
        {"role": "assistant", "content": "A2"},
        {"role": "user", "content": "U3"},
        {"role": "assistant", "content": "A3"},
        {"role": "user", "content": "U4"},
        {"role": "assistant", "content": "A4"},
        {"role": "user", "content": "U5 current"},
    ]

    try:
        # Mode A: rolling_window=0 (disabled) -> forwards ALL 10 messages untouched
        w0 = LiveSessionWriter(hub=hub, consolidator=lambda *a: {"updates": []}, flush_turn_threshold=50)
        p0 = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            create_proxy_handler(hub, f"http://127.0.0.1:{up_port}", "rwproj", writer=w0, rolling_window=0, verbose=False),
        )
        threading.Thread(target=p0.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{p0.server_address[1]}/v1/chat/completions",
                data=json.dumps({"model": "local@rwproj", "messages": long_chat}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                resp0 = json.loads(r.read().decode("utf-8"))
            assert received_lengths[-1] == 10
            assert resp0["qml_memory"]["rolling_window_turns"] == 0
            assert resp0["qml_memory"]["rolling_window_evicted_messages"] == 0
        finally:
            p0.shutdown()
            p0.server_close()

        # Mode B: rolling_window=2 -> keeps [system] + U4/A4 + U5 (4 msgs), evicts 6 older msgs
        # while LiveSessionWriter still captured all 4 prior turns + new turn 5!
        w2 = LiveSessionWriter(hub=hub, consolidator=lambda *a: {"updates": []}, flush_turn_threshold=50)
        p2 = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            create_proxy_handler(hub, f"http://127.0.0.1:{up_port}", "rwproj", writer=w2, rolling_window=2, verbose=False),
        )
        threading.Thread(target=p2.serve_forever, daemon=True).start()
        try:
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{p2.server_address[1]}/v1/chat/completions",
                data=json.dumps({"model": "local@rwproj", "messages": long_chat}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=15) as r:
                resp2 = json.loads(r.read().decode("utf-8"))
            assert received_lengths[-1] == 4
            assert resp2["qml_memory"]["rolling_window_turns"] == 2
            assert resp2["qml_memory"]["rolling_window_evicted_messages"] == 6
            assert resp2["qml_memory"]["backfilled_turns"] == 4
            assert w2.buffer_summary("rwproj")["rwproj"]["buffered_turns"] == 5
        finally:
            p2.shutdown()
            p2.server_close()
    finally:
        up_srv.shutdown()
        up_srv.server_close()


def test_general_cartridge_conversation_scoping_and_auto_chat_creation(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    reg_path = tmp_path / "registry.json"
    hub = MultiProjectMemoryHub(reg_path, encoder=enc, e5_gate_threshold=-1.0)
    hub.ensure_project("general", description="General non-project conversations")

    # Save two distinct conversations inside `general`
    hub.remember_decision(
        "general",
        topic="finance",
        summary="Monthly budget reserves 500 USD for GPU hardware upgrades.",
        decision_id="dec_fin_budget",
        conversation_id="conv_finanzas",
    )
    hub.remember_decision(
        "general",
        topic="travel",
        summary="Trip to Tokyo booked for October with JR Pass.",
        decision_id="dec_travel_tokyo",
        conversation_id="conv_viaje",
    )

    # 1. Inspect filtered by conversation_id
    insp_fin = hub.inspect_project("general", conversation_id="conv_finanzas")
    assert insp_fin["matched_count"] == 1
    assert insp_fin["decisions"][0]["decision_id"] == "dec_fin_budget"
    assert set(insp_fin["conversations"]) == {"conv_finanzas", "conv_viaje"}

    # 2. Retrieve with conversation_scope="only" strictly isolates to that conversation
    res_only = hub.retrieve_for_turn(
        "Tokyo JR Pass and GPU hardware budget",
        primary_project="general",
        conversation_id="conv_viaje",
        conversation_scope="only",
    )
    assert res_only.primary_result is not None
    got_ids = [x.item_id for x in res_only.primary_result.atomic_items]
    assert got_ids == ["dec_travel_tokyo"]

    # 3. Retrieve with conversation_scope="all" sees both general conversations
    res_all = hub.retrieve_for_turn(
        "Tokyo JR Pass and GPU hardware budget",
        primary_project="general",
        conversation_id="conv_viaje",
        conversation_scope="all",
    )
    assert res_all.primary_result is not None
    assert set(x.item_id for x in res_all.primary_result.atomic_items) == {
        "dec_fin_budget",
        "dec_travel_tokyo",
    }

    # 4. Auto-creating an ad-hoc `chat_<name>` isolated cartridge via Proxy HTTP
    class SimpleUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(clen)
            raw = json.dumps(
                {"choices": [{"index": 0, "message": {"role": "assistant", "content": "Noted in chat."}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    up = ThreadingHTTPServer(("127.0.0.1", 0), SimpleUpstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    writer = LiveSessionWriter(hub=hub, consolidator=lambda *a: {"updates": []}, flush_turn_threshold=20)
    proxy = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        create_proxy_handler(hub, f"http://127.0.0.1:{up.server_address[1]}", "general", writer=writer, verbose=False),
    )
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{proxy.server_address[1]}"
    try:
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "local@chat_finanzas",
                    "conversation_id": "sess_01",
                    "messages": [{"role": "user", "content": "Track expenses for December."}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            resp = json.loads(r.read().decode("utf-8"))
        assert resp["qml_memory"]["primary_project"] == "chat_finanzas"
        assert resp["qml_memory"]["conversation_id"] == "sess_01"
        assert "chat_finanzas" in hub.entries
        assert (pathlib.Path(hub.entries["chat_finanzas"].cartridge_dir) / "manifest.json").exists()
    finally:
        proxy.shutdown()
        proxy.server_close()
        up.shutdown()
        up.server_close()
