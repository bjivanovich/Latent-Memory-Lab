"""
Unit tests for:
1. Deterministic Qt .ui + Python AST/signal structural indexer (Tier-2B)
2. MultiProjectMemoryHub (strict isolation, linked_readonly, on-demand cross-project
   read-only mounting, pattern promotion to _global_patterns)
3. OpenAI-compatible MemoryProxyServer (virtual model@project parsing, /memory/projects,
   /memory/search, /v1/models, and /v1/chat/completions pass-through with provenance tags).
"""

from __future__ import annotations

import json
import pathlib
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

import numpy as np

from memory.ingestion.structural_indexer import index_workspace_into_cartridge
from memory.retrieval.multi_project_router import (
    MultiProjectMemoryHub,
    parse_model_project_spec,
)
from memory.retrieval.three_stage_retriever import ThreeStageMemoryRetriever
from tools.memory_proxy_server import create_proxy_handler
from training.datasets.builder import CanonicalTextEncoder


SAMPLE_QT_UI = """<?xml version="1.0" encoding="UTF-8"?>
<ui version="4.0">
 <class>MainWindow</class>
 <widget class="QMainWindow" name="MainWindow">
  <widget class="QWidget" name="centralwidget">
   <widget class="QPushButton" name="configure_model_btn">
    <property name="text"><string>Configure Local Model</string></property>
    <property name="toolTip"><string>Opens the Local Llama.cpp model settings tab</string></property>
   </widget>
   <widget class="QComboBox" name="scroll_direction_combo">
    <item><property name="text"><string>Swipe Left</string></property></item>
    <item><property name="text"><string>Swipe Right</string></property></item>
   </widget>
  </widget>
 </widget>
</ui>
"""

SAMPLE_PY_CODE = """\"\"\"Main GUI wiring for AIBot.\"\"\"

class MainWindowController:
    \"\"\"Controls local LLM settings and mobile touch navigation.\"\"\"

    def wire_signals(self):
        # Connect model configuration button to AI tab
        self.configure_model_btn.clicked.connect(self.open_ai_model_tab)  # opens local model params

    def open_ai_model_tab(self):
        \"\"\"Switches to ai_model tab and updates local vs API visibility.\"\"\"
        pass
"""


def _write_atomic_cartridge(
    cdir: pathlib.Path,
    decisions: list[dict[str, Any]],
    encoder: CanonicalTextEncoder,
) -> None:
    cdir.mkdir(parents=True, exist_ok=True)
    texts = [d["text"] for d in decisions]
    vecs = encoder.encode_passages(texts).astype(np.float16)
    (cdir / "atomic_decisions_meta.json").write_text(
        json.dumps(decisions, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    (cdir / "atomic_memory_index.json").write_text(
        json.dumps({t: i for i, t in enumerate(texts)}, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    np.savez_compressed(cdir / "atomic_memory_bank.npz", vectors=vecs)


def test_structural_indexer_captures_ui_objectnames_and_py_signals(tmp_path: pathlib.Path) -> None:
    ws = tmp_path / "aibot_ws"
    (ws / "gui").mkdir(parents=True)
    (ws / "gui" / "main_window.ui").write_text(SAMPLE_QT_UI, encoding="utf-8")
    (ws / "gui" / "main_controller.py").write_text(SAMPLE_PY_CODE, encoding="utf-8")
    # Sensitive file must be skipped automatically
    (ws / "keybox_helper.py").write_text("def secret(): pass\n", encoding="utf-8")

    cart = tmp_path / "cart"
    enc = CanonicalTextEncoder(mode="hash", dim=768)
    stats = index_workspace_into_cartridge(ws, cart, encoder=enc, include_ui=True, include_py=True)

    assert stats["ui_files_indexed"] == 1
    assert stats["py_files_indexed"] == 1
    assert stats["structural_record_count"] >= 2

    ret = ThreeStageMemoryRetriever(cart, encoder=enc, e5_gate_threshold=0.99)
    res = ret.retrieve("Para que sirve el boton configure_model_btn?", top_k_atomic=0, top_k_structural=2, top_k_raw=0)
    assert res.gate.triggered is True
    assert "configure_model_btn" in res.gate.matched_entities
    combined_text = "\n".join(x.text for x in res.structural_items)
    assert "configure_model_btn" in combined_text
    assert "open_ai_model_tab" in combined_text
    assert "Swipe Left" in combined_text


def test_multi_project_hub_isolation_cross_mount_and_promote(tmp_path: pathlib.Path) -> None:
    enc = CanonicalTextEncoder(mode="hash", dim=768)
    unme_dir = tmp_path / "unme"
    qml_dir = tmp_path / "qml"
    aibot_dir = tmp_path / "aibot"

    _write_atomic_cartridge(
        unme_dir,
        [{"decision_id": "unme_core", "parent_topic": "core", "approx_tokens": 30, "text": "[unme / unme_core] UNME orchestrates isolated cartridges."}],
        enc,
    )
    _write_atomic_cartridge(
        qml_dir,
        [{"decision_id": "adr002_3stage", "parent_topic": "arch", "approx_tokens": 35, "text": "[qml / adr002_3stage] ADR-002 adopts Dual Gate plus E5 atomic lookup."}],
        enc,
    )
    _write_atomic_cartridge(
        aibot_dir,
        [{"decision_id": "qt_deadlock_fix", "parent_topic": "qt", "approx_tokens": 35, "text": "[aibot / qt_deadlock_fix] Replace QEventLoop.exec() with QCoreApplication.processEvents()."}],
        enc,
    )

    hub = MultiProjectMemoryHub(tmp_path / "registry.json", encoder=enc, e5_gate_threshold=0.99)
    hub.register_project("unme", unme_dir, linked_readonly=["qwen_memory_lab"])
    hub.register_project("qwen_memory_lab", qml_dir, aliases=["qml"])
    hub.register_project("aibot", aibot_dir)

    # 1. Default isolation: asking general CS question triggers NOTHING
    r_neg = hub.retrieve_for_turn("What is TCP vs UDP?", primary_project="unme")
    assert r_neg.triggered is False
    assert r_neg.total_memory_tokens == 0

    # 2. Linked readonly inheritance: unme -> qwen_memory_lab (aibot NOT mounted!)
    r_link = hub.retrieve_for_turn("Describe ADR-002 in qml", primary_project="unme")
    assert r_link.triggered is True
    assert "qwen_memory_lab" in r_link.reference_results
    assert "aibot" not in r_link.reference_results
    assert "[REFERENCIA SOLO-LECTURA: qwen_memory_lab]" in r_link.formatted_prompt

    # 3. On-demand natural-language cross-project lookup: mentioning aibot mounts it read-only
    r_cross = hub.retrieve_for_turn(
        "Revisa en aibot como arreglamos QEventLoop deadlock", primary_project="unme"
    )
    assert r_cross.triggered is True
    assert "aibot" in r_cross.on_demand_mounted
    assert "aibot" in r_cross.reference_results
    assert "QCoreApplication.processEvents" in r_cross.formatted_prompt
    assert "[REFERENCIA SOLO-LECTURA: aibot]" in r_cross.formatted_prompt

    # 4. Promote reusable patch to _global_patterns
    prom = hub.promote_decision_to_global("aibot", "qt_deadlock_fix")
    assert prom["promoted_id"] == "aibot__qt_deadlock_fix"
    assert "_global_patterns" in hub.entries


def test_parse_model_project_spec_and_proxy_endpoints(tmp_path: pathlib.Path) -> None:
    assert parse_model_project_spec("qwen38@unme") == ("qwen38", "unme", [])
    assert parse_model_project_spec("qwen38@unme+aibot") == ("qwen38", "unme", ["aibot"])
    assert parse_model_project_spec("gyro@unme+all") == ("gyro", "unme", ["all"])
    assert parse_model_project_spec("plain-model", default_project="aibot") == ("plain-model", "aibot", [])

    # Spin up a tiny mock upstream llama-server + real MemoryProxyServer on ephemeral ports
    captured_upstream_body: Dict[str, Any] = {}

    class MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            captured_upstream_body.clear()
            captured_upstream_body.update(body)
            resp = json.dumps(
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 2},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    enc = CanonicalTextEncoder(mode="hash", dim=768)
    aibot_dir = tmp_path / "aibot"
    _write_atomic_cartridge(
        aibot_dir,
        [{"decision_id": "mock_baseline", "parent_topic": "mcp", "approx_tokens": 25, "text": "[aibot / mock_baseline] MockMainApp uses 390x844."}],
        enc,
    )
    hub = MultiProjectMemoryHub(tmp_path / "reg.json", encoder=enc, e5_gate_threshold=0.99)
    hub.register_project("aibot", aibot_dir)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
    up_port = up_srv.server_address[1]
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()

    proxy_cls = create_proxy_handler(
        hub=hub,
        upstream_url=f"http://127.0.0.1:{up_port}",
        default_project="aibot",
        verbose=False,
    )
    px_srv = ThreadingHTTPServer(("127.0.0.1", 0), proxy_cls)
    px_port = px_srv.server_address[1]
    threading.Thread(target=px_srv.serve_forever, daemon=True).start()

    try:
        # GET /v1/models
        with urllib.request.urlopen(f"http://127.0.0.1:{px_port}/v1/models") as r:
            models = json.loads(r.read().decode("utf-8"))
        assert any(m["id"] == "local@aibot" for m in models["data"])

        # POST /v1/chat/completions with virtual model@project
        req = urllib.request.Request(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "qwen38@aibot",
                    "messages": [{"role": "user", "content": "Que resolucion usa MockMainApp?"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            out = json.loads(r.read().decode("utf-8"))
        assert out["qml_memory"]["triggered"] is True
        assert captured_upstream_body["model"] == "qwen38"
        assert "390x844" in captured_upstream_body["messages"][0]["content"]
    finally:
        px_srv.shutdown()
        px_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
