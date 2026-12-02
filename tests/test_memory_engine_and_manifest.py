"""
Unit & integration tests for Tasks 4 and 5:
- NativeQmlGateClient HTTP client against mock `/qml/status` and `/qml/gate`
- Unified versioned Cartridge Manifest (`manifest.json` schema v1)
- Production `MemoryEngine` facade (`register_project`, `switch_project`, `remember`, `pin`,
  `supersede`, `forget`, `record_turn`, `flush`, `index_workspace`, `promote`, `query`)
- Clean SDK exporter (`tools/export_unme_memory_sdk.py`)
"""

from __future__ import annotations

import json
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

import numpy as np
import pytest

from memory.engine import MemoryEngine
from memory.manifest import MANIFEST_SCHEMA_VERSION, load_manifest
from memory.retrieval.native_gate_client import NativeQmlGateClient
from tools.export_unme_memory_sdk import export_sdk
from training.datasets.builder import CanonicalTextEncoder


def _make_encoder() -> CanonicalTextEncoder:
    return CanonicalTextEncoder(mode="hash", dim=768, max_length=256)


def test_native_qml_gate_client_live_scoring() -> None:
    # Unit vector along dim 0
    q_vec = [1.0] + [0.0] * 767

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
                        "query_tensor": "l_out-14",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            _ = json.loads(self.rfile.read(clen).decode("utf-8"))
            raw = json.dumps(
                {
                    "ok": True,
                    "query_layer": 14,
                    "d_model": 5120,
                    "d_c": 768,
                    "attn_scale": 12.0,
                    "null_logit": 4.0,
                    "n_tokens": 9,
                    "capture_ms": 18.5,
                    "q_hat": q_vec,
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
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = NativeQmlGateClient(f"http://127.0.0.1:{port}")
        assert client.is_available is True

        # Matching slot vector along dim 0 -> dot = 1.0 -> logit 12.0 >> null_logit 4.0 -> null_prob ~0.0003
        vecs_match = np.zeros((2, 768), dtype=np.float16)
        vecs_match[0, 0] = 1.0
        vecs_match[1, 1] = 1.0
        p_match = client.probe_query("project question", atomic_vecs=vecs_match)
        assert p_match.available is True
        assert p_match.null_prob is not None and p_match.null_prob < 0.01
        assert p_match.best_slot == 0

        # Orthogonal bank -> dot = 0.0 -> logit 0.0 << null_logit 4.0 -> null_prob > 0.95
        vecs_orth = np.zeros((2, 768), dtype=np.float16)
        vecs_orth[0, 2] = 1.0
        vecs_orth[1, 3] = 1.0
        p_orth = client.probe_query("generic cs question", atomic_vecs=vecs_orth)
        assert p_orth.available is True
        assert p_orth.null_prob is not None and p_orth.null_prob > 0.95
    finally:
        srv.shutdown()
        srv.server_close()


def test_memory_engine_facade_and_manifest_lifecycle(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    reg_path = tmp_path / "registry.json"
    proj_a_dir = tmp_path / "cart_a"
    proj_b_dir = tmp_path / "cart_b"
    glob_dir = tmp_path / "cart_global"
    sample_ws = tmp_path / "sample_code"
    sample_ws.mkdir()
    (sample_ws / "router_service.py").write_text(
        "class RouterService:\n    def route_request(self, payload):\n        return payload\n",
        encoding="utf-8",
    )

    def stub_consolidator(win_idx: int, total: int, living: str, text: str) -> Dict[str, Any]:
        return {
            "updates": [
                {
                    "action": "ADD",
                    "decision_id": "dec_live_db",
                    "topic": "storage",
                    "summary": "Session state persisted in DuckDB embedded storage.",
                    "rationale": "Agreed in live chat",
                }
            ]
        }

    engine = MemoryEngine(
        registry_path=reg_path,
        default_project="proj_a",
        encoder=enc,
        consolidator=stub_consolidator,
        autosave=True,
        use_native_gate=False,
        e5_gate_threshold=-1.0,
    )
    engine.register_project("_global_patterns", glob_dir, description="Global", is_global=True)
    engine.register_project("proj_a", proj_a_dir, description="Project A", linked_readonly=["_global_patterns"])
    engine.register_project("proj_b", proj_b_dir, description="Project B", linked_readonly=["_global_patterns"])

    # Remember + Pin + Manifest refresh
    r1 = engine.remember(topic="auth", summary="Uses JWT EdDSA keys.", decision_id="dec_auth", pinned=True)
    assert r1["active_count"] == 1
    m = engine.get_manifest("proj_a")
    assert m["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert m["tiers"]["tier2a_atomic"]["active_count"] == 1
    assert m["tiers"]["tier2a_atomic"]["pinned_count"] == 1

    # Protected forget raises PermissionError
    with pytest.raises(PermissionError):
        engine.forget("dec_auth")

    # Promote to global
    prom = engine.promote("dec_auth", source_project="proj_a")
    assert prom["global_count"] == 1
    assert load_manifest(glob_dir)["tiers"]["tier2a_atomic"]["active_count"] == 1

    # Live turn capture + pre-compaction flush
    engine.record_turn("Store sessions in DuckDB embedded.", "Confirmed DuckDB embedded.")
    fl = engine.flush(sync=True)
    assert fl["status"] == "ok"
    m_after_flush = engine.get_manifest("proj_a")
    assert m_after_flush["tiers"]["tier2a_atomic"]["active_count"] == 2
    assert m_after_flush["tiers"]["tier3_raw_vault"]["chunk_count"] == 1

    # Workspace Tier-2B structural indexing
    ws_stats = engine.index_workspace(sample_ws, project="proj_a")
    assert ws_stats["structural_record_count"] >= 1
    m_ws = engine.get_manifest("proj_a")
    assert m_ws["tiers"]["tier2b_structural"]["record_count"] >= 1

    # Query via facade
    q_res = engine.query("Where is RouterService route_request and DuckDB embedded storage?")
    assert q_res.triggered is True
    assert q_res.primary_result is not None

    # Switch project cleanly
    assert engine.switch_project("proj_b") == "proj_b"
    projs = engine.list_projects()
    active_flags = {p["project_id"]: p["is_active"] for p in projs}
    assert active_flags["proj_b"] is True
    assert active_flags["proj_a"] is False


def test_memory_engine_ingest_file(tmp_path: pathlib.Path) -> None:
    enc = _make_encoder()
    reg_path = tmp_path / "registry.json"
    cart_dir = tmp_path / "cart_ingest"
    doc_path = tmp_path / "architecture_notes.md"
    doc_path.write_text(
        "# Deployment Notes\nWe moved the Redis cache to Valkey 8.0 on port 6380.\n",
        encoding="utf-8",
    )

    def stub_cons(win_idx: int, total: int, living: str, window_text: str) -> Dict[str, Any]:
        return {
            "updates": [
                {
                    "action": "ADD",
                    "decision_id": "cache_valkey_6380",
                    "topic": "cache",
                    "summary": "Switched cache to Valkey 8.0 on port 6380.",
                }
            ]
        }

    engine = MemoryEngine(
        registry_path=reg_path,
        default_project="ingest_proj",
        encoder=enc,
        autosave=False,
        use_native_gate=False,
        e5_gate_threshold=-1.0,
    )
    engine.register_project("ingest_proj", cart_dir)
    report = engine.ingest_file(
        doc_path=doc_path,
        project="ingest_proj",
        window_tokens=4000,
        consolidator=stub_cons,
    )
    assert report.project_id == "ingest_proj"
    assert report.active_decision_count == 1
    assert report.raw_chunk_count >= 1
    m = engine.get_manifest("ingest_proj")
    assert m["tiers"]["tier2a_atomic"]["active_count"] == 1
    assert m["tiers"]["tier3_raw_vault"]["chunk_count"] >= 1
    q_res = engine.query("Which port does Valkey 8.0 cache use?", project="ingest_proj")
    assert q_res.triggered is True
    assert "6380" in q_res.formatted_prompt


def test_export_unme_memory_sdk(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "unme_sdk"
    summary = export_sdk(out, registry_path=None)
    assert summary["missing"] == []
    assert summary["files_copied"] >= 15
    assert (out / "memory/engine.py").exists()
    assert (out / "memory/manifest.py").exists()
    assert (out / "memory/retrieval/native_gate_client.py").exists()
    assert (out / "memory/retrieval/uncertainty_probe.py").exists()
    assert (out / "tools/memory_proxy_server.py").exists()
    assert (out / "README.md").exists()
    assert not (out / "benchmarks").exists()
    assert not (out / "experiments").exists()
