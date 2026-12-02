"""
Clean Production SDK Packager for `D:\\unme` integration.

Copies ONLY the validated, self-contained memory runtime modules (zero lab benchmarks,
zero experiment logs, zero training scripts) into `dist/unme_memory_sdk/` and generates
a ready-to-use `README.md` + `manifest.json` refresh for registered cartridges.

NOTE: Does NOT modify `D:\\unme`. Copy `dist/unme_memory_sdk/` into `D:\\unme` when ready.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
from typing import List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from memory.manifest import build_or_refresh_manifest

# Exact minimal production runtime file list (no benchmarks/, no experiments/, no tests/)
PRODUCTION_FILES: List[str] = [
    "memory/__init__.py",
    "memory/engine.py",
    "memory/interfaces.py",
    "memory/manifest.py",
    "memory/core/project_state.py",
    "memory/indexing/__init__.py",
    "memory/indexing/cosine_index.py",
    "memory/ingestion/__init__.py",
    "memory/ingestion/auto_ingestor.py",
    "memory/ingestion/live_session_writer.py",
    "memory/ingestion/structural_indexer.py",
    "memory/ingestion/workspace_watcher.py",
    "memory/retrieval/__init__.py",
    "memory/retrieval/cartridge_editor.py",
    "memory/retrieval/dense_retriever.py",
    "memory/retrieval/multi_project_router.py",
    "memory/retrieval/native_gate_client.py",
    "memory/retrieval/three_stage_retriever.py",
    "memory/retrieval/uncertainty_probe.py",
    "memory/store/__init__.py",
    "memory/store/in_memory.py",
    "memory/store/memory_consolidator.py",
    "memory/store/project_memory.py",
    "training/__init__.py",
    "training/datasets/builder.py",
    "training/datasets/schema.py",
    "tools/memory_proxy_server.py",
    "tools/query_memory_cli.py",
]

SDK_README = """# UNME Memory Engine SDK (Clean Runtime Package)

Self-contained production runtime exported from `Latent-Memory-Lab` with zero lab or benchmark dependencies.

## Quick Start (Python Facade)

```python
from memory.engine import MemoryEngine

engine = MemoryEngine(
    registry_path="path/to/cartridges_registry.json",
    default_project="unme",
    upstream_url="http://127.0.0.1:8080",
    autosave=True,
    use_native_gate=True,
)

# 1. Query with Dual Gate + optional native C++ /qml/gate + Multi-Topic RRF
res = engine.query("How does our memory router enforce project isolation?")
if res.triggered:
    print(res.formatted_prompt)

# 2. Record live turns (auto-flushes in background when threshold reached)
engine.record_turn("We switched cache to Valkey 8.0 on port 6380.", "Confirmed.", conversation_id="sess_01")
engine.flush(sync=True)

# 3. Controlled CRUD + PIN protection
engine.remember(topic="security", summary="JWT uses EdDSA", decision_id="auth_jwt", pinned=True)
engine.pin("auth_jwt", pinned=False)
engine.forget("auth_jwt", reason="superseded")
```

## Quick Start (OpenAI-Compatible Proxy + Native C++ Gate)

```powershell
# 1. Start llama-server.exe with native Stage-1 latent gate adapter (.qmlw, CUDA-Graph-safe)
llama-server.exe -m <model.gguf> -ngl 99 -c 8192 --port 8080 --qml-weights <adapter.qmlw>

# 2. Start Memory Proxy on port 8088 (auto-detects /qml/status, past-chat backfill, Tier-2B watcher)
#    Optional: add --rolling-window 6 to cap live context to last 6 turns + long-term memory
python tools/memory_proxy_server.py --registry cartridges_registry.json --upstream http://127.0.0.1:8080 --port 8088 --default-project unme
```

## Scopes
- Project cartridges: `local@unme`, `local@unme+all`
- General non-project chats: `local@general`
- Auto-created isolated chats: `local@chat_<topic>`
- Per-conversation filter: `X-QML-Conversation` + `X-QML-Conversation-Scope` (`all` | `boost` | `only`)
"""


def export_sdk(out_dir: pathlib.Path, registry_path: pathlib.Path | None = None) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    copied: List[str] = []
    missing: List[str] = []
    for rel in PRODUCTION_FILES:
        src = REPO_ROOT / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel)

    # Ensure package __init__.py files exist in exported tree
    for pkg_dir in (
        "memory",
        "memory/core",
        "memory/indexing",
        "memory/ingestion",
        "memory/retrieval",
        "memory/store",
        "training",
        "training/datasets",
        "tools",
    ):
        init_f = out_dir / pkg_dir / "__init__.py"
        if not init_f.exists():
            init_f.parent.mkdir(parents=True, exist_ok=True)
            init_f.write_text("", encoding="utf-8")

    # Write a clean minimal training/datasets/__init__.py free of lab dataset loaders
    (out_dir / "training/datasets/__init__.py").write_text(
        "from training.datasets.builder import CanonicalTextEncoder\n\n__all__ = ['CanonicalTextEncoder']\n",
        encoding="utf-8",
    )

    (out_dir / "README.md").write_text(SDK_README, encoding="utf-8")
    (out_dir / "sdk_manifest.json").write_text(
        json.dumps(
            {
                "sdk_name": "unme-memory-engine",
                "version": "1.0.0",
                "files": copied,
                "missing_optional": missing,
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )

    refreshed_manifests = []
    if registry_path is not None and registry_path.exists():
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
        for pid, cfg in reg.get("projects", {}).items():
            cdir = pathlib.Path(cfg["cartridge_dir"])
            if cdir.exists():
                m = build_or_refresh_manifest(
                    cartridge_dir=cdir,
                    project_id=pid,
                    description=str(cfg.get("description", "")),
                )
                refreshed_manifests.append(
                    {
                        "project_id": pid,
                        "active": m["tiers"]["tier2a_atomic"]["active_count"],
                        "structural": m["tiers"]["tier2b_structural"]["record_count"],
                        "raw_chunks": m["tiers"]["tier3_raw_vault"]["chunk_count"],
                        "disk_kb": round(m["disk_bytes"] / 1024.0, 1),
                    }
                )

    return {
        "out_dir": str(out_dir),
        "files_copied": len(copied),
        "missing": missing,
        "refreshed_manifests": refreshed_manifests,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export clean UNME Memory Engine SDK")
    parser.add_argument(
        "--out",
        type=str,
        default=str(REPO_ROOT / "dist/unme_memory_sdk"),
    )
    parser.add_argument(
        "--registry",
        type=str,
        default=str(REPO_ROOT / "experiments/results/cartridges_registry.json"),
    )
    args = parser.parse_args()
    summary = export_sdk(pathlib.Path(args.out), pathlib.Path(args.registry))
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
