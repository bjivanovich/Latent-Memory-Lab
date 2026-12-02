"""
Unified Versioned Cartridge Manifest (`manifest.json`) for Qwen-Memory-Lab / UNME.

Consolidates metadata for all three memory tiers inside a single project cartridge directory:
- Tier-2A: Active atomic decisions (`atomic_decisions_meta.json`, `atomic_memory_bank.npz`,
           `atomic_memory_index.json`, `ledger_full.json`, `tier1_living_state.txt`)
- Tier-2B: Deterministic code / Qt `.ui` / Markdown structural index (`structural_meta.json`,
           `structural_vectors.npz`)
- Tier-3 : Verbatim Raw Vault (`raw_vault_chunks.jsonl`, `raw_vault_vectors.npz`)
- Optional native `.qmlw` / `.qmlm` adapter pointers for `llama-server.exe`.
"""

from __future__ import annotations

import json
import os
import pathlib
import time
from typing import Any, Dict, List, Optional

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"


def _atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=True)
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _count_jsonl(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())


def load_manifest(cartridge_dir: str | pathlib.Path) -> Optional[Dict[str, Any]]:
    p = pathlib.Path(cartridge_dir) / MANIFEST_FILENAME
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_or_refresh_manifest(
    cartridge_dir: str | pathlib.Path,
    project_id: str,
    description: str = "",
    embedding_model: str = "intfloat/multilingual-e5-base",
    embedding_dim: int = 768,
    workspace_roots: Optional[List[str]] = None,
    native_adapters: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Inspects `cartridge_dir`, computes exact per-tier record counts and disk footprint,
    preserves prior `created_at` / `workspace_roots` / `native_adapters`, and atomically
    writes `manifest.json` (schema v1).
    """
    cdir = pathlib.Path(cartridge_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    prev = load_manifest(cdir) or {}
    now = time.time()

    # Tier-2A counts
    meta_path = cdir / "atomic_decisions_meta.json"
    ledger_path = cdir / "ledger_full.json"
    active_count = 0
    pinned_count = 0
    superseded_count = 0
    forgotten_count = 0
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, list):
                active_count = len(meta)
                pinned_count = sum(1 for m in meta if isinstance(m, dict) and m.get("is_pinned", False))
        except Exception:
            pass
    if ledger_path.exists():
        try:
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(ledger, dict):
                superseded_count = len(ledger.get("superseded", []))
                forgotten_count = len(ledger.get("forgotten", []))
        except Exception:
            pass

    # Tier-2B structural counts
    struct_meta_path = cdir / "structural_items_meta.json"
    struct_count = 0
    if struct_meta_path.exists():
        try:
            s_meta = json.loads(struct_meta_path.read_text(encoding="utf-8"))
            if isinstance(s_meta, list):
                struct_count = len(s_meta)
        except Exception:
            pass

    # Tier-3 raw vault counts
    raw_chunks_path = cdir / "raw_vault_chunks.jsonl"
    raw_count = _count_jsonl(raw_chunks_path)

    # Total cartridge footprint on disk (bytes)
    disk_bytes = sum(f.stat().st_size for f in cdir.iterdir() if f.is_file())

    eff_roots = list(workspace_roots) if workspace_roots is not None else list(
        prev.get("tiers", {}).get("tier2b_structural", {}).get("workspace_roots", [])
    )
    eff_adapters = dict(prev.get("native_adapters", {}))
    if native_adapters:
        eff_adapters.update(native_adapters)

    manifest: Dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "project_id": project_id.strip().lower(),
        "description": description or str(prev.get("description", "")),
        "created_at": float(prev.get("created_at", now)),
        "updated_at": now,
        "disk_bytes": disk_bytes,
        "embedding": {
            "model": embedding_model,
            "dim": int(embedding_dim),
            "storage_dtype": "float16",
        },
        "tiers": {
            "tier2a_atomic": {
                "meta_file": "atomic_decisions_meta.json",
                "vectors_file": "atomic_memory_bank.npz",
                "index_file": "atomic_memory_index.json",
                "ledger_file": "ledger_full.json",
                "living_state_file": "tier1_living_state.txt",
                "active_count": active_count,
                "pinned_count": pinned_count,
                "superseded_count": superseded_count,
                "forgotten_count": forgotten_count,
            },
            "tier2b_structural": {
                "meta_file": "structural_items_meta.json",
                "vectors_file": "structural_memory_bank.npz",
                "record_count": struct_count,
                "workspace_roots": eff_roots,
            },
            "tier3_raw_vault": {
                "chunks_file": "raw_vault_chunks.jsonl",
                "vectors_file": "raw_vault_vectors.npz",
                "chunk_count": raw_count,
            },
        },
        "native_adapters": eff_adapters,
    }
    _atomic_write_json(cdir / MANIFEST_FILENAME, manifest)
    return manifest
