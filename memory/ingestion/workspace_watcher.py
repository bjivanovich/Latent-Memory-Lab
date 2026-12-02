"""
Automatic Tier-2B Structural Workspace File Watcher (zero external dependencies).

Monitors each registered project's `workspace_roots` (from `manifest.json` or explicitly
attached via `watch(project_id, workspace_dir)`) for created, modified, or deleted
`.py`, `.ui`, and `.md` files using fast pruned `os.walk` mtime snapshots.
Whenever changes are detected, automatically re-indexes Tier-2B into the project cartridge,
refreshes `manifest.json`, and hot-reloads the retriever via `hub.invalidate_project(pid)`.
"""

from __future__ import annotations

import os
import pathlib
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from memory.ingestion.structural_indexer import (
    _SKIP_DIR_NAMES,
    _SKIP_TOP_LEVEL_DIRS,
    index_workspace_into_cartridge,
)
from memory.manifest import build_or_refresh_manifest, load_manifest
from memory.retrieval.multi_project_router import MultiProjectMemoryHub

_WATCH_EXTS = {".py", ".ui", ".md"}


def _snapshot_workspace(root_dir: pathlib.Path) -> Dict[str, Tuple[int, int]]:
    """Fast pruned mtime+size snapshot of all `.py`, `.ui`, `.md` files under `root_dir`."""
    snap: Dict[str, Tuple[int, int]] = {}
    if not root_dir.exists() or not root_dir.is_dir():
        return snap
    root_str = str(root_dir)
    for dirpath, dirnames, filenames in os.walk(root_str):
        rel_dir = os.path.relpath(dirpath, root_str)
        is_top = rel_dir in (".", "")
        dirnames[:] = [
            d
            for d in dirnames
            if d.lower() not in _SKIP_DIR_NAMES
            and not d.startswith(".")
            and not (is_top and d.lower() in _SKIP_TOP_LEVEL_DIRS)
        ]
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in _WATCH_EXTS:
                continue
            full = os.path.join(dirpath, fname)
            try:
                st = os.stat(full)
                rel = os.path.relpath(full, root_str).replace("\\", "/")
                snap[rel] = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
    return snap


class WorkspaceWatcher:
    """Background polling watcher keeping Tier-2B `.py`/`.ui`/`.md` indexes fresh automatically."""

    def __init__(
        self,
        hub: MultiProjectMemoryHub,
        interval_sec: float = 30.0,
        verbose: bool = True,
    ) -> None:
        self.hub = hub
        self.interval_sec = max(2.0, float(interval_sec))
        self.verbose = verbose
        self._lock = threading.Lock()
        self._watched: Dict[str, List[pathlib.Path]] = {}
        self._snapshots: Dict[Tuple[str, str], Dict[str, Tuple[int, int]]] = {}
        self._last_reindex: Dict[str, Dict[str, Any]] = {}
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.load_from_manifests()

    def load_from_manifests(self) -> None:
        """Discovers `workspace_roots` already stored in each registered project's `manifest.json`."""
        for pid, entry in self.hub.entries.items():
            if entry.is_global:
                continue
            m = load_manifest(entry.cartridge_dir)
            if not m:
                continue
            roots = m.get("tiers", {}).get("tier2b_structural", {}).get("workspace_roots", [])
            for r in roots:
                p = pathlib.Path(str(r))
                if p.exists() and p.is_dir():
                    self.watch(pid, p)

    def watch(self, project_id: str, workspace_dir: str | pathlib.Path) -> None:
        pid = project_id.strip().lower()
        p = pathlib.Path(workspace_dir).resolve()
        if not p.exists() or not p.is_dir():
            return
        with self._lock:
            lst = self._watched.setdefault(pid, [])
            if p not in lst:
                lst.append(p)
                key = (pid, str(p))
                self._snapshots[key] = _snapshot_workspace(p)

    def scan_once(self) -> Dict[str, Any]:
        """
        Checks all watched workspaces once. Re-indexes any project whose `.py`/`.ui`/`.md`
        files changed since the previous snapshot and invalidates its cached retriever.
        """
        reindexed: Dict[str, Any] = {}
        with self._lock:
            items = [(pid, list(paths)) for pid, paths in self._watched.items()]

        for pid, paths in items:
            if pid not in self.hub.entries:
                continue
            entry = self.hub.entries[pid]
            for ws in paths:
                key = (pid, str(ws))
                new_snap = _snapshot_workspace(ws)
                with self._lock:
                    old_snap = self._snapshots.get(key)
                if old_snap is not None and new_snap == old_snap:
                    continue
                try:
                    stats = index_workspace_into_cartridge(
                        workspace_dir=ws,
                        cartridge_dir=entry.cartridge_dir,
                        encoder=self.hub.encoder,
                    )
                    build_or_refresh_manifest(
                        cartridge_dir=entry.cartridge_dir,
                        project_id=pid,
                        description=entry.description,
                        workspace_roots=[str(p) for p in paths],
                    )
                    self.hub.invalidate_project(pid)
                    with self._lock:
                        self._snapshots[key] = new_snap
                        self._last_reindex[pid] = {
                            "workspace": str(ws),
                            "records": stats["structural_record_count"],
                            "symbols": stats["unique_symbols_indexed"],
                            "elapsed_sec": stats["elapsed_seconds"],
                            "updated_at": time.time(),
                        }
                    reindexed[pid] = self._last_reindex[pid]
                    if self.verbose:
                        sys.stderr.write(
                            f"[WorkspaceWatcher] Re-indexed Tier-2B for '{pid}' ({ws}): "
                            f"{stats['structural_record_count']} records, {stats['unique_symbols_indexed']} symbols\n"
                        )
                except Exception as exc:
                    if self.verbose:
                        sys.stderr.write(f"[WorkspaceWatcher] Error indexing '{pid}': {exc}\n")
        return reindexed

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(self.interval_sec):
                self.scan_once()

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": bool(self._thread and self._thread.is_alive()),
                "interval_sec": self.interval_sec,
                "watched": {pid: [str(p) for p in paths] for pid, paths in self._watched.items()},
                "last_reindex": dict(self._last_reindex),
            }
