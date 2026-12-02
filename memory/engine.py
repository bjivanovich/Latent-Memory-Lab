"""
Clean Production Facade (`MemoryEngine`) for integrating the validated multi-tier
memory system into `D:\\unme` (or any external coding agent / chat runtime).

Single entry-point unifying:
- Multi-project cartridge isolation & read-only cross-project routing (`MultiProjectMemoryHub`)
- Dual Gate + optional native C++ `llama-server` `/qml/gate` probe (`NativeQmlGateClient`)
- Multi-topic query decomposition + Reciprocal Rank Fusion (`ThreeStageMemoryRetriever`)
- Live session auto-save & pre-compaction flush (`LiveSessionWriter`)
- Atomic CRUD with PINNED protection (`CartridgeEditor`)
- Two-stage autonomous document ingestion (`AutoMemoryIngestor`)
- Deterministic workspace `.ui`/`.py`/`.md` indexing (`index_workspace_into_cartridge`)
- Unified versioned `manifest.json` per cartridge (`memory.manifest`)
"""

from __future__ import annotations

import pathlib
from typing import Any, Callable, Dict, List, Optional, Sequence

from memory.ingestion.auto_ingestor import (
    AutoMemoryIngestor,
    IngestionReport,
    LocalOpenAIConsolidator,
)
from memory.ingestion.live_session_writer import LiveSessionWriter
from memory.ingestion.structural_indexer import index_workspace_into_cartridge
from memory.manifest import build_or_refresh_manifest, load_manifest
from memory.retrieval.multi_project_router import (
    CrossProjectResult,
    MultiProjectMemoryHub,
)
from memory.retrieval.native_gate_client import NativeQmlGateClient
from memory.retrieval.uncertainty_probe import ResidualUncertaintyProbe
from training.datasets.builder import CanonicalTextEncoder


class MemoryEngine:
    """
    Production facade exposing all memory lifecycle operations behind a clean,
    self-contained Python API with zero dependency on lab benchmarks.
    """

    def __init__(
        self,
        registry_path: str | pathlib.Path,
        default_project: str = "unme",
        upstream_url: str = "http://127.0.0.1:8080",
        encoder: Optional[CanonicalTextEncoder] = None,
        consolidator: Optional[Callable[[int, int, str, str], Dict[str, Any]]] = None,
        autosave: bool = True,
        autosave_tokens: int = 6000,
        autosave_turns: int = 8,
        use_native_gate: bool = True,
        null_threshold: float = 0.50,
        e5_gate_threshold: float = 0.830,
        uncertainty_probe: Optional[ResidualUncertaintyProbe] = None,
        uncertainty_probe_path: Optional[str | pathlib.Path] = None,
        uncertainty_probe_weight: float = 1.0,
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.hub = MultiProjectMemoryHub(
            registry_path=registry_path,
            encoder=encoder,
            null_threshold=null_threshold,
            e5_gate_threshold=e5_gate_threshold,
        )
        self.active_project = default_project.strip().lower()
        self.writer = LiveSessionWriter(
            hub=self.hub,
            consolidator=consolidator,
            upstream_url=self.upstream_url,
            flush_token_threshold=autosave_tokens,
            flush_turn_threshold=autosave_turns,
            enabled=autosave,
        )
        resolved_probe = uncertainty_probe
        if resolved_probe is None and uncertainty_probe_path:
            resolved_probe = ResidualUncertaintyProbe.load(uncertainty_probe_path)
        self.gate_client: Optional[NativeQmlGateClient] = (
            NativeQmlGateClient(
                self.upstream_url,
                uncertainty_probe=resolved_probe,
                uncertainty_probe_weight=uncertainty_probe_weight,
            )
            if use_native_gate
            else None
        )

    def attach_uncertainty_probe(
        self,
        probe_or_path: Optional[ResidualUncertaintyProbe | str | pathlib.Path],
        weight: Optional[float] = None,
    ) -> None:
        """Attach, replace, or clear the ADR-003 residual uncertainty probe on the native gate client."""
        if self.gate_client is None:
            return
        if probe_or_path is None:
            self.gate_client.set_uncertainty_probe(None, weight=weight)
        elif isinstance(probe_or_path, ResidualUncertaintyProbe):
            self.gate_client.set_uncertainty_probe(probe_or_path, weight=weight)
        else:
            self.gate_client.set_uncertainty_probe(
                ResidualUncertaintyProbe.load(probe_or_path), weight=weight
            )

    def _resolve_project(self, project: Optional[str]) -> str:
        return (project or self.active_project).strip().lower()

    def _refresh_manifest(
        self,
        project_id: str,
        workspace_roots: Optional[List[str]] = None,
        native_adapters: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        pid = project_id.strip().lower()
        entry = self.hub.entries[pid]
        return build_or_refresh_manifest(
            cartridge_dir=entry.cartridge_dir,
            project_id=pid,
            description=entry.description,
            workspace_roots=workspace_roots,
            native_adapters=native_adapters,
        )

    # ------------------------------------------------------------------
    # Project & Cartridge Management
    # ------------------------------------------------------------------

    def switch_project(self, project_id: str) -> str:
        pid = project_id.strip().lower()
        if pid not in self.hub.entries:
            raise KeyError(f"Project '{project_id}' is not registered")
        self.active_project = pid
        return self.active_project

    def register_project(
        self,
        project_id: str,
        cartridge_dir: str | pathlib.Path,
        description: str = "",
        aliases: Optional[Sequence[str]] = None,
        linked_readonly: Optional[Sequence[str]] = None,
        is_global: bool = False,
        native_adapters: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        entry = self.hub.register_project(
            project_id=project_id,
            cartridge_dir=cartridge_dir,
            description=description,
            aliases=aliases,
            linked_readonly=linked_readonly,
            is_global=is_global,
        )
        manifest = self._refresh_manifest(entry.project_id, native_adapters=native_adapters)
        return {"project_id": entry.project_id, "cartridge_dir": entry.cartridge_dir, "manifest": manifest}

    def list_projects(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for item in self.hub.list_projects():
            pid = item["project_id"]
            manifest = load_manifest(item["cartridge_dir"])
            entry_info = dict(item)
            entry_info["is_active"] = (pid == self.active_project)
            entry_info["manifest_version"] = manifest.get("schema_version") if manifest else None
            out.append(entry_info)
        return out

    def get_manifest(self, project: Optional[str] = None, refresh: bool = False) -> Dict[str, Any]:
        pid = self._resolve_project(project)
        if pid not in self.hub.entries:
            raise KeyError(f"Unknown project: {pid}")
        if not refresh:
            existing = load_manifest(self.hub.entries[pid].cartridge_dir)
            if existing is not None:
                return existing
        return self._refresh_manifest(pid)

    def refresh_all_manifests(self) -> Dict[str, Dict[str, Any]]:
        return {pid: self._refresh_manifest(pid) for pid in sorted(self.hub.entries)}

    # ------------------------------------------------------------------
    # Retrieval (Dual Gate + Optional Native C++ Gate + Multi-Topic RRF)
    # ------------------------------------------------------------------

    def query(
        self,
        text: str,
        project: Optional[str] = None,
        extra_readonly: Optional[Sequence[str]] = None,
        use_native_gate: bool = True,
        top_k_primary_atomic: int = 4,
        top_k_primary_structural: int = 2,
        top_k_primary_raw: int = 1,
        conversation_id: Optional[str] = None,
        conversation_scope: str = "all",
    ) -> CrossProjectResult:
        pid = self._resolve_project(project)
        stage1_null_prob: Optional[float] = None
        if use_native_gate and self.gate_client is not None and self.gate_client.is_available:
            p_ret = self.hub.get_retriever(pid)
            p_vecs = p_ret.atomic_vecs if p_ret is not None else None
            probe = self.gate_client.probe_query(text, atomic_vecs=p_vecs)
            if probe.available:
                stage1_null_prob = (
                    probe.effective_null_prob
                    if probe.effective_null_prob is not None
                    else probe.null_prob
                )

        return self.hub.retrieve_for_turn(
            query=text,
            primary_project=pid,
            extra_readonly=extra_readonly,
            stage1_null_prob=stage1_null_prob,
            top_k_primary_atomic=top_k_primary_atomic,
            top_k_primary_structural=top_k_primary_structural,
            top_k_primary_raw=top_k_primary_raw,
            conversation_id=conversation_id,
            conversation_scope=conversation_scope,
        )

    # ------------------------------------------------------------------
    # Live Auto-Save, Pre-Compaction & Batch Ingestion
    # ------------------------------------------------------------------

    def record_turn(
        self,
        user_text: str,
        assistant_text: str,
        project: Optional[str] = None,
        conversation_id: str = "",
    ) -> Dict[str, Any]:
        return self.writer.record_turn(
            self._resolve_project(project),
            user_text,
            assistant_text,
            conversation_id=conversation_id,
        )

    def buffer_status(self, project: Optional[str] = None) -> Dict[str, Any]:
        pid = self._resolve_project(project) if project else None
        return self.writer.buffer_summary(pid)

    def flush(self, project: Optional[str] = None, sync: bool = True) -> Dict[str, Any]:
        pid = self._resolve_project(project)
        res = self.writer.flush(pid, sync=sync)
        if sync and res.get("status") == "ok":
            self._refresh_manifest(pid)
        return res

    def ingest_file(
        self,
        doc_path: str | pathlib.Path,
        project: Optional[str] = None,
        window_tokens: int = 8500,
        consolidator: Optional[Callable[[int, int, str, str], Dict[str, Any]]] = None,
    ) -> IngestionReport:
        pid = self._resolve_project(project)
        if pid not in self.hub.entries:
            raise KeyError(f"Unknown project: {pid}")
        cdir = self.hub.entries[pid].cartridge_dir
        eff_cons = consolidator or LocalOpenAIConsolidator(
            base_url=self.upstream_url,
            temperature=0.0,
            max_tokens=2000,
            disable_thinking=True,
        )
        ingestor = AutoMemoryIngestor(
            encoder=self.hub.encoder,
            consolidator=eff_cons,
            window_token_budget=window_tokens,
        )
        report, _, _, _ = ingestor.ingest_file(
            file_path=doc_path,
            project_id=pid,
            output_dir=cdir,
        )
        self.hub.invalidate_project(pid)
        self._refresh_manifest(pid)
        return report

    def index_workspace(
        self,
        workspace_dir: str | pathlib.Path,
        project: Optional[str] = None,
    ) -> Dict[str, Any]:
        pid = self._resolve_project(project)
        if pid not in self.hub.entries:
            raise KeyError(f"Unknown project: {pid}")
        cdir = self.hub.entries[pid].cartridge_dir
        stats = index_workspace_into_cartridge(
            workspace_dir=workspace_dir,
            cartridge_dir=cdir,
            encoder=self.hub.encoder,
        )
        self.hub.invalidate_project(pid)
        prev = load_manifest(cdir) or {}
        roots = list(prev.get("tiers", {}).get("tier2b_structural", {}).get("workspace_roots", []))
        ws_str = str(pathlib.Path(workspace_dir).resolve())
        if ws_str not in roots:
            roots.append(ws_str)
        self._refresh_manifest(pid, workspace_roots=roots)
        return stats

    # ------------------------------------------------------------------
    # Controlled CRUD: Inspect, Remember, Pin, Supersede, Forget, Promote
    # ------------------------------------------------------------------

    def inspect(
        self,
        project: Optional[str] = None,
        topic: Optional[str] = None,
        query: Optional[str] = None,
        conversation_id: Optional[str] = None,
        pinned_only: bool = False,
        include_history: bool = False,
    ) -> Dict[str, Any]:
        return self.hub.inspect_project(
            project_id=self._resolve_project(project),
            topic=topic,
            query=query,
            conversation_id=conversation_id,
            pinned_only=pinned_only,
            include_history=include_history,
        )

    def remember(
        self,
        topic: str,
        summary: str,
        project: Optional[str] = None,
        decision_id: Optional[str] = None,
        rationale: str = "",
        files: Optional[Sequence[str]] = None,
        milestone_state: str = "ACTIVE",
        pinned: bool = False,
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        pid = self._resolve_project(project)
        res = self.hub.remember_decision(
            project_id=pid,
            topic=topic,
            summary=summary,
            decision_id=decision_id,
            rationale=rationale,
            files=files,
            milestone_state=milestone_state,
            pinned=pinned,
            conversation_id=conversation_id,
        )
        self._refresh_manifest(pid)
        return res

    def pin(
        self,
        decision_id: str,
        pinned: bool = True,
        project: Optional[str] = None,
    ) -> Dict[str, Any]:
        pid = self._resolve_project(project)
        res = self.hub.pin_decision(project_id=pid, decision_id=decision_id, pinned=pinned)
        self._refresh_manifest(pid)
        return res

    def forget(
        self,
        decision_id: str,
        project: Optional[str] = None,
        reason: str = "user_requested",
        force: bool = False,
    ) -> Dict[str, Any]:
        pid = self._resolve_project(project)
        res = self.hub.forget_decision(
            project_id=pid, decision_id=decision_id, reason=reason, force=force
        )
        self._refresh_manifest(pid)
        return res

    def supersede(
        self,
        old_decision_id: str,
        new_summary: str,
        project: Optional[str] = None,
        new_decision_id: Optional[str] = None,
        topic: Optional[str] = None,
        rationale: str = "manual_supersede",
        files: Optional[Sequence[str]] = None,
        force_pinned: bool = False,
    ) -> Dict[str, Any]:
        pid = self._resolve_project(project)
        res = self.hub.supersede_decision(
            project_id=pid,
            old_decision_id=old_decision_id,
            new_summary=new_summary,
            new_decision_id=new_decision_id,
            topic=topic,
            rationale=rationale,
            files=files,
            force_pinned=force_pinned,
        )
        self._refresh_manifest(pid)
        return res

    def promote(
        self,
        decision_id: str,
        source_project: Optional[str] = None,
    ) -> Dict[str, Any]:
        src = self._resolve_project(source_project)
        res = self.hub.promote_decision_to_global(src, decision_id)
        if "_global_patterns" in self.hub.entries:
            self._refresh_manifest("_global_patterns")
        return res
