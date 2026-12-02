"""
Multi-Project Memory Hub with Strict Isolation + Controlled Read-Only Cross-Project Routing.

Architecture:
- `registry.json` maps each project_id (e.g. `unme`, `qwen_memory_lab`, `aibot`, `_global_patterns`)
  to its isolated cartridge directory, aliases, and permanent `linked_readonly` projects.
- Primary Project = Read + Write (never polluted by other projects).
- Referenced / Linked / On-Demand Projects = STRICTLY READ-ONLY.
- Three cross-project mechanisms:
  1. Permanent `linked_readonly` links (e.g. `unme` -> `["qwen_memory_lab", "_global_patterns"]`).
  2. Explicit model-spec mounts (e.g. `qwen38@unme+aibot` or `qwen38@unme+all`).
  3. On-demand natural-language detection: if the user's message explicitly mentions another
     registered project name/alias (e.g. "revisa en aibot como..."), that cartridge is mounted
     read-only for that single turn and labeled `[REFERENCIA SOLO-LECTURA: aibot]`.
- Pattern Promotion: `promote_decision_to_global(...)` copies any verified reusable patch or
  guideline into `_global_patterns` so all future projects inherit it cleanly.
"""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from memory.ingestion.auto_ingestor import estimate_tokens
from memory.retrieval.cartridge_editor import CartridgeEditor
from memory.retrieval.three_stage_retriever import (
    RetrievalResult,
    RetrievedMemoryItem,
    ThreeStageMemoryRetriever,
)
from training.datasets.builder import CanonicalTextEncoder


@dataclass
class ProjectCartridgeEntry:
    project_id: str
    cartridge_dir: str
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    linked_readonly: List[str] = field(default_factory=list)
    is_global: bool = False


@dataclass
class CrossProjectResult:
    primary_project: str
    mounted_readonly: List[str]
    on_demand_mounted: List[str]
    triggered: bool
    primary_result: Optional[RetrievalResult]
    reference_results: Dict[str, RetrievalResult] = field(default_factory=dict)
    total_memory_tokens: int = 0
    formatted_prompt: str = ""


def parse_model_project_spec(
    model_field: str,
    default_project: str = "unme",
) -> Tuple[str, str, List[str]]:
    """
    Parses OpenAI-compatible virtual model identifiers for Paseo / CLI clients:
    - "qwen38@unme"            -> ("qwen38", "unme", [])
    - "qwen38@unme+aibot"      -> ("qwen38", "unme", ["aibot"])
    - "qwen38@unme+all"        -> ("qwen38", "unme", ["all"])
    - "Qwen3.8-27B"            -> ("Qwen3.8-27B", default_project, [])
    """
    if "@" not in model_field:
        return model_field, default_project, []
    base_model, spec = model_field.rsplit("@", 1)
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        return base_model, default_project, []
    return base_model, parts[0], parts[1:]


class MultiProjectMemoryHub:
    """
    Coordinates multiple isolated ThreeStageMemoryRetriever cartridges with strict
    read/write boundaries and lazy cartridge loading (~5 ms per cartridge).
    """

    def __init__(
        self,
        registry_path: str | pathlib.Path,
        encoder: Optional[CanonicalTextEncoder] = None,
        null_threshold: float = 0.50,
        e5_gate_threshold: float = 0.830,
    ) -> None:
        self.registry_path = pathlib.Path(registry_path)
        self.encoder = encoder or CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512)
        self.null_threshold = null_threshold
        self.e5_gate_threshold = e5_gate_threshold
        self.entries: Dict[str, ProjectCartridgeEntry] = {}
        self._retrievers: Dict[str, ThreeStageMemoryRetriever] = {}
        if self.registry_path.exists():
            self.load_registry()

    def load_registry(self) -> None:
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        self.entries.clear()
        for pid, cfg in raw.get("projects", {}).items():
            self.entries[pid.lower()] = ProjectCartridgeEntry(
                project_id=pid.lower(),
                cartridge_dir=str(cfg["cartridge_dir"]),
                description=str(cfg.get("description", "")),
                aliases=[a.lower() for a in cfg.get("aliases", [])],
                linked_readonly=[r.lower() for r in cfg.get("linked_readonly", [])],
                is_global=bool(cfg.get("is_global", pid.lower().startswith("_global"))),
            )

    def save_registry(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "projects": {
                pid: {
                    "cartridge_dir": e.cartridge_dir,
                    "description": e.description,
                    "aliases": e.aliases,
                    "linked_readonly": e.linked_readonly,
                    "is_global": e.is_global,
                }
                for pid, e in sorted(self.entries.items())
            },
        }
        self.registry_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )

    def register_project(
        self,
        project_id: str,
        cartridge_dir: str | pathlib.Path,
        description: str = "",
        aliases: Optional[Sequence[str]] = None,
        linked_readonly: Optional[Sequence[str]] = None,
        is_global: bool = False,
        persist: bool = True,
    ) -> ProjectCartridgeEntry:
        pid = project_id.strip().lower()
        entry = ProjectCartridgeEntry(
            project_id=pid,
            cartridge_dir=str(cartridge_dir),
            description=description,
            aliases=[a.strip().lower() for a in (aliases or []) if a.strip()],
            linked_readonly=[r.strip().lower() for r in (linked_readonly or []) if r.strip()],
            is_global=is_global or pid.startswith("_global"),
        )
        self.entries[pid] = entry
        self._retrievers.pop(pid, None)
        if persist:
            self.save_registry()
        return entry

    def list_projects(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for pid, e in sorted(self.entries.items()):
            cdir = pathlib.Path(e.cartridge_dir)
            atomic_cnt = 0
            struct_cnt = 0
            if (cdir / "atomic_decisions_meta.json").exists():
                atomic_cnt = len(json.loads((cdir / "atomic_decisions_meta.json").read_text(encoding="utf-8")))
            if (cdir / "structural_items_meta.json").exists():
                struct_cnt = len(json.loads((cdir / "structural_items_meta.json").read_text(encoding="utf-8")))
            out.append(
                {
                    "project_id": pid,
                    "cartridge_dir": e.cartridge_dir,
                    "description": e.description,
                    "aliases": e.aliases,
                    "linked_readonly": e.linked_readonly,
                    "is_global": e.is_global,
                    "atomic_decisions": atomic_cnt,
                    "structural_records": struct_cnt,
                }
            )
        return out

    def get_retriever(self, project_id: str) -> Optional[ThreeStageMemoryRetriever]:
        pid = project_id.lower()
        if pid not in self.entries:
            return None
        if pid not in self._retrievers:
            cdir = pathlib.Path(self.entries[pid].cartridge_dir)
            if not cdir.exists():
                return None
            self._retrievers[pid] = ThreeStageMemoryRetriever(
                cartridge_dir=cdir,
                encoder=self.encoder,
                null_threshold=self.null_threshold,
                e5_gate_threshold=self.e5_gate_threshold,
            )
        return self._retrievers[pid]

    def detect_mentioned_projects(self, query: str, exclude: Sequence[str]) -> List[str]:
        """
        Detects if the user's prompt explicitly names another registered project (or alias)
        for on-demand read-only cross-project retrieval (e.g. 'busca en aibot...', 'en todos los proyectos').
        """
        q_low = query.lower()
        excl = {x.lower() for x in exclude}
        # Explicit request to search across all projects
        if any(
            phrase in q_low
            for phrase in (
                "todos los proyectos",
                "all projects",
                "cruzar proyectos",
                "cruce global",
            )
        ):
            return [pid for pid in sorted(self.entries) if pid not in excl]

        found: List[str] = []
        for pid, entry in self.entries.items():
            if pid in excl or entry.is_global:
                continue
            names_to_check = [pid] + list(entry.aliases)
            for nm in names_to_check:
                if len(nm) < 3:
                    continue
                if re.search(rf"\b{re.escape(nm)}\b", q_low):
                    found.append(pid)
                    break
        return sorted(set(found))

    def ensure_project(
        self,
        project_id: str,
        description: str = "",
        linked_readonly: Optional[Sequence[str]] = None,
    ) -> ProjectCartridgeEntry:
        """Returns existing entry or auto-creates an isolated cartridge (e.g. `general` or `chat_<topic>`)."""
        pid = re.sub(r"[^a-z0-9_-]+", "_", project_id.strip().lower()).strip("_") or "general"
        if pid in self.entries:
            return self.entries[pid]
        base_dir = self.registry_path.parent
        cdir = (base_dir / "chats" / pid) if pid.startswith("chat_") else (base_dir / f"{pid}_cartridge")
        cdir.mkdir(parents=True, exist_ok=True)
        refs = list(linked_readonly) if linked_readonly is not None else (
            ["_global_patterns"] if "_global_patterns" in self.entries else []
        )
        entry = self.register_project(
            project_id=pid,
            cartridge_dir=cdir,
            description=description or f"Auto-created isolated cartridge for '{pid}'",
            aliases=[pid],
            linked_readonly=refs,
            is_global=False,
        )
        from memory.manifest import build_or_refresh_manifest
        build_or_refresh_manifest(cartridge_dir=cdir, project_id=pid, description=entry.description)
        return entry

    def retrieve_for_turn(
        self,
        query: str,
        primary_project: str,
        extra_readonly: Optional[Sequence[str]] = None,
        stage1_null_prob: Optional[float] = None,
        top_k_primary_atomic: int = 4,
        top_k_primary_structural: int = 2,
        top_k_primary_raw: int = 1,
        top_k_ref_atomic: int = 3,
        top_k_ref_structural: int = 3,
        conversation_id: Optional[str] = None,
        conversation_scope: str = "all",
    ) -> CrossProjectResult:
        """
        Executes isolated primary retrieval + permanent linked_readonly + on-demand
        cross-project read-only retrieval, labeling every retrieved item with its exact source.
        """
        primary_pid = primary_project.strip().lower()
        primary_entry = self.entries.get(primary_pid)

        # Build read-only mount list: linked_readonly + explicit extras + natural-language mentions
        readonly_list: List[str] = []
        if primary_entry is not None:
            for r in primary_entry.linked_readonly:
                if r != primary_pid and r in self.entries and r not in readonly_list:
                    readonly_list.append(r)

        explicit_set = [x.strip().lower() for x in (extra_readonly or []) if x.strip()]
        if "all" in explicit_set:
            for pid in sorted(self.entries):
                if pid != primary_pid and pid not in readonly_list:
                    readonly_list.append(pid)
        else:
            for r in explicit_set:
                if r != primary_pid and r in self.entries and r not in readonly_list:
                    readonly_list.append(r)

        on_demand = self.detect_mentioned_projects(query, exclude=[primary_pid] + readonly_list)
        for r in on_demand:
            if r not in readonly_list:
                readonly_list.append(r)

        # Encode query ONCE and share the 768-dim vector across all mounted cartridges (~8 ms total)
        primary_ret = self.get_retriever(primary_pid)
        q_vec: Optional[np.ndarray] = None
        if primary_ret is not None:
            q_vec = primary_ret.encode_query(query)
        else:
            for r in readonly_list:
                rr = self.get_retriever(r)
                if rr is not None:
                    q_vec = rr.encode_query(query)
                    break

        primary_res: Optional[RetrievalResult] = None
        if primary_ret is not None and q_vec is not None:
            primary_res = primary_ret.retrieve(
                query=query,
                stage1_null_prob=stage1_null_prob,
                q_vec=q_vec,
                top_k_atomic=top_k_primary_atomic,
                top_k_structural=top_k_primary_structural,
                top_k_raw=top_k_primary_raw,
                conversation_id=conversation_id,
                conversation_scope=conversation_scope,
            )

        ref_results: Dict[str, RetrievalResult] = {}
        for ref_pid in readonly_list:
            ref_ret = self.get_retriever(ref_pid)
            if ref_ret is None or q_vec is None:
                continue
            # If the user explicitly asked for this project (on-demand or +project), force retrieval!
            force_ref = (ref_pid in on_demand) or (ref_pid in explicit_set)
            ref_res = ref_ret.retrieve(
                query=query,
                stage1_null_prob=None,  # Reference cartridges use entity + E5 gate (or explicit force)
                q_vec=q_vec,
                top_k_atomic=top_k_ref_atomic,
                top_k_structural=top_k_ref_structural,
                top_k_raw=1 if force_ref else 0,
                force_trigger=force_ref,
            )
            if ref_res.gate.triggered and (
                ref_res.atomic_items or ref_res.structural_items or ref_res.raw_vault_items
            ):
                ref_results[ref_pid] = ref_res

        any_triggered = bool(
            (primary_res is not None and primary_res.gate.triggered and (
                primary_res.atomic_items or primary_res.structural_items or primary_res.raw_vault_items
            ))
            or bool(ref_results)
        )

        # Format strictly provenance-tagged prompt
        if not any_triggered:
            return CrossProjectResult(
                primary_project=primary_pid,
                mounted_readonly=readonly_list,
                on_demand_mounted=on_demand,
                triggered=False,
                primary_result=primary_res,
                reference_results={},
                total_memory_tokens=0,
                formatted_prompt=query,
            )

        sections: List[str] = []
        total_toks = 0

        if primary_res is not None and primary_res.gate.triggered:
            has_p = primary_res.atomic_items or primary_res.structural_items or primary_res.raw_vault_items
            if has_p:
                sections.append(
                    f"=== [PROYECTO ACTIVO: {primary_pid}] (PRIORIDAD MAXIMA SI HAY CONFLICTO) ==="
                )
                for it in primary_res.atomic_items:
                    sections.append(f"- {it.text}")
                for it in primary_res.structural_items:
                    sections.append(it.text)
                for it in primary_res.raw_vault_items:
                    sections.append(f"[Evidencia literal {it.topic_or_lines}]\n{it.text}")
                sections.append("")
                total_toks += primary_res.total_memory_tokens

        for ref_pid, rres in ref_results.items():
            is_glob = self.entries[ref_pid].is_global
            tag = f"[PATRON GLOBAL: {ref_pid}]" if is_glob else f"[REFERENCIA SOLO-LECTURA: {ref_pid}]"
            sections.append(f"=== {tag} (SOLO CONSULTA / NO SOBRESCRIBE {primary_pid}) ===")
            for it in rres.atomic_items:
                sections.append(f"- {it.text}")
            for it in rres.structural_items:
                sections.append(it.text)
            for it in rres.raw_vault_items:
                sections.append(f"[Evidencia literal {ref_pid} {it.topic_or_lines}]\n{it.text}")
            sections.append("")
            total_toks += rres.total_memory_tokens

        sections.append(f"=== PREGUNTA DEL USUARIO ===\n{query}")
        formatted = "\n".join(sections)

        return CrossProjectResult(
            primary_project=primary_pid,
            mounted_readonly=readonly_list,
            on_demand_mounted=on_demand,
            triggered=True,
            primary_result=primary_res,
            reference_results=ref_results,
            total_memory_tokens=total_toks,
            formatted_prompt=formatted,
        )

    def promote_decision_to_global(
        self,
        source_project: str,
        decision_id: str,
        global_project_id: str = "_global_patterns",
    ) -> Dict[str, Any]:
        """
        Promotes a specific reusable decision/patch from `source_project` into the shared
        `_global_patterns` cartridge so all projects inherit it read-only.
        """
        src_pid = source_project.strip().lower()
        if src_pid not in self.entries:
            raise KeyError(f"Unknown source project: {source_project}")
        src_dir = pathlib.Path(self.entries[src_pid].cartridge_dir)
        src_meta = json.loads((src_dir / "atomic_decisions_meta.json").read_text(encoding="utf-8"))
        match = next((m for m in src_meta if m["decision_id"] == decision_id), None)
        if match is None:
            raise KeyError(f"Decision '{decision_id}' not found in project '{src_pid}'")

        g_pid = global_project_id.strip().lower()
        if g_pid not in self.entries:
            g_dir = self.registry_path.parent / "global_patterns_cartridge"
            self.register_project(
                project_id=g_pid,
                cartridge_dir=g_dir,
                description="Reusable cross-project patterns, patches, and engineering rules",
                is_global=True,
            )
        else:
            g_dir = pathlib.Path(self.entries[g_pid].cartridge_dir)
        g_dir.mkdir(parents=True, exist_ok=True)

        g_meta_path = g_dir / "atomic_decisions_meta.json"
        g_bank_path = g_dir / "atomic_memory_bank.npz"
        g_idx_path = g_dir / "atomic_memory_index.json"

        existing_meta: List[Dict[str, Any]] = (
            json.loads(g_meta_path.read_text(encoding="utf-8")) if g_meta_path.exists() else []
        )
        promoted_id = f"{src_pid}__{decision_id}"
        existing_meta = [m for m in existing_meta if m["decision_id"] != promoted_id]
        promoted_text = f"[global_pattern from {src_pid} / {decision_id}] {match['text']}"
        existing_meta.append(
            {
                "decision_id": promoted_id,
                "parent_topic": "global_patterns",
                "origin_project": src_pid,
                "approx_tokens": estimate_tokens(promoted_text),
                "text": promoted_text,
            }
        )

        texts = [m["text"] for m in existing_meta]
        vecs = self.encoder.encode_passages(texts).astype(np.float16)
        g_meta_path.write_text(json.dumps(existing_meta, indent=2, ensure_ascii=True), encoding="utf-8")
        g_idx_path.write_text(
            json.dumps({t: i for i, t in enumerate(texts)}, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        np.savez_compressed(g_bank_path, vectors=vecs)
        self._retrievers.pop(g_pid, None)
        return {"promoted_id": promoted_id, "global_count": len(existing_meta)}

    def invalidate_project(self, project_id: str) -> None:
        """Drops the cached retriever so the next turn hot-reloads updated cartridge vectors."""
        self._retrievers.pop(project_id.strip().lower(), None)

    def get_editor(self, project_id: str) -> CartridgeEditor:
        pid = project_id.strip().lower()
        if pid not in self.entries:
            raise KeyError(f"Unknown project: {project_id}")
        return CartridgeEditor(self.entries[pid].cartridge_dir, encoder=self.encoder)

    def inspect_project(
        self,
        project_id: str,
        topic: Optional[str] = None,
        query: Optional[str] = None,
        conversation_id: Optional[str] = None,
        pinned_only: bool = False,
        include_history: bool = False,
    ) -> Dict[str, Any]:
        return self.get_editor(project_id).inspect(
            topic=topic,
            query=query,
            conversation_id=conversation_id,
            pinned_only=pinned_only,
            include_history=include_history,
        )

    def forget_decision(
        self,
        project_id: str,
        decision_id: str,
        reason: str = "user_requested",
        force: bool = False,
    ) -> Dict[str, Any]:
        res = self.get_editor(project_id).forget(decision_id=decision_id, reason=reason, force=force)
        self.invalidate_project(project_id)
        return res

    def pin_decision(
        self,
        project_id: str,
        decision_id: str,
        pinned: bool = True,
    ) -> Dict[str, Any]:
        res = self.get_editor(project_id).pin(decision_id=decision_id, pinned=pinned)
        self.invalidate_project(project_id)
        return res

    def supersede_decision(
        self,
        project_id: str,
        old_decision_id: str,
        new_summary: str,
        new_decision_id: Optional[str] = None,
        topic: Optional[str] = None,
        rationale: str = "manual_supersede",
        files: Optional[Sequence[str]] = None,
        force_pinned: bool = False,
    ) -> Dict[str, Any]:
        res = self.get_editor(project_id).supersede(
            old_decision_id=old_decision_id,
            new_summary=new_summary,
            new_decision_id=new_decision_id,
            topic=topic,
            rationale=rationale,
            files=files,
            force_pinned=force_pinned,
        )
        self.invalidate_project(project_id)
        return res

    def remember_decision(
        self,
        project_id: str,
        topic: str,
        summary: str,
        decision_id: Optional[str] = None,
        rationale: str = "",
        files: Optional[Sequence[str]] = None,
        milestone_state: str = "ACTIVE",
        pinned: bool = False,
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        res = self.get_editor(project_id).remember(
            topic=topic,
            summary=summary,
            decision_id=decision_id,
            rationale=rationale,
            files=files,
            milestone_state=milestone_state,
            pinned=pinned,
            conversation_id=conversation_id,
        )
        self.invalidate_project(project_id)
        return res
