"""
Atomic Cartridge CRUD & Mutation Engine (Controlled Forgetting, Pinning, Superseding,
and Incremental Live Writeback).

Keeps all cartridge artifacts (`atomic_decisions_meta.json`, `atomic_memory_bank.npz`,
`atomic_memory_index.json`, `ledger_full.json`, `tier1_living_state.txt`, and optional
`raw_vault_chunks.jsonl` / `raw_vault_vectors.npz`) strictly synchronized on disk using
crash-resilient atomic writes (`.tmp` -> flush -> `os.replace`).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from memory.ingestion.auto_ingestor import estimate_tokens
from training.datasets.builder import CanonicalTextEncoder


_LOCKS: Dict[str, threading.RLock] = {}
_GLOBAL_LOCK = threading.Lock()


def _cartridge_lock(cartridge_dir: pathlib.Path) -> threading.RLock:
    key = str(cartridge_dir.resolve()).lower()
    with _GLOBAL_LOCK:
        if key not in _LOCKS:
            _LOCKS[key] = threading.RLock()
        return _LOCKS[key]


def _atomic_write_text(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_save_npz(path: pathlib.Path, vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp.npz")
    np.savez_compressed(tmp, vectors=vectors.astype(np.float16))
    os.replace(tmp, path)


def _slugify(value: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned[:48] if cleaned else fallback


def _render_atomic_text(
    topic: str,
    decision_id: str,
    summary: str,
    rationale: str = "",
    milestone_state: str = "ACTIVE",
    files: Optional[Sequence[str]] = None,
    replaces_summary: str = "",
    is_pinned: bool = False,
) -> str:
    pin_tag = " [PINNED]" if is_pinned else ""
    state_tag = f" [{milestone_state}]" if milestone_state and milestone_state != "ACTIVE" else ""
    files_tag = f" [Files: {', '.join(files)}]" if files else ""
    txt = f"[{topic} / {decision_id}]{pin_tag}{state_tag}{files_tag} {summary}"
    if rationale:
        txt += f" (Reason: {rationale})"
    if replaces_summary:
        txt += f" [Replaces obsolete: {replaces_summary}]"
    return txt


class CartridgeEditor:
    """
    Thread-safe mutator for a single project cartridge directory.
    Supports:
    - `remember(...)` / `apply_incremental_updates(...)`: live ADD / SUPERSEDE / APPEND_DETAIL
    - `forget(...)`: reversible controlled forgetting (respecting `is_pinned` protection)
    - `pin(...)`: protect/unprotect critical foundational decisions
    - `supersede(...)`: explicit manual replacement of an obsolete decision
    - `append_raw_vault(...)`: verbatim archival of new live conversation turns
    - `inspect(...)`: structured listing of active, pinned, superseded, and forgotten items
    """

    def __init__(
        self,
        cartridge_dir: str | pathlib.Path,
        encoder: Optional[CanonicalTextEncoder] = None,
    ) -> None:
        self.cartridge_dir = pathlib.Path(cartridge_dir)
        self.cartridge_dir.mkdir(parents=True, exist_ok=True)
        self.encoder = encoder or CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512)
        self._lock = _cartridge_lock(self.cartridge_dir)

    def _load_state(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        meta_path = self.cartridge_dir / "atomic_decisions_meta.json"
        ledger_path = self.cartridge_dir / "ledger_full.json"

        meta: List[Dict[str, Any]] = (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
        )
        ledger: Dict[str, Any] = (
            json.loads(ledger_path.read_text(encoding="utf-8"))
            if ledger_path.exists()
            else {"active": [], "superseded": [], "forgotten": [], "packages": [], "window_logs": []}
        )
        ledger.setdefault("active", [])
        ledger.setdefault("superseded", [])
        ledger.setdefault("forgotten", [])
        return meta, ledger

    def _persist_state(self, meta: List[Dict[str, Any]], ledger: Dict[str, Any]) -> None:
        texts = [m["text"] for m in meta]
        vecs = (
            self.encoder.encode_passages(texts).astype(np.float16)
            if texts
            else np.zeros((0, 768), dtype=np.float16)
        )
        _atomic_write_text(
            self.cartridge_dir / "atomic_decisions_meta.json",
            json.dumps(meta, indent=2, ensure_ascii=True),
        )
        _atomic_write_text(
            self.cartridge_dir / "atomic_memory_index.json",
            json.dumps({t: i for i, t in enumerate(texts)}, indent=2, ensure_ascii=True),
        )
        _atomic_save_npz(self.cartridge_dir / "atomic_memory_bank.npz", vecs)
        _atomic_write_text(
            self.cartridge_dir / "ledger_full.json",
            json.dumps(ledger, indent=2, ensure_ascii=True),
        )
        living_lines = [
            f"- [{m['decision_id']}] ({m.get('parent_topic', 'general')})"
            f"{' [PINNED]' if m.get('is_pinned') else ''} {m['text']}"
            for m in meta
        ]
        _atomic_write_text(
            self.cartridge_dir / "tier1_living_state.txt",
            ("\n".join(living_lines) + "\n") if living_lines else "",
        )

    def render_compact_index(self, max_tokens: int = 2200) -> str:
        with self._lock:
            meta, _ = self._load_state()
            if not meta:
                return "(empty - no decisions recorded yet)"
            lines: List[str] = []
            used = 0
            for m in reversed(meta):
                brief = m["text"].replace("\n", " ").strip()
                if len(brief) > 170:
                    brief = brief[:167] + "..."
                line = f"- [{m['decision_id']}] ({m.get('parent_topic', 'general')}) {brief}"
                toks = estimate_tokens(line)
                if lines and used + toks > max_tokens:
                    break
                lines.append(line)
                used += toks
            lines.reverse()
            return "\n".join(lines)

    def inspect(
        self,
        topic: Optional[str] = None,
        query: Optional[str] = None,
        conversation_id: Optional[str] = None,
        pinned_only: bool = False,
        include_history: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            meta, ledger = self._load_state()
            conv_low = conversation_id.strip().lower() if conversation_id else ""
            filtered = []
            for m in meta:
                if pinned_only and not m.get("is_pinned", False):
                    continue
                if topic and m.get("parent_topic", "").lower() != topic.lower():
                    continue
                if conv_low and str(m.get("conversation_id", "")).strip().lower() != conv_low:
                    continue
                if query and query.lower() not in m["text"].lower() and query.lower() not in m["decision_id"].lower():
                    continue
                filtered.append(m)
            out: Dict[str, Any] = {
                "active_count": len(meta),
                "matched_count": len(filtered),
                "pinned_count": sum(1 for m in meta if m.get("is_pinned", False)),
                "superseded_count": len(ledger.get("superseded", [])),
                "forgotten_count": len(ledger.get("forgotten", [])),
                "conversations": sorted(
                    {str(m.get("conversation_id", "")).strip() for m in meta if str(m.get("conversation_id", "")).strip()}
                ),
                "decisions": filtered,
            }
            if include_history:
                out["superseded"] = ledger.get("superseded", [])
                out["forgotten"] = ledger.get("forgotten", [])
            return out

    def pin(self, decision_id: str, pinned: bool = True) -> Dict[str, Any]:
        with self._lock:
            meta, ledger = self._load_state()
            did_low = decision_id.strip().lower()
            target = next((m for m in meta if m["decision_id"].lower() == did_low), None)
            if target is None:
                raise KeyError(f"Active decision '{decision_id}' not found")
            canonical_id = target["decision_id"]
            target["is_pinned"] = bool(pinned)
            if pinned and "[PINNED]" not in target["text"]:
                target["text"] = target["text"].replace("] ", "] [PINNED] ", 1)
            elif not pinned:
                target["text"] = target["text"].replace(" [PINNED]", "")
            target["approx_tokens"] = estimate_tokens(target["text"])
            for rec in ledger.get("active", []):
                if str(rec.get("decision_id", "")).lower() == did_low:
                    rec["is_pinned"] = bool(pinned)
            self._persist_state(meta, ledger)
            return {"decision_id": canonical_id, "is_pinned": bool(pinned)}

    def forget(
        self,
        decision_id: str,
        reason: str = "user_requested",
        force: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            meta, ledger = self._load_state()
            did_low = decision_id.strip().lower()
            idx = next((i for i, m in enumerate(meta) if m["decision_id"].lower() == did_low), None)
            if idx is None:
                raise KeyError(f"Active decision '{decision_id}' not found")
            item = meta[idx]
            canonical_id = item["decision_id"]
            if item.get("is_pinned", False) and not force:
                raise PermissionError(
                    f"Decision '{canonical_id}' is PINNED (protected). Pass force=True or unpin first."
                )
            removed = meta.pop(idx)
            ledger["active"] = [r for r in ledger["active"] if str(r.get("decision_id", "")).lower() != did_low]
            ledger["forgotten"].append(
                {
                    "decision_id": canonical_id,
                    "parent_topic": removed.get("parent_topic", "general"),
                    "text": removed["text"],
                    "reason": reason,
                    "forgotten_at": time.time(),
                }
            )
            self._persist_state(meta, ledger)
            return {
                "forgotten_id": canonical_id,
                "remaining_active": len(meta),
                "active_count": len(meta),
                "reason": reason,
            }

    def supersede(
        self,
        old_decision_id: str,
        new_summary: str,
        new_decision_id: Optional[str] = None,
        topic: Optional[str] = None,
        rationale: str = "manual_supersede",
        files: Optional[Sequence[str]] = None,
        force_pinned: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            meta, ledger = self._load_state()
            old_low = old_decision_id.strip().lower()
            idx = next((i for i, m in enumerate(meta) if m["decision_id"].lower() == old_low), None)
            if idx is None:
                raise KeyError(f"Active decision '{old_decision_id}' not found")
            old_item = meta[idx]
            canonical_old_id = old_item["decision_id"]
            if old_item.get("is_pinned", False) and not force_pinned:
                raise PermissionError(
                    f"Decision '{canonical_old_id}' is PINNED. Pass force_pinned=True to supersede."
                )
            eff_topic = _slugify(topic or old_item.get("parent_topic", "general"), fallback="general")
            eff_new_id = _slugify(new_decision_id or f"{canonical_old_id}_v2", fallback=f"{canonical_old_id}_v2")
            existing_ids = {m["decision_id"] for m in meta}
            while eff_new_id in existing_ids or eff_new_id == canonical_old_id:
                eff_new_id = f"{eff_new_id}_new"

            old_text = old_item["text"]
            meta.pop(idx)
            ledger["active"] = [r for r in ledger["active"] if str(r.get("decision_id", "")).lower() != old_low]
            ledger["superseded"].append(
                {
                    "decision_id": canonical_old_id,
                    "topic": old_item.get("parent_topic", eff_topic),
                    "summary": old_text,
                    "status": "SUPERSEDED",
                    "superseded_by": eff_new_id,
                    "superseded_at": time.time(),
                }
            )

            new_text = _render_atomic_text(
                topic=eff_topic,
                decision_id=eff_new_id,
                summary=new_summary.strip(),
                rationale=rationale.strip(),
                files=files,
                replaces_summary=old_text[:180],
                is_pinned=old_item.get("is_pinned", False),
            )
            new_entry = {
                "decision_id": eff_new_id,
                "parent_topic": eff_topic,
                "milestone_state": "ACTIVE",
                "files": list(files or []),
                "is_pinned": old_item.get("is_pinned", False),
                "approx_tokens": estimate_tokens(new_text),
                "text": new_text,
            }
            meta.append(new_entry)
            ledger["active"].append(
                {
                    "decision_id": eff_new_id,
                    "topic": eff_topic,
                    "summary": new_summary.strip(),
                    "rationale": rationale.strip(),
                    "status": "ACTIVE",
                    "supersedes_id": canonical_old_id,
                    "files": list(files or []),
                }
            )
            self._persist_state(meta, ledger)
            return {
                "old_decision_id": canonical_old_id,
                "new_decision_id": eff_new_id,
                "active_count": len(meta),
            }

    def remember(
        self,
        topic: str,
        summary: str,
        decision_id: Optional[str] = None,
        rationale: str = "",
        files: Optional[Sequence[str]] = None,
        milestone_state: str = "ACTIVE",
        pinned: bool = False,
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        eff_id = _slugify(
            decision_id or f"{_slugify(topic)}_{int(time.time()) % 100000}",
            fallback="decision",
        )
        res = self.apply_incremental_updates(
            [
                {
                    "action": "ADD",
                    "topic": topic,
                    "decision_id": eff_id,
                    "summary": summary,
                    "rationale": rationale,
                    "files": list(files or []),
                    "milestone_state": milestone_state,
                    "is_pinned": pinned,
                    "conversation_id": (conversation_id or "").strip(),
                }
            ],
            source_label="manual_remember",
            conversation_id=conversation_id,
        )
        res["decision_id"] = eff_id
        res["is_pinned"] = bool(pinned)
        return res

    def apply_incremental_updates(
        self,
        updates: Sequence[Dict[str, Any]],
        source_label: str = "live_autosave",
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Applies LLM-emitted or manual ADD / SUPERSEDE / APPEND_DETAIL updates atomically
        onto an existing cartridge without re-ingesting historical data.
        """
        with self._lock:
            meta, ledger = self._load_state()
            added = 0
            superseded = 0
            appended = 0
            skipped_pinned = 0

            for item in updates:
                if not isinstance(item, dict):
                    continue
                action = str(item.get("action", "ADD")).strip().upper()
                topic = _slugify(str(item.get("topic", "general")), fallback="general")
                summary = str(item.get("summary", "")).strip()
                if not summary:
                    continue
                rationale = str(item.get("rationale", "")).strip()
                files_raw = item.get("files", [])
                files = [str(f).strip() for f in files_raw if str(f).strip()] if isinstance(files_raw, list) else []
                m_state = str(item.get("milestone_state", "ACTIVE")).strip().upper() or "ACTIVE"
                is_pinned = bool(item.get("is_pinned", False))
                conv_tag = str(item.get("conversation_id") or conversation_id or "").strip()
                raw_id = str(item.get("decision_id", "")).strip()
                dec_id = _slugify(raw_id, fallback=f"{topic}_live_{len(meta) + 1}")
                sup_raw = item.get("supersedes_id")

                if action == "APPEND_DETAIL":
                    target = next((m for m in meta if m["decision_id"] == dec_id), None)
                    if target is not None:
                        if summary.lower() not in target["text"].lower():
                            target["text"] = f"{target['text']} | {summary}"
                            target["approx_tokens"] = estimate_tokens(target["text"])
                            appended += 1
                        continue

                if action == "SUPERSEDE":
                    old_key = _slugify(str(sup_raw) if sup_raw else dec_id, fallback="")
                    old_idx = next((i for i, m in enumerate(meta) if m["decision_id"] == old_key), None)
                    if old_idx is not None:
                        old_item = meta[old_idx]
                        if old_item.get("is_pinned", False):
                            skipped_pinned += 1
                            continue
                        meta.pop(old_idx)
                        ledger["active"] = [r for r in ledger["active"] if r.get("decision_id") != old_key]
                        ledger["superseded"].append(
                            {
                                "decision_id": old_key,
                                "topic": old_item.get("parent_topic", topic),
                                "summary": old_item["text"],
                                "status": "SUPERSEDED",
                                "superseded_by": dec_id,
                                "source": source_label,
                                "superseded_at": time.time(),
                            }
                        )
                        existing_ids = {m["decision_id"] for m in meta}
                        if dec_id in existing_ids or dec_id == old_key:
                            dec_id = f"{dec_id}_v{len(ledger['superseded']) + 1}"
                        txt = _render_atomic_text(
                            topic=topic,
                            decision_id=dec_id,
                            summary=summary,
                            rationale=rationale,
                            milestone_state=m_state,
                            files=files,
                            replaces_summary=old_item["text"][:160],
                            is_pinned=is_pinned,
                        )
                        meta.append(
                            {
                                "decision_id": dec_id,
                                "parent_topic": topic,
                                "milestone_state": m_state,
                                "files": files,
                                "is_pinned": is_pinned,
                                "conversation_id": conv_tag,
                                "approx_tokens": estimate_tokens(txt),
                                "text": txt,
                            }
                        )
                        ledger["active"].append(
                            {
                                "decision_id": dec_id,
                                "topic": topic,
                                "summary": summary,
                                "rationale": rationale,
                                "status": "ACTIVE",
                                "supersedes_id": old_key,
                                "files": files,
                                "source": source_label,
                            }
                        )
                        superseded += 1
                        continue

                # Default ADD (skip near-exact duplicate summary)
                if any(summary.lower() in m["text"].lower() for m in meta):
                    continue
                existing_ids = {m["decision_id"] for m in meta}
                while dec_id in existing_ids:
                    dec_id = f"{dec_id}_{len(meta) + 1}"
                txt = _render_atomic_text(
                    topic=topic,
                    decision_id=dec_id,
                    summary=summary,
                    rationale=rationale,
                    milestone_state=m_state,
                    files=files,
                    is_pinned=is_pinned,
                )
                meta.append(
                    {
                        "decision_id": dec_id,
                        "parent_topic": topic,
                        "milestone_state": m_state,
                        "files": files,
                        "is_pinned": is_pinned,
                        "conversation_id": conv_tag,
                        "approx_tokens": estimate_tokens(txt),
                        "text": txt,
                    }
                )
                ledger["active"].append(
                    {
                        "decision_id": dec_id,
                        "topic": topic,
                        "summary": summary,
                        "rationale": rationale,
                        "status": "ACTIVE",
                        "files": files,
                        "source": source_label,
                    }
                )
                added += 1

            if added or superseded or appended:
                self._persist_state(meta, ledger)

            return {
                "added": added,
                "superseded": superseded,
                "appended": appended,
                "skipped_pinned": skipped_pinned,
                "active_total": len(meta),
                "active_count": len(meta),
            }

    def append_raw_vault(
        self,
        chunks_text: Sequence[str],
        header: str = "live_session",
        conversation_id: Optional[str] = None,
    ) -> int:
        """Appends new verbatim turn chunks directly into Tier-3 Raw Vault."""
        clean = [t.strip() for t in chunks_text if t and t.strip()]
        if not clean:
            return 0
        conv_tag = (conversation_id or "").strip()
        with self._lock:
            chunks_path = self.cartridge_dir / "raw_vault_chunks.jsonl"
            vecs_path = self.cartridge_dir / "raw_vault_vectors.npz"
            existing_chunks: List[Dict[str, Any]] = []
            if chunks_path.exists():
                existing_chunks = [
                    json.loads(ln)
                    for ln in chunks_path.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            start_id = len(existing_chunks)
            last_line = existing_chunks[-1]["end_line"] if existing_chunks else 0

            new_records: List[Dict[str, Any]] = []
            for offset, txt in enumerate(clean):
                n_lines = txt.count("\n") + 1
                rec = {
                    "chunk_id": start_id + offset,
                    "start_line": last_line + 1,
                    "end_line": last_line + n_lines,
                    "header": header,
                    "conversation_id": conv_tag,
                    "text": txt,
                    "approx_tokens": estimate_tokens(txt),
                }
                last_line += n_lines
                new_records.append(rec)

            new_vecs = self.encoder.encode_passages(clean).astype(np.float16)
            if vecs_path.exists():
                with np.load(vecs_path, allow_pickle=False) as old_b:
                    old_vecs = old_b["vectors"].astype(np.float16)
                all_vecs = np.concatenate([old_vecs, new_vecs], axis=0) if len(old_vecs) else new_vecs
            else:
                all_vecs = new_vecs

            all_chunks = existing_chunks + new_records
            _atomic_write_text(
                chunks_path,
                "\n".join(json.dumps(c, ensure_ascii=True) for c in all_chunks) + "\n",
            )
            _atomic_save_npz(vecs_path, all_vecs)
            return len(new_records)
