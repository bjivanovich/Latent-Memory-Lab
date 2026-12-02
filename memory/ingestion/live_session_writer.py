"""
Live Session Auto-Save, Past-Chat Backfill, Tool-Call Capture & Pre-Compaction Writer.

Sits behind the OpenAI-compatible Memory Proxy (or UNME engine) and records completed
`(user_text, assistant_text)` turns per active `primary_project`:
- Persistent deduplication (`seen_turn_hashes.json` per cartridge): opening an already-started
  conversation automatically backfills all unseen past turns (`backfill_history`) AND records
  all future turns with zero duplicates.
- Captures BOTH regular `content` and agent `tool_calls` + concise `tool` result summaries
  (so coding agents like Paseo that chain tool calls never lose actions/edits).
- Idle-aware background flush: when sharing the same `llama-server`, waits briefly for any
  in-flight user generation to finish before running consolidation (or uses a dedicated
  `consolidator_url` if configured).
- Archives verbatim turns to Tier-3 Raw Vault, consolidates incrementally (`ADD`/`SUPERSEDE`/
  `APPEND_DETAIL`), refreshes `manifest.json`, and hot-reloads the retriever immediately.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from memory.ingestion.auto_ingestor import (
    LocalOpenAIConsolidator,
    estimate_tokens,
)
from memory.manifest import build_or_refresh_manifest
from memory.retrieval.cartridge_editor import CartridgeEditor
from memory.retrieval.multi_project_router import MultiProjectMemoryHub

_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", flags=re.DOTALL)
_MAX_SEEN_HASHES = 5000


def strip_leading_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        return "\n".join(parts)
    return ""


def _strip_injected_memory_prefix(user_text: str) -> str:
    """Removes any proxy-injected memory block if a client echoed it back in history."""
    if not user_text:
        return ""
    for marker in ("\n[Pregunta del usuario]:\n", "\nUser question:\n", "\n---\nPregunta:\n"):
        if marker in user_text and ("[PROYECTO ACTIVO" in user_text or "[MEMORIA" in user_text):
            return user_text.split(marker, 1)[1].strip()
    return user_text.strip()


def format_tool_calls_summary(tool_calls: Any, max_arg_chars: int = 180) -> str:
    """Formats OpenAI-style `tool_calls` list into concise, decision-preserving text lines."""
    if not isinstance(tool_calls, list) or not tool_calls:
        return ""
    lines: List[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or tc.get("name") or "tool").strip()
        raw_args = fn.get("arguments", "")
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args, ensure_ascii=True)
        else:
            args_str = str(raw_args or "").strip()
        args_str = " ".join(args_str.split())
        if len(args_str) > max_arg_chars:
            args_str = args_str[: max_arg_chars - 3] + "..."
        lines.append(f"[Tool Call: {name}({args_str})]")
    return "\n".join(lines)


def extract_completed_turns_from_messages(
    messages: Sequence[Dict[str, Any]],
    exclude_last_user_turn: bool = True,
) -> List[Tuple[str, str]]:
    """
    Extracts completed `(user_text, assistant_and_tools_text)` pairs from an OpenAI
    `messages` array, folding `tool_calls` and truncated `role='tool'` outputs into
    the corresponding assistant turn so agent workflows are never lost.
    """
    if not isinstance(messages, Sequence) or not messages:
        return []

    end_idx = len(messages)
    if exclude_last_user_turn:
        for i in range(len(messages) - 1, -1, -1):
            if str(messages[i].get("role", "")).lower() == "user":
                end_idx = i
                break

    turns: List[Tuple[str, str]] = []
    cur_user = ""
    cur_asst_parts: List[str] = []

    def _commit() -> None:
        nonlocal cur_user, cur_asst_parts
        u_clean = _strip_injected_memory_prefix(cur_user)
        a_clean = "\n".join(p for p in cur_asst_parts if p).strip()
        if u_clean and a_clean:
            turns.append((u_clean, a_clean))
        cur_user = ""
        cur_asst_parts = []

    for msg in messages[:end_idx]:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).lower()
        if role == "system":
            continue
        if role == "user":
            if cur_user and cur_asst_parts:
                _commit()
            u_txt = _extract_message_text(msg.get("content", "")).strip()
            if u_txt:
                cur_user = f"{cur_user}\n{u_txt}".strip() if cur_user else u_txt
        elif role == "assistant":
            txt = strip_leading_think(_extract_message_text(msg.get("content", "")))
            if txt:
                cur_asst_parts.append(txt)
            tc_summary = format_tool_calls_summary(msg.get("tool_calls"))
            if tc_summary:
                cur_asst_parts.append(tc_summary)
        elif role == "tool":
            t_name = str(msg.get("name") or "tool").strip()
            t_txt = " ".join(_extract_message_text(msg.get("content", "")).split())
            if t_txt:
                if len(t_txt) > 260:
                    t_txt = t_txt[:257] + "..."
                cur_asst_parts.append(f"[Tool Result ({t_name}): {t_txt}]")

    if cur_user and cur_asst_parts:
        _commit()
    return turns


def turn_fingerprint(user_text: str, assistant_text: str) -> str:
    norm_u = " ".join(user_text.strip().split())
    norm_a = " ".join(assistant_text.strip().split())
    return hashlib.sha1(f"{norm_u}\n---\n{norm_a}".encode("utf-8", errors="ignore")).hexdigest()[:16]


@dataclass
class BufferedTurn:
    timestamp: float
    user_text: str
    assistant_text: str
    approx_tokens: int
    fingerprint: str
    conversation_id: str = ""


@dataclass
class FlushStatus:
    project_id: str
    status: str  # "idle" | "running" | "ok" | "error"
    turns_flushed: int = 0
    tokens_flushed: int = 0
    raw_chunks_added: int = 0
    added: int = 0
    superseded: int = 0
    appended: int = 0
    elapsed_sec: float = 0.0
    error: str = ""
    finished_at: float = 0.0


class LiveSessionWriter:
    """
    Thread-safe incremental writeback manager for live conversations.
    Strictly writes ONLY to the active `primary_project` (never to read-only references).
    """

    def __init__(
        self,
        hub: MultiProjectMemoryHub,
        consolidator: Optional[Callable[[int, int, str, str], Dict[str, Any]]] = None,
        upstream_url: str = "http://127.0.0.1:8080",
        consolidator_url: Optional[str] = None,
        model_name: str = "local-model",
        flush_token_threshold: int = 6000,
        flush_turn_threshold: int = 8,
        enabled: bool = True,
        is_upstream_busy: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.hub = hub
        self.enabled = enabled
        self.flush_token_threshold = max(200, int(flush_token_threshold))
        self.flush_turn_threshold = max(1, int(flush_turn_threshold))
        self._has_dedicated_consolidator = bool(
            consolidator_url and consolidator_url.rstrip("/") != upstream_url.rstrip("/")
        )
        eff_cons_url = (consolidator_url or upstream_url).rstrip("/")
        self.consolidator = consolidator or LocalOpenAIConsolidator(
            base_url=eff_cons_url,
            model=model_name,
            temperature=0.0,
            max_tokens=2000,
            timeout_seconds=180.0,
            disable_thinking=True,
            max_retries=1,
        )
        self._is_upstream_busy = is_upstream_busy
        self._buf_lock = threading.Lock()
        self._buffers: Dict[str, List[BufferedTurn]] = {}
        self._flush_locks: Dict[str, threading.Lock] = {}
        self._last_status: Dict[str, FlushStatus] = {}
        self._seen_hashes: Dict[str, Set[str]] = {}
        self._seen_order: Dict[str, List[str]] = {}

    def _get_flush_lock(self, project_id: str) -> threading.Lock:
        with self._buf_lock:
            if project_id not in self._flush_locks:
                self._flush_locks[project_id] = threading.Lock()
            return self._flush_locks[project_id]

    def _ensure_seen_loaded(self, pid: str) -> Set[str]:
        """Must be called with self._buf_lock held."""
        if pid in self._seen_hashes:
            return self._seen_hashes[pid]
        hashes_list: List[str] = []
        entry = self.hub.entries.get(pid)
        if entry is not None:
            p = pathlib.Path(entry.cartridge_dir) / "seen_turn_hashes.json"
            if p.exists():
                try:
                    loaded = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        hashes_list = [str(x) for x in loaded[-_MAX_SEEN_HASHES:]]
                except Exception:
                    hashes_list = []
        self._seen_order[pid] = hashes_list
        self._seen_hashes[pid] = set(hashes_list)
        return self._seen_hashes[pid]

    def _persist_seen_hashes(self, pid: str, new_fps: Sequence[str]) -> None:
        entry = self.hub.entries.get(pid)
        if entry is None or not new_fps:
            return
        with self._buf_lock:
            seen = self._ensure_seen_loaded(pid)
            order = self._seen_order[pid]
            for fp in new_fps:
                if fp not in seen:
                    seen.add(fp)
                    order.append(fp)
            if len(order) > _MAX_SEEN_HASHES:
                order[:] = order[-_MAX_SEEN_HASHES:]
                self._seen_hashes[pid] = set(order)
            snapshot = list(order)

        p = pathlib.Path(entry.cartridge_dir) / "seen_turn_hashes.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(snapshot, ensure_ascii=True))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)

    def record_turn(
        self,
        project_id: str,
        user_text: str,
        assistant_text: str,
        conversation_id: str = "",
    ) -> Dict[str, Any]:
        """
        Records a completed chat turn into the primary project's buffer (deduplicated).
        Automatically triggers a non-blocking background flush when threshold is reached.
        """
        pid = project_id.strip().lower()
        if not self.enabled or pid not in self.hub.entries or self.hub.entries[pid].is_global:
            return {"buffered": False, "auto_flush_triggered": False}

        u_clean = _strip_injected_memory_prefix(user_text)
        a_clean = strip_leading_think(assistant_text)
        if not u_clean and not a_clean:
            return {"buffered": False, "auto_flush_triggered": False}

        fp = turn_fingerprint(u_clean, a_clean)
        toks = estimate_tokens(u_clean) + estimate_tokens(a_clean)
        turn = BufferedTurn(
            timestamp=time.time(),
            user_text=u_clean,
            assistant_text=a_clean,
            approx_tokens=toks,
            fingerprint=fp,
            conversation_id=(conversation_id or "").strip(),
        )
        should_flush = False
        with self._buf_lock:
            seen = self._ensure_seen_loaded(pid)
            if fp in seen:
                buf = self._buffers.get(pid, [])
                return {
                    "buffered": False,
                    "duplicate": True,
                    "project_id": pid,
                    "buffered_turns": len(buf),
                    "buffered_tokens": sum(t.approx_tokens for t in buf),
                    "auto_flush_triggered": False,
                }
            seen.add(fp)
            self._seen_order[pid].append(fp)
            buf = self._buffers.setdefault(pid, [])
            buf.append(turn)
            buf_turns = len(buf)
            buf_tokens = sum(t.approx_tokens for t in buf)
            if buf_tokens >= self.flush_token_threshold or buf_turns >= self.flush_turn_threshold:
                should_flush = True

        if should_flush:
            self.flush(pid, sync=False)

        return {
            "buffered": True,
            "duplicate": False,
            "project_id": pid,
            "buffered_turns": buf_turns,
            "buffered_tokens": buf_tokens,
            "auto_flush_triggered": should_flush,
        }

    def backfill_history(
        self,
        project_id: str,
        messages: Sequence[Dict[str, Any]],
        conversation_id: str = "",
    ) -> Dict[str, Any]:
        """
        Absorbs all unseen prior completed turns from an already-started conversation
        (`messages` before the current user turn) into the buffer without duplicating
        previously recorded turns.
        """
        pid = project_id.strip().lower()
        if not self.enabled or pid not in self.hub.entries or self.hub.entries[pid].is_global:
            return {"backfilled_turns": 0, "auto_flush_triggered": False}

        prior_turns = extract_completed_turns_from_messages(messages, exclude_last_user_turn=True)
        if not prior_turns:
            return {"backfilled_turns": 0, "auto_flush_triggered": False}

        added_count = 0
        should_flush = False
        now = time.time()
        conv_tag = (conversation_id or "").strip()
        with self._buf_lock:
            seen = self._ensure_seen_loaded(pid)
            order = self._seen_order[pid]
            buf = self._buffers.setdefault(pid, [])
            for u_txt, a_txt in prior_turns:
                fp = turn_fingerprint(u_txt, a_txt)
                if fp in seen:
                    continue
                seen.add(fp)
                order.append(fp)
                buf.append(
                    BufferedTurn(
                        timestamp=now,
                        user_text=u_txt,
                        assistant_text=a_txt,
                        approx_tokens=estimate_tokens(u_txt) + estimate_tokens(a_txt),
                        fingerprint=fp,
                        conversation_id=conv_tag,
                    )
                )
                added_count += 1
            if added_count > 0:
                buf_tokens = sum(t.approx_tokens for t in buf)
                if buf_tokens >= self.flush_token_threshold or len(buf) >= self.flush_turn_threshold:
                    should_flush = True

        if should_flush:
            self.flush(pid, sync=False)

        return {
            "backfilled_turns": added_count,
            "auto_flush_triggered": should_flush,
        }

    def buffer_summary(self, project_id: Optional[str] = None) -> Dict[str, Any]:
        with self._buf_lock:
            pids = [project_id.lower()] if project_id else sorted(set(self._buffers) | set(self._last_status))
            out: Dict[str, Any] = {}
            for pid in pids:
                buf = self._buffers.get(pid, [])
                st = self._last_status.get(pid)
                out[pid] = {
                    "buffered_turns": len(buf),
                    "buffered_tokens": sum(t.approx_tokens for t in buf),
                    "flush_token_threshold": self.flush_token_threshold,
                    "flush_turn_threshold": self.flush_turn_threshold,
                    "last_flush": {
                        "status": st.status,
                        "turns_flushed": st.turns_flushed,
                        "tokens_flushed": st.tokens_flushed,
                        "added": st.added,
                        "superseded": st.superseded,
                        "appended": st.appended,
                        "elapsed_sec": st.elapsed_sec,
                        "error": st.error,
                    }
                    if st
                    else None,
                }
            return out

    def _wait_if_upstream_busy(self, max_wait_sec: float = 15.0) -> None:
        if self._has_dedicated_consolidator or self._is_upstream_busy is None:
            return
        deadline = time.time() + max_wait_sec
        while time.time() < deadline:
            try:
                if not self._is_upstream_busy():
                    return
            except Exception:
                return
            time.sleep(0.25)

    def _run_flush_batch(self, pid: str, turns: List[BufferedTurn], is_background: bool = False) -> FlushStatus:
        t0 = time.perf_counter()
        total_toks = sum(t.approx_tokens for t in turns)
        status = FlushStatus(
            project_id=pid,
            status="running",
            turns_flushed=len(turns),
            tokens_flushed=total_toks,
        )
        with self._buf_lock:
            self._last_status[pid] = status

        if is_background:
            self._wait_if_upstream_busy(max_wait_sec=15.0)

        flock = self._get_flush_lock(pid)
        with flock:
            try:
                entry = self.hub.entries[pid]
                editor = CartridgeEditor(entry.cartridge_dir, encoder=self.hub.encoder)

                # Build verbatim turn blocks for Tier-3 Raw Vault + Step B consolidator
                turn_blocks: List[str] = []
                for idx, tr in enumerate(turns, 1):
                    dt = datetime.datetime.fromtimestamp(tr.timestamp).strftime("%Y-%m-%d %H:%M")
                    turn_blocks.append(
                        f"### User ({dt}, turn {idx})\n{tr.user_text}\n\n"
                        f"### Assistant ({dt}, turn {idx})\n{tr.assistant_text}"
                    )

                conv_tags = [t.conversation_id for t in turns if t.conversation_id]
                batch_conv_id = conv_tags[-1] if conv_tags else ""
                raw_added = editor.append_raw_vault(
                    turn_blocks,
                    header="live_session_autosave",
                    conversation_id=batch_conv_id,
                )
                living_index = editor.render_compact_index(max_tokens=2200)
                window_text = "\n\n---\n\n".join(turn_blocks)

                result = self.consolidator(0, 1, living_index, window_text)
                updates = result.get("updates", [])
                if not isinstance(updates, list):
                    updates = []
                applied = editor.apply_incremental_updates(
                    updates,
                    source_label="live_autosave",
                    conversation_id=batch_conv_id,
                )

                # Persist deduplication hashes & refresh unified manifest.json
                self._persist_seen_hashes(pid, [tr.fingerprint for tr in turns])
                build_or_refresh_manifest(
                    cartridge_dir=entry.cartridge_dir,
                    project_id=pid,
                    description=entry.description,
                )

                # Hot-reload the retriever so the very next query sees the new memories immediately!
                self.hub.invalidate_project(pid)

                status.status = "ok"
                status.raw_chunks_added = raw_added
                status.added = applied["added"]
                status.superseded = applied["superseded"]
                status.appended = applied["appended"]
                status.elapsed_sec = round(time.perf_counter() - t0, 2)
                status.finished_at = time.time()
            except Exception as exc:
                status.status = "error"
                status.error = str(exc)
                status.elapsed_sec = round(time.perf_counter() - t0, 2)
                status.finished_at = time.time()

        with self._buf_lock:
            self._last_status[pid] = status
        return status

    def flush(self, project_id: str, sync: bool = False) -> Dict[str, Any]:
        """
        Flushes buffered turns for `project_id` into the cartridge (pre-compaction or auto-save).
        When `sync=False` (default for auto-save), executes in a background daemon thread.
        """
        pid = project_id.strip().lower()
        if pid not in self.hub.entries:
            raise KeyError(f"Unknown project: {project_id}")
        with self._buf_lock:
            turns = self._buffers.pop(pid, [])
        if not turns:
            return {"project_id": pid, "status": "empty", "turns_flushed": 0}

        if sync:
            st = self._run_flush_batch(pid, turns, is_background=False)
            return {
                "project_id": pid,
                "status": st.status,
                "turns_flushed": st.turns_flushed,
                "tokens_flushed": st.tokens_flushed,
                "raw_chunks_added": st.raw_chunks_added,
                "added": st.added,
                "superseded": st.superseded,
                "appended": st.appended,
                "elapsed_sec": st.elapsed_sec,
                "error": st.error,
            }

        th = threading.Thread(
            target=self._run_flush_batch,
            args=(pid, turns, True),
            daemon=True,
        )
        th.start()
        return {
            "project_id": pid,
            "status": "scheduled_background",
            "turns_flushed": len(turns),
            "tokens_flushed": sum(t.approx_tokens for t in turns),
        }

    def flush_all(self, sync: bool = True) -> Dict[str, Any]:
        """Flushes all projects that currently have buffered turns (used on graceful shutdown)."""
        with self._buf_lock:
            pending_pids = [pid for pid, buf in self._buffers.items() if buf]
        results: Dict[str, Any] = {}
        for pid in pending_pids:
            try:
                results[pid] = self.flush(pid, sync=sync)
            except Exception as exc:
                results[pid] = {"project_id": pid, "status": "error", "error": str(exc)}
        return results
