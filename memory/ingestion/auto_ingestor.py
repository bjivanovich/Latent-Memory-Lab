"""
Autonomous Two-Stage Memory Ingestion Engine (Step A Raw Vault + Step B Local-LLM Consolidation).

Designed to sit inside the harness/engine layer (e.g. UNME or a llama-server middleware proxy):
- Step A (Instant Raw Vault): Splits any large document or conversation transcript into
  verbatim chunks respecting turn/section boundaries, encodes all chunks into the 768-dim
  canonical E5 space, and persists them immediately with zero LLM tokens consumed.
- Step B (Autonomous Windowed Consolidation): Feeds raw text windows sized to the active
  local model's safe VRAM budget (e.g. 8k-12k tokens) to a local OpenAI-compatible
  llama-server endpoint. The local model itself extracts active decisions, groups them into
  coherent topic packages, and marks superseded decisions so contradictions are resolved
  chronologically across windows. Between windows the model KV cache is completely cleared.
- Packaging: Emits Tier-1 Living State, Tier-2 Topic Memory Packages, and Tier-3 Raw Vault
  into a model-agnostic ProjectMemoryCartridge (.qmem) + canonical vector bank (.npz/.qmlm)
  usable across Inkling, Qwen3.8-27B, and Gyro-Coder via their respective W_q adapters.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from memory.core.project_state import MemoryCategory, MemoryProvenance
from memory.store.project_memory import ProjectMemoryCartridge
from training.datasets.builder import CanonicalTextEncoder


# Heuristic regex for natural turn/section boundaries in markdown chats or technical docs.
_BOUNDARY_RE = re.compile(
    r"(?m)^(?:#{1,4}\s+(?:User Input|User|Planner Response|Assistant|Tool|System)\b|#{1,3}\s+\S|---\s*$)"
)


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimate (~3.5 chars/token for mixed EN/ES/code)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 3.5)))


@dataclass
class RawChunk:
    chunk_id: int
    start_line: int
    end_line: int
    header: str
    text: str
    approx_tokens: int


@dataclass
class DecisionRecord:
    decision_id: str
    topic: str
    summary: str
    rationale: str = ""
    status: str = "ACTIVE"  # ACTIVE | SUPERSEDED
    supersedes_id: Optional[str] = None
    superseded_by: Optional[str] = None
    window_index: int = 0
    line_range: Tuple[int, int] = (0, 0)
    tags: List[str] = field(default_factory=list)
    files: List[str] = field(default_factory=list)
    milestone_state: str = "ACTIVE"  # IMPLEMENTED | IN_PROGRESS | PENDING | FIXED | ACTIVE


@dataclass
class TopicMemoryPackage:
    topic: str
    title: str
    active_decisions: List[DecisionRecord]
    superseded_notes: List[str]
    rendered_text: str
    approx_tokens: int


@dataclass
class IngestionReport:
    source_path: str
    project_id: str
    raw_chars: int
    raw_lines: int
    raw_approx_tokens: int
    raw_chunk_count: int
    step_a_seconds: float
    window_count: int
    window_token_budget: int
    step_b_seconds: float
    total_llm_prompt_tokens: int
    total_llm_completion_tokens: int
    active_decision_count: int
    superseded_decision_count: int
    topic_package_count: int
    tier1_living_state_tokens: int
    tier2_total_package_tokens: int
    tier2_mean_package_tokens: float
    compression_ratio_tier1: float
    compression_ratio_tier2_total: float
    windows_failed: int = 0
    model_name: str = ""


def _slugify(value: str, fallback: str = "general") -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned[:48] if cleaned else fallback


def split_document_into_chunks(
    text: str,
    max_chunk_tokens: int = 450,
    min_chunk_tokens: int = 80,
) -> List[RawChunk]:
    """
    Splits any markdown transcript or plain document into verbatim RawChunks,
    preferring natural turn/heading boundaries and preserving exact line numbers.
    """
    lines = text.splitlines(keepends=True)
    if not lines:
        return []

    # Locate section/turn start line indices (0-based).
    split_indices: List[int] = [0]
    for idx, line in enumerate(lines):
        if idx > 0 and _BOUNDARY_RE.match(line):
            split_indices.append(idx)
    split_indices.append(len(lines))

    # Build atomic sections first.
    sections: List[Tuple[int, int, str, str]] = []
    for i in range(len(split_indices) - 1):
        s_idx = split_indices[i]
        e_idx = split_indices[i + 1]
        sec_text = "".join(lines[s_idx:e_idx])
        if not sec_text.strip():
            continue
        first_line = lines[s_idx].strip()[:80]
        sections.append((s_idx + 1, e_idx, first_line, sec_text))

    # Subdivide oversized sections and merge tiny adjacent ones up to max_chunk_tokens.
    chunks: List[RawChunk] = []
    cur_start = 0
    cur_end = 0
    cur_header = ""
    cur_parts: List[str] = []
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur_start, cur_end, cur_header, cur_parts, cur_tokens
        if not cur_parts:
            return
        body = "".join(cur_parts).strip()
        if body:
            chunks.append(
                RawChunk(
                    chunk_id=len(chunks),
                    start_line=cur_start,
                    end_line=cur_end,
                    header=cur_header,
                    text=body,
                    approx_tokens=estimate_tokens(body),
                )
            )
        cur_start = 0
        cur_end = 0
        cur_header = ""
        cur_parts = []
        cur_tokens = 0

    for s_line, e_line, header, sec_text in sections:
        sec_toks = estimate_tokens(sec_text)
        if sec_toks > max_chunk_tokens:
            flush()
            # Split oversized section by line slices respecting max_chunk_tokens.
            sec_lines = sec_text.splitlines(keepends=True)
            sub_start = s_line
            sub_parts: List[str] = []
            sub_toks = 0
            for offset, ln in enumerate(sec_lines):
                ln_toks = estimate_tokens(ln)
                if sub_parts and sub_toks + ln_toks > max_chunk_tokens:
                    body = "".join(sub_parts).strip()
                    if body:
                        chunks.append(
                            RawChunk(
                                chunk_id=len(chunks),
                                start_line=sub_start,
                                end_line=s_line + offset - 1,
                                header=header,
                                text=body,
                                approx_tokens=estimate_tokens(body),
                            )
                        )
                    sub_start = s_line + offset
                    sub_parts = []
                    sub_toks = 0
                sub_parts.append(ln)
                sub_toks += ln_toks
            if sub_parts:
                body = "".join(sub_parts).strip()
                if body:
                    chunks.append(
                        RawChunk(
                            chunk_id=len(chunks),
                            start_line=sub_start,
                            end_line=e_line,
                            header=header,
                            text=body,
                            approx_tokens=estimate_tokens(body),
                        )
                    )
            continue

        if cur_parts and cur_tokens + sec_toks > max_chunk_tokens and cur_tokens >= min_chunk_tokens:
            flush()

        if not cur_parts:
            cur_start = s_line
            cur_header = header
        cur_end = e_line
        cur_parts.append(sec_text)
        cur_tokens += sec_toks

    flush()
    return chunks


def pack_chunks_into_windows(
    chunks: Sequence[RawChunk],
    window_token_budget: int = 9000,
    overlap_chunks: int = 1,
) -> List[List[RawChunk]]:
    """
    Groups verbatim RawChunks into sequential reading windows that fit safely within
    the local model's VRAM token budget, with optional small chunk overlap so decisions
    spanning a window boundary are never lost.
    """
    if not chunks:
        return []
    windows: List[List[RawChunk]] = []
    i = 0
    n = len(chunks)
    while i < n:
        win: List[RawChunk] = []
        toks = 0
        j = i
        while j < n:
            c_toks = chunks[j].approx_tokens
            if win and toks + c_toks > window_token_budget:
                break
            win.append(chunks[j])
            toks += c_toks
            j += 1
        windows.append(win)
        if j >= n:
            break
        step = max(1, len(win) - max(0, overlap_chunks))
        i += step
    return windows


class LivingDecisionLedger:
    """
    Tracks active and superseded engineering decisions across sequential compaction windows.
    """

    def __init__(self) -> None:
        self.decisions: Dict[str, DecisionRecord] = {}
        self.order: List[str] = []

    def active_decisions(self) -> List[DecisionRecord]:
        return [self.decisions[did] for did in self.order if self.decisions[did].status == "ACTIVE"]

    def superseded_decisions(self) -> List[DecisionRecord]:
        return [self.decisions[did] for did in self.order if self.decisions[did].status == "SUPERSEDED"]

    def _find_matching_active_id(self, candidate_id: Optional[str], topic: str) -> Optional[str]:
        if not candidate_id:
            return None
        norm = _slugify(candidate_id, fallback="")
        if norm in self.decisions and self.decisions[norm].status == "ACTIVE":
            return norm
        # Fuzzy fallback on exact suffix or normalized key within same topic.
        for did in reversed(self.order):
            rec = self.decisions[did]
            if rec.status != "ACTIVE":
                continue
            if norm and (norm == did or norm in did or did in norm):
                return did
        return None

    def apply_updates(
        self,
        updates: Sequence[Dict[str, Any]],
        window_index: int,
        line_range: Tuple[int, int],
    ) -> int:
        applied = 0
        for item in updates:
            if not isinstance(item, dict):
                continue
            action = str(item.get("action", "ADD")).strip().upper()
            topic = _slugify(str(item.get("topic", "general")), fallback="general")
            raw_id = str(item.get("decision_id", "")).strip()
            summary = str(item.get("summary", "")).strip()
            rationale = str(item.get("rationale", "")).strip()
            supersedes_raw = item.get("supersedes_id")
            tags_raw = item.get("tags", [])
            tags = [str(t).strip() for t in tags_raw if str(t).strip()] if isinstance(tags_raw, list) else []
            files_raw = item.get("files", [])
            files = [str(f).strip() for f in files_raw if str(f).strip()] if isinstance(files_raw, list) else []
            milestone_state = str(item.get("milestone_state", "ACTIVE")).strip().upper() or "ACTIVE"

            if not summary:
                continue

            dec_id = _slugify(raw_id, fallback=f"{topic}_w{window_index}_{len(self.order) + 1}")

            if action == "APPEND_DETAIL":
                target_id = self._find_matching_active_id(raw_id, topic)
                if target_id is not None:
                    existing = self.decisions[target_id]
                    if summary.lower() not in existing.summary.lower():
                        existing.summary = f"{existing.summary} | {summary}"
                    if rationale and rationale.lower() not in existing.rationale.lower():
                        existing.rationale = (
                            f"{existing.rationale}; {rationale}" if existing.rationale else rationale
                        )
                    for tg in tags:
                        if tg not in existing.tags:
                            existing.tags.append(tg)
                    for fl in files:
                        if fl not in existing.files:
                            existing.files.append(fl)
                    if milestone_state != "ACTIVE":
                        existing.milestone_state = milestone_state
                    applied += 1
                    continue

            if action == "SUPERSEDE":
                old_id = self._find_matching_active_id(
                    str(supersedes_raw) if supersedes_raw else raw_id, topic
                )
                if old_id is not None:
                    # Ensure new record gets a distinct ID if the model reused the same decision_id.
                    new_id = dec_id
                    if new_id in self.decisions:
                        new_id = f"{dec_id}_v{window_index + 1}"
                    while new_id in self.decisions:
                        new_id = f"{new_id}_x"
                    self.decisions[old_id].status = "SUPERSEDED"
                    self.decisions[old_id].superseded_by = new_id
                    rec = DecisionRecord(
                        decision_id=new_id,
                        topic=topic,
                        summary=summary,
                        rationale=rationale,
                        status="ACTIVE",
                        supersedes_id=old_id,
                        window_index=window_index,
                        line_range=line_range,
                        tags=tags,
                        files=files,
                        milestone_state=milestone_state,
                    )
                    self.decisions[new_id] = rec
                    self.order.append(new_id)
                    applied += 1
                    continue

            # Default ADD (or update if exact same decision_id already exists and is active).
            if dec_id in self.decisions and self.decisions[dec_id].status == "ACTIVE":
                existing = self.decisions[dec_id]
                if summary.lower() != existing.summary.lower():
                    # Treat silent overwrite on same ID as a chronological supersede to preserve history.
                    new_id = f"{dec_id}_v{window_index + 1}"
                    while new_id in self.decisions:
                        new_id = f"{new_id}_x"
                    existing.status = "SUPERSEDED"
                    existing.superseded_by = new_id
                    rec = DecisionRecord(
                        decision_id=new_id,
                        topic=topic,
                        summary=summary,
                        rationale=rationale,
                        status="ACTIVE",
                        supersedes_id=dec_id,
                        window_index=window_index,
                        line_range=line_range,
                        tags=tags,
                        files=files,
                        milestone_state=milestone_state,
                    )
                    self.decisions[new_id] = rec
                    self.order.append(new_id)
                    applied += 1
            else:
                while dec_id in self.decisions:
                    dec_id = f"{dec_id}_w{window_index + 1}"
                rec = DecisionRecord(
                    decision_id=dec_id,
                    topic=topic,
                    summary=summary,
                    rationale=rationale,
                    status="ACTIVE",
                    supersedes_id=None,
                    window_index=window_index,
                    line_range=line_range,
                    tags=tags,
                    files=files,
                    milestone_state=milestone_state,
                )
                self.decisions[dec_id] = rec
                self.order.append(dec_id)
                applied += 1
        return applied

    def render_living_state(self, max_items: int = 80) -> str:
        active = self.active_decisions()[-max_items:]
        if not active:
            return "(empty - no decisions recorded yet)"
        lines = []
        for rec in active:
            files_tag = f" [files: {', '.join(rec.files[:4])}]" if rec.files else ""
            state_tag = f" [{rec.milestone_state}]" if rec.milestone_state and rec.milestone_state != "ACTIVE" else ""
            lines.append(f"- [{rec.decision_id}] ({rec.topic}){state_tag}{files_tag} {rec.summary}")
        return "\n".join(lines)

    def render_compact_index(self, max_tokens: int = 2200) -> str:
        """
        Renders a bounded-size 1-line-per-decision index for feeding into subsequent
        consolidation windows without ever overflowing the local model's context budget.
        """
        active = self.active_decisions()
        if not active:
            return "(empty - no decisions recorded yet)"
        lines: List[str] = []
        used_tokens = 0
        # Keep most recent active decisions first if the ledger grows very large.
        for rec in reversed(active):
            brief = rec.summary.replace("\n", " ").strip()
            if len(brief) > 160:
                brief = brief[:157] + "..."
            state_tag = f"[{rec.milestone_state}] " if rec.milestone_state and rec.milestone_state != "ACTIVE" else ""
            line = f"- [{rec.decision_id}] ({rec.topic}) {state_tag}{brief}"
            toks = estimate_tokens(line)
            if lines and used_tokens + toks > max_tokens:
                break
            lines.append(line)
            used_tokens += toks
        lines.reverse()
        return "\n".join(lines)

    def build_topic_packages(self, max_topics: int = 16) -> List[TopicMemoryPackage]:
        grouped: Dict[str, List[DecisionRecord]] = {}
        for rec in self.active_decisions():
            grouped.setdefault(rec.topic, []).append(rec)

        # Merge tiny singleton topics into a consolidated 'misc_decisions' only if > max_topics.
        if len(grouped) > max_topics:
            sorted_topics = sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True)
            kept = dict(sorted_topics[: max_topics - 1])
            overflow: List[DecisionRecord] = []
            for _, recs in sorted_topics[max_topics - 1 :]:
                overflow.extend(recs)
            if overflow:
                kept.setdefault("general_decisions", []).extend(overflow)
            grouped = kept

        packages: List[TopicMemoryPackage] = []
        for topic, recs in grouped.items():
            sup_notes: List[str] = []
            body_lines = [f"[Topic: {topic}]"]
            for rec in recs:
                prefix = f"[{rec.milestone_state}] " if rec.milestone_state and rec.milestone_state != "ACTIVE" else ""
                files_note = f" [Files: {', '.join(rec.files)}]" if rec.files else ""
                line = f"- {prefix}{rec.summary}{files_note}"
                if rec.rationale:
                    line += f" (Reason: {rec.rationale})"
                body_lines.append(line)
                if rec.supersedes_id and rec.supersedes_id in self.decisions:
                    old = self.decisions[rec.supersedes_id]
                    note = f"OBSOLETE/REPLACED: {old.summary} -> NOW: {rec.summary}"
                    sup_notes.append(note)
                    body_lines.append(f"  [Superseded previous choice: {old.summary}]")
            rendered = "\n".join(body_lines)
            packages.append(
                TopicMemoryPackage(
                    topic=topic,
                    title=topic.replace("_", " ").title(),
                    active_decisions=recs,
                    superseded_notes=sup_notes,
                    rendered_text=rendered,
                    approx_tokens=estimate_tokens(rendered),
                )
            )
        return packages


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """
    Robustly parses a JSON object from local LLM output, stripping thinking blocks,
    markdown fences, or leading/trailing prose.
    """
    if not raw_text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # Repair trailing commas before closing brackets/braces.
            repaired = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


CONSOLIDATION_SYSTEM_PROMPT = """You are an autonomous technical memory consolidator inside a local LLM engine.
Your job is to read ONE chronological window of a long engineering document or chat transcript and preserve ALL high-value project knowledge so the assistant NEVER forgets implemented modules, root-cause findings, or phase milestones.

Rules:
1. Extract concrete, deep engineering knowledge -- NOT vague generalities. Preserve:
   - Exact module/file names, classes, functions, and line ranges (e.g. `aiscripting_integration.py` L3962-4026, `handle_scroll.py`, `MockMainApp`, `capture_state`).
   - Root-cause audits, failure patterns with frequencies, dataset defects, and which bugs are FIXED vs OPEN.
   - Project phases / milestones and whether each phase or feature is IMPLEMENTED, IN_PROGRESS, PENDING, or SUPERSEDED.
   - Exact numbers, model/dataset names, resolutions, tool catalogs, database table schemas, and configuration flags.
2. Ignore filler, greetings, and repetitive raw logs unless they establish a durable fix, constraint, or metric.
3. CRITICAL - Contradictions & User Corrections: Compare the new window against CURRENT ACTIVE DECISIONS. If the user corrects an incorrect diagnosis, overrides a design, changes a format/dataset, or confirms a bug is already fixed, emit action "SUPERSEDE" with "supersedes_id" pointing to the exact old decision_id.
4. Keep topics cohesive and reuse existing topic slugs (aim for 5 to 10 broad slugs, e.g. agentic_pipeline_modules, session_audit_bugs, dataset_mind2web_selfplay, training_colab, mcp_tools_mobile, ui_widgets, database_schema, project_phases).
5. Keep each JSON item concise (2-4 crisp sentences in "summary") so the entire JSON object fits comfortably without truncation.
6. Output ONLY a single valid JSON object matching this exact schema (no commentary outside JSON):
{
  "updates": [
    {
      "action": "ADD" | "SUPERSEDE" | "APPEND_DETAIL",
      "topic": "short_snake_case_topic",
      "decision_id": "short_snake_case_id",
      "supersedes_id": "old_decision_id_or_null",
      "milestone_state": "IMPLEMENTED" | "IN_PROGRESS" | "PENDING" | "FIXED" | "ACTIVE",
      "files": ["relative/file.py"],
      "summary": "concrete technical fact/module/implementation detail preserving exact names, functions, numbers, and line ranges",
      "rationale": "why decided, corrected, or how it works",
      "tags": ["tag1", "tag2"]
    }
  ]
}
If the window contains no new durable engineering decisions or updates, return {"updates": []}."""


class LocalOpenAIConsolidator:
    """
    Calls a local llama-server OpenAI-compatible /v1/chat/completions endpoint with
    automatic retry on malformed/truncated JSON so no window is silently dropped.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8089",
        model: str = "local-model",
        temperature: float = 0.0,
        max_tokens: int = 3000,
        timeout_seconds: float = 300.0,
        disable_thinking: bool = True,
        max_retries: int = 1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.disable_thinking = disable_thinking
        self.max_retries = max_retries
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def _call_once(self, user_msg: str, temperature: float) -> Tuple[str, Optional[Dict[str, Any]]]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": CONSOLIDATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "chat_template_kwargs": {"enable_thinking": not self.disable_thinking},
            "cache_prompt": False,
        }
        url = f"{self.base_url}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        usage = body.get("usage", {})
        self.total_prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.total_completion_tokens += int(usage.get("completion_tokens", 0))

        choices = body.get("choices", [])
        content = ""
        if choices:
            msg = choices[0].get("message", {})
            content = msg.get("content") or ""
        return content, extract_json_object(content)

    def __call__(
        self,
        window_index: int,
        total_windows: int,
        living_state: str,
        window_text: str,
    ) -> Dict[str, Any]:
        user_msg = (
            f"WINDOW {window_index + 1} OF {total_windows}\n\n"
            f"=== CURRENT ACTIVE DECISIONS ===\n{living_state}\n\n"
            f"=== NEW RAW TRANSCRIPT WINDOW ===\n{window_text}\n\n"
            "Return ONLY a single valid JSON object with key \"updates\" (max 8 concise high-value items)."
        )
        if self.disable_thinking:
            user_msg = "/no_think\n" + user_msg

        content, parsed = self._call_once(user_msg, self.temperature)
        if parsed is not None:
            return parsed

        for attempt in range(self.max_retries):
            retry_msg = (
                user_msg
                + "\n\nIMPORTANT: Your previous output was not valid JSON. "
                "Emit ONLY a compact, strictly valid JSON object starting with { and ending with } "
                "with at most 6 items in \"updates\"."
            )
            content, parsed = self._call_once(retry_msg, temperature=0.1 * (attempt + 1))
            if parsed is not None:
                return parsed

        return {"updates": [], "_parse_error": True, "_raw": content[:400]}


class AutoMemoryIngestor:
    """
    End-to-end autonomous document/transcript memory ingestor (Step A + Step B + Packaging).
    """

    def __init__(
        self,
        encoder: Optional[CanonicalTextEncoder] = None,
        consolidator: Optional[Callable[[int, int, str, str], Dict[str, Any]]] = None,
        window_token_budget: int = 9000,
        overlap_chunks: int = 1,
        raw_chunk_tokens: int = 450,
    ) -> None:
        self.encoder = encoder or CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512)
        self.consolidator = consolidator
        self.window_token_budget = window_token_budget
        self.overlap_chunks = overlap_chunks
        self.raw_chunk_tokens = raw_chunk_tokens

    def ingest_file(
        self,
        file_path: str | pathlib.Path,
        project_id: str,
        output_dir: str | pathlib.Path,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[IngestionReport, LivingDecisionLedger, List[TopicMemoryPackage], List[RawChunk]]:
        src = pathlib.Path(file_path)
        text = src.read_text(encoding="utf-8", errors="replace")
        return self.ingest_text(
            text=text,
            source_path=str(src),
            project_id=project_id,
            output_dir=output_dir,
            progress_cb=progress_cb,
        )

    def ingest_text(
        self,
        text: str,
        source_path: str,
        project_id: str,
        output_dir: str | pathlib.Path,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[IngestionReport, LivingDecisionLedger, List[TopicMemoryPackage], List[RawChunk]]:
        out = pathlib.Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # ---- Step A: Instant Raw Vault (verbatim chunks + 768-dim canonical embeddings) ----
        t_a0 = time.perf_counter()
        raw_chunks = split_document_into_chunks(
            text, max_chunk_tokens=self.raw_chunk_tokens
        )
        raw_texts = [c.text for c in raw_chunks]
        raw_vecs = self.encoder.encode_passages(raw_texts) if raw_texts else np.zeros((0, 768), dtype=np.float16)
        t_a1 = time.perf_counter()
        step_a_sec = t_a1 - t_a0

        # Persist Step A Raw Vault immediately.
        raw_vault_jsonl = out / "raw_vault_chunks.jsonl"
        with raw_vault_jsonl.open("w", encoding="utf-8") as fh:
            for c in raw_chunks:
                fh.write(json.dumps(asdict(c), ensure_ascii=True) + "\n")
        np.savez_compressed(out / "raw_vault_vectors.npz", vectors=raw_vecs.astype(np.float16))

        if progress_cb:
            progress_cb(
                f"[Step A] Indexed {len(raw_chunks)} verbatim chunks ({estimate_tokens(text)} approx tokens) in {step_a_sec:.2f}s"
            )

        # ---- Step B: Autonomous Windowed Consolidation via Local LLM ----
        windows = pack_chunks_into_windows(
            raw_chunks,
            window_token_budget=self.window_token_budget,
            overlap_chunks=self.overlap_chunks,
        )
        ledger = LivingDecisionLedger()
        window_logs: List[Dict[str, Any]] = []
        windows_failed = 0

        t_b0 = time.perf_counter()
        if self.consolidator is not None:
            def _process_chunk_group(
                w_idx: int,
                total_w: int,
                chunk_group: Sequence[RawChunk],
                depth: int = 0,
            ) -> Tuple[int, bool, float]:
                g_start = chunk_group[0].start_line
                g_end = chunk_group[-1].end_line
                g_text = "\n\n".join(
                    f"[Lines {c.start_line}-{c.end_line}]\n{c.text}" for c in chunk_group
                )
                living_state = ledger.render_compact_index(max_tokens=2200)
                wt0 = time.perf_counter()
                try:
                    result = self.consolidator(w_idx, total_w, living_state, g_text)
                except urllib.error.HTTPError as http_err:
                    wt1 = time.perf_counter()
                    if http_err.code == 400 and len(chunk_group) >= 2 and depth < 2:
                        mid = len(chunk_group) // 2
                        if progress_cb:
                            progress_cb(
                                f"[Step B] Window {w_idx + 1}/{total_w} (L{g_start}-L{g_end}) "
                                f"HTTP 400 -> auto-bisecting into 2 halves (depth={depth + 1})"
                            )
                        a1, err1, t1 = _process_chunk_group(w_idx, total_w, chunk_group[:mid], depth + 1)
                        a2, err2, t2 = _process_chunk_group(w_idx, total_w, chunk_group[mid:], depth + 1)
                        return a1 + a2, (err1 or err2), (wt1 - wt0) + t1 + t2
                    raise
                wt1 = time.perf_counter()
                if result.get("_parse_error") and len(chunk_group) >= 2 and depth < 2:
                    # Automatic bisection: dense windows that overflow JSON are split cleanly in half.
                    mid = len(chunk_group) // 2
                    if progress_cb:
                        progress_cb(
                            f"[Step B] Window {w_idx + 1}/{total_w} (L{g_start}-L{g_end}) "
                            f"parse_error -> auto-bisecting into 2 halves (depth={depth + 1})"
                        )
                    a1, err1, t1 = _process_chunk_group(w_idx, total_w, chunk_group[:mid], depth + 1)
                    a2, err2, t2 = _process_chunk_group(w_idx, total_w, chunk_group[mid:], depth + 1)
                    return a1 + a2, (err1 or err2), (wt1 - wt0) + t1 + t2

                updates = result.get("updates", [])
                applied = ledger.apply_updates(
                    updates if isinstance(updates, list) else [],
                    window_index=w_idx,
                    line_range=(g_start, g_end),
                )
                return applied, bool(result.get("_parse_error", False)), (wt1 - wt0)

            for w_idx, win_chunks in enumerate(windows):
                w_start = win_chunks[0].start_line
                w_end = win_chunks[-1].end_line
                try:
                    applied, had_parse_err, elapsed_s = _process_chunk_group(
                        w_idx, len(windows), win_chunks, depth=0
                    )
                except Exception as exc:
                    windows_failed += 1
                    window_logs.append(
                        {
                            "window_index": w_idx,
                            "line_range": [w_start, w_end],
                            "error": str(exc),
                            "applied": 0,
                        }
                    )
                    if progress_cb:
                        progress_cb(f"[Step B] Window {w_idx + 1}/{len(windows)} ERROR: {exc}")
                    continue

                if had_parse_err:
                    windows_failed += 1
                window_logs.append(
                    {
                        "window_index": w_idx,
                        "line_range": [w_start, w_end],
                        "approx_window_tokens": sum(c.approx_tokens for c in win_chunks),
                        "elapsed_sec": round(elapsed_s, 2),
                        "applied_updates": applied,
                        "active_total": len(ledger.active_decisions()),
                        "superseded_total": len(ledger.superseded_decisions()),
                        "parse_error": had_parse_err,
                    }
                )
                if progress_cb:
                    progress_cb(
                        f"[Step B] Window {w_idx + 1}/{len(windows)} (L{w_start}-L{w_end}) "
                        f"done in {elapsed_s:.1f}s | +{applied} updates | "
                        f"active={len(ledger.active_decisions())} superseded={len(ledger.superseded_decisions())}"
                    )
        t_b1 = time.perf_counter()
        step_b_sec = t_b1 - t_b0

        # ---- Packaging: Tier-1 Living State + Tier-2 Topic Packages + ProjectMemoryCartridge ----
        tier1_text = ledger.render_living_state(max_items=200)
        packages = ledger.build_topic_packages(max_topics=16)

        pkg_texts = [p.rendered_text for p in packages]
        pkg_vecs = (
            self.encoder.encode_passages(pkg_texts)
            if pkg_texts
            else np.zeros((0, 768), dtype=np.float16)
        )

        cartridge = ProjectMemoryCartridge(
            project_id=project_id,
            canonical_dim=768,
            min_importance_threshold=0.2,
        )
        for pkg, vec in zip(packages, pkg_vecs):
            cartridge.add_record(
                content=pkg.rendered_text,
                embedding=vec.astype(np.float32).tolist(),
                tags=[pkg.topic, "tier2_topic_package"],
                category=MemoryCategory.PROJECT_IDENTITY,
                importance=0.95,
                is_critical_protected=True,
                provenance=MemoryProvenance(
                    source_session_id=project_id,
                    derived_from=["autonomous_windowed_consolidation"],
                ),
                metadata={
                    "topic": pkg.topic,
                    "title": pkg.title,
                    "active_count": len(pkg.active_decisions),
                    "superseded_count": len(pkg.superseded_notes),
                    "approx_tokens": pkg.approx_tokens,
                },
            )
        cartridge.save_cartridge(directory=str(out))

        # Save Tier-2 canonical bank (.npz + index) for direct qml-eval export.
        text_to_idx = {txt: i for i, txt in enumerate(pkg_texts)}
        np.savez_compressed(out / "tier2_memory_bank.npz", vectors=pkg_vecs.astype(np.float16))
        (out / "tier2_memory_index.json").write_text(
            json.dumps(text_to_idx, indent=2, ensure_ascii=True), encoding="utf-8"
        )

        # Save Atomic Decision Index (one crisp 768-dim vector per active decision, <512 tokens,
        # preventing E5 truncation and centroid blur on large multi-decision topic packages).
        atomic_texts: List[str] = []
        atomic_meta: List[Dict[str, Any]] = []
        for rec in ledger.active_decisions():
            state_tag = f" [{rec.milestone_state}]" if rec.milestone_state and rec.milestone_state != "ACTIVE" else ""
            files_tag = f" [Files: {', '.join(rec.files)}]" if rec.files else ""
            txt = f"[{rec.topic} / {rec.decision_id}]{state_tag}{files_tag} {rec.summary}"
            if rec.rationale:
                txt += f" (Reason: {rec.rationale})"
            if rec.supersedes_id and rec.supersedes_id in ledger.decisions:
                old = ledger.decisions[rec.supersedes_id]
                txt += f" [Replaces obsolete: {old.summary}]"
            atomic_texts.append(txt)
            atomic_meta.append(
                {
                    "decision_id": rec.decision_id,
                    "parent_topic": rec.topic,
                    "milestone_state": rec.milestone_state,
                    "files": rec.files,
                    "approx_tokens": estimate_tokens(txt),
                    "text": txt,
                }
            )
        atomic_vecs = (
            self.encoder.encode_passages(atomic_texts)
            if atomic_texts
            else np.zeros((0, 768), dtype=np.float16)
        )
        atomic_index = {txt: i for i, txt in enumerate(atomic_texts)}
        np.savez_compressed(out / "atomic_memory_bank.npz", vectors=atomic_vecs.astype(np.float16))
        (out / "atomic_memory_index.json").write_text(
            json.dumps(atomic_index, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        (out / "atomic_decisions_meta.json").write_text(
            json.dumps(atomic_meta, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        (out / "tier1_living_state.txt").write_text(tier1_text + "\n", encoding="utf-8")
        (out / "ledger_full.json").write_text(
            json.dumps(
                {
                    "active": [asdict(d) for d in ledger.active_decisions()],
                    "superseded": [asdict(d) for d in ledger.superseded_decisions()],
                    "packages": [
                        {
                            "topic": p.topic,
                            "title": p.title,
                            "approx_tokens": p.approx_tokens,
                            "active_count": len(p.active_decisions),
                            "superseded_notes": p.superseded_notes,
                            "rendered_text": p.rendered_text,
                        }
                        for p in packages
                    ],
                    "window_logs": window_logs,
                },
                indent=2,
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )

        raw_approx_toks = estimate_tokens(text)
        tier1_toks = estimate_tokens(tier1_text)
        tier2_total_toks = sum(p.approx_tokens for p in packages)
        tier2_mean_toks = (tier2_total_toks / len(packages)) if packages else 0.0

        prompt_toks = getattr(self.consolidator, "total_prompt_tokens", 0)
        comp_toks = getattr(self.consolidator, "total_completion_tokens", 0)
        model_name = getattr(self.consolidator, "model", "")

        report = IngestionReport(
            source_path=source_path,
            project_id=project_id,
            raw_chars=len(text),
            raw_lines=text.count("\n") + 1,
            raw_approx_tokens=raw_approx_toks,
            raw_chunk_count=len(raw_chunks),
            step_a_seconds=round(step_a_sec, 3),
            window_count=len(windows),
            window_token_budget=self.window_token_budget,
            step_b_seconds=round(step_b_sec, 3),
            total_llm_prompt_tokens=prompt_toks,
            total_llm_completion_tokens=comp_toks,
            active_decision_count=len(ledger.active_decisions()),
            superseded_decision_count=len(ledger.superseded_decisions()),
            topic_package_count=len(packages),
            tier1_living_state_tokens=tier1_toks,
            tier2_total_package_tokens=tier2_total_toks,
            tier2_mean_package_tokens=round(tier2_mean_toks, 1),
            compression_ratio_tier1=round(raw_approx_toks / max(1, tier1_toks), 2),
            compression_ratio_tier2_total=round(raw_approx_toks / max(1, tier2_total_toks), 2),
            windows_failed=windows_failed,
            model_name=model_name,
        )
        (out / "ingestion_report.json").write_text(
            json.dumps(asdict(report), indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        return report, ledger, packages, raw_chunks
