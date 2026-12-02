"""
Downloader and parser for LongMemEval (xiaowu0162/longmemeval-cleaned) oracle split.
Provides real-world multi-session conversational memory questions, evidence turns,
hard distractors from non-evidence turns, and abstention (negative control) cases.
"""

from __future__ import annotations

import json
import pathlib
import random
import urllib.request
from typing import Any, Dict, List, Optional

from training.datasets.schema import CalibrationSample

LONGMEMEVAL_ORACLE_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned"
    "/resolve/main/longmemeval_oracle.json"
)


def download_longmemeval_oracle(
    cache_dir: str | pathlib.Path = "training/datasets/cache",
    url: str = LONGMEMEVAL_ORACLE_URL,
    timeout_seconds: int = 60,
    force: bool = False,
) -> pathlib.Path:
    """Downloads longmemeval_oracle.json into cache_dir if not already present."""
    target_dir = pathlib.Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / "longmemeval_oracle.json"

    if target_file.exists() and target_file.stat().st_size > 0 and not force:
        return target_file

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Qwen-Memory-Lab/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        data = resp.read()

    tmp_file = target_file.with_suffix(".json.tmp")
    tmp_file.write_bytes(data)
    tmp_file.replace(target_file)
    return target_file


def _truncate_text(text: str, max_chars: int = 420) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def parse_longmemeval_records(
    raw_items: List[Dict[str, Any]],
    seed: int = 42,
    max_samples: Optional[int] = None,
    num_distractors: int = 4,
    max_fact_chars: int = 420,
) -> List[CalibrationSample]:
    """
    Converts raw LongMemEval oracle JSON entries into CalibrationSample objects.
    Extracts turns marked with `has_answer=True` as ground-truth memory_facts and
    non-answer user turns as realistic conversational distractors.
    """
    rng = random.Random(seed)
    items = list(raw_items)
    rng.shuffle(items)
    if max_samples is not None:
        items = items[:max_samples]

    # Collect a global pool of non-answer turns to use as distractors when local sessions are short
    distractor_pool: List[str] = []
    for item in items:
        for session in item.get("haystack_sessions", []):
            for turn in session:
                if not turn.get("has_answer", False) and turn.get("role") == "user":
                    txt = _truncate_text(str(turn.get("content", "")), max_fact_chars)
                    if len(txt) >= 20:
                        distractor_pool.append(txt)

    n_total = len(items)
    n_train = max(1, int(n_total * 0.80)) if n_total > 2 else n_total
    n_val = max(1, int(n_total * 0.10)) if n_total > 2 else 0

    samples: List[CalibrationSample] = []
    for idx, item in enumerate(items):
        if idx < n_train:
            split = "train"
        elif idx < n_train + n_val:
            split = "val"
        else:
            split = "test"

        q_id = str(item.get("question_id", f"lme_{idx:05d}"))
        q_type = str(item.get("question_type", "unknown"))
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        is_abstention = q_id.endswith("_abs") or "abstention" in q_type.lower()

        evidence_facts: List[str] = []
        local_distractors: List[str] = []
        session_dates = item.get("haystack_dates", [])

        for s_idx, session in enumerate(item.get("haystack_sessions", [])):
            date_prefix = (
                f"[{session_dates[s_idx]}] "
                if s_idx < len(session_dates) and session_dates[s_idx]
                else ""
            )
            for turn in session:
                content = _truncate_text(str(turn.get("content", "")), max_fact_chars)
                if not content:
                    continue
                if turn.get("has_answer", False):
                    evidence_facts.append(f"{date_prefix}{content}")
                elif turn.get("role") == "user" and len(content) >= 20:
                    local_distractors.append(f"{date_prefix}{content}")

        if not question:
            continue

        # Fall back to global pool for additional distractors if needed
        chosen_distractors = list(local_distractors[:num_distractors])
        if len(chosen_distractors) < num_distractors and distractor_pool:
            needed = num_distractors - len(chosen_distractors)
            sampled = rng.sample(distractor_pool, k=min(needed, len(distractor_pool)))
            chosen_distractors.extend(sampled)

        # Keep at most 2 concise evidence facts per sample so teacher prompts stay focused
        if is_abstention:
            memory_facts: List[str] = []
        else:
            memory_facts = evidence_facts[:2]
            if not memory_facts:
                # Skip malformed positive items without evidence
                continue

        samples.append(
            CalibrationSample(
                sample_id=f"lme_{q_id}",
                source="longmemeval",
                split=split,
                language="en",
                project_id=f"longmemeval_{q_id}",
                memory_facts=memory_facts,
                distractor_facts=chosen_distractors[:num_distractors],
                query=question,
                expected_answer=answer,
                is_negative_control=is_abstention,
                metadata={
                    "question_type": q_type,
                    "question_date": item.get("question_date", ""),
                },
            )
        )

    return samples


def load_longmemeval_samples(
    cache_dir: str | pathlib.Path = "training/datasets/cache",
    seed: int = 42,
    max_samples: Optional[int] = None,
    num_distractors: int = 4,
    allow_download: bool = True,
) -> List[CalibrationSample]:
    """Loads LongMemEval oracle samples, downloading the JSON file if needed."""
    cache_file = pathlib.Path(cache_dir) / "longmemeval_oracle.json"
    if not cache_file.exists():
        if not allow_download:
            raise FileNotFoundError(f"LongMemEval cache not found at {cache_file}")
        cache_file = download_longmemeval_oracle(cache_dir=cache_dir)

    raw_items = json.loads(cache_file.read_text(encoding="utf-8"))
    return parse_longmemeval_records(
        raw_items=raw_items,
        seed=seed,
        max_samples=max_samples,
        num_distractors=num_distractors,
    )
