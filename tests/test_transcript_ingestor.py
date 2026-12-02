"""
Unit tests for the autonomous two-stage memory ingestion engine (Step A Raw Vault + Step B
Windowed Consolidation + chronological superseding + cartridge persistence).
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

import numpy as np

from memory.ingestion.auto_ingestor import (
    AutoMemoryIngestor,
    LivingDecisionLedger,
    extract_json_object,
    pack_chunks_into_windows,
    split_document_into_chunks,
)
from training.datasets.builder import CanonicalTextEncoder


SAMPLE_TRANSCRIPT = """### User Input
Let us configure our A100 Colab training run. We have 112.6 GB disk total and 69.7 GB free.
Initially let us download the 30.2 GB dataset locally and export F16 weights.

### Planner Response
Noted: starting with local dataset download and F16 precision.

### User Input
Wait, 30.2 GB locally will fill the Colab disk during GGUF conversion!
Switch to streaming=True on bjivanovich/webui-75k-mobile and switch precision from F16 to BF16 to avoid NaN overflow.

### Planner Response
Updated plan: streaming=True with zero local dataset disk usage, and BF16 precision (bf16=True).

### User Input
Also set MockMainApp to use iPhone 14 Pro Max (430x932) instead of 1920x1080 desktop.

### Planner Response
Done. MockMainApp now defaults to iPhone 14 Pro Max at 430x932.
"""


def test_split_and_pack_windows_preserves_lines() -> None:
    chunks = split_document_into_chunks(SAMPLE_TRANSCRIPT, max_chunk_tokens=60, min_chunk_tokens=15)
    assert len(chunks) >= 3
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line >= 18
    windows = pack_chunks_into_windows(chunks, window_token_budget=110, overlap_chunks=1)
    assert len(windows) >= 2
    # Overlap guarantees adjacent windows share at least one boundary chunk when > 1 window.
    assert windows[0][-1].chunk_id == windows[1][0].chunk_id


def test_extract_json_object_handles_think_and_fences() -> None:
    raw = """<think>Analyzing window updates carefully...</think>
Here is the JSON:
```json
{
  "updates": [
    {"action": "ADD", "topic": "training", "decision_id": "prec_1", "summary": "Use BF16",},
  ]
}
```
"""
    parsed = extract_json_object(raw)
    assert parsed is not None
    assert len(parsed["updates"]) == 1
    assert parsed["updates"][0]["decision_id"] == "prec_1"


def test_ledger_chronological_supersede_and_packaging() -> None:
    ledger = LivingDecisionLedger()
    ledger.apply_updates(
        [
            {
                "action": "ADD",
                "topic": "Training Colab",
                "decision_id": "precision_mode",
                "summary": "Use F16 precision on A100",
                "rationale": "Initial default",
            },
            {
                "action": "ADD",
                "topic": "Training Colab",
                "decision_id": "dataset_load",
                "summary": "Download 30.2 GB dataset locally",
            },
        ],
        window_index=0,
        line_range=(1, 10),
    )
    assert len(ledger.active_decisions()) == 2
    assert len(ledger.superseded_decisions()) == 0

    # Window 1 supersedes both earlier decisions.
    ledger.apply_updates(
        [
            {
                "action": "SUPERSEDE",
                "topic": "training_colab",
                "decision_id": "precision_mode_bf16",
                "supersedes_id": "precision_mode",
                "summary": "Use BF16 precision (bf16=True) on A100",
                "rationale": "Avoid FP16 >65500 overflow",
            },
            {
                "action": "SUPERSEDE",
                "topic": "training_colab",
                "decision_id": "dataset_streaming",
                "supersedes_id": "dataset_load",
                "summary": "Use streaming=True on bjivanovich/webui-75k-mobile",
                "rationale": "Avoid filling 69.7 GB free Colab disk",
            },
        ],
        window_index=1,
        line_range=(11, 20),
    )

    active = ledger.active_decisions()
    superseded = ledger.superseded_decisions()
    assert len(active) == 2
    assert len(superseded) == 2
    assert all("BF16" in d.summary or "streaming=True" in d.summary for d in active)

    pkgs = ledger.build_topic_packages()
    assert len(pkgs) == 1
    assert pkgs[0].topic == "training_colab"
    assert "BF16" in pkgs[0].rendered_text
    assert "Superseded previous choice" in pkgs[0].rendered_text
    assert len(pkgs[0].superseded_notes) == 2


def test_auto_ingestor_end_to_end_with_mock_consolidator(tmp_path: pathlib.Path) -> None:
    calls: List[int] = []

    def mock_consolidator(w_idx: int, total_w: int, living_state: str, win_text: str) -> Dict[str, Any]:
        calls.append(w_idx)
        if w_idx == 0:
            return {
                "updates": [
                    {
                        "action": "ADD",
                        "topic": "colab_training",
                        "decision_id": "prec_f16",
                        "summary": "Initial plan uses F16 precision and 30.2 GB local download",
                    }
                ]
            }
        return {
            "updates": [
                {
                    "action": "SUPERSEDE",
                    "topic": "colab_training",
                    "decision_id": "prec_bf16",
                    "supersedes_id": "prec_f16",
                    "summary": "Final plan uses BF16 precision and streaming=True on bjivanovich/webui-75k-mobile",
                    "rationale": "Prevent disk overflow and FP16 NaN",
                },
                {
                    "action": "ADD",
                    "topic": "mobile_baseline",
                    "decision_id": "viewport_baseline",
                    "summary": "MockMainApp uses iPhone 14 Pro Max (430x932)",
                },
            ]
        }

    ingestor = AutoMemoryIngestor(
        encoder=CanonicalTextEncoder(mode="hash", dim=768),
        consolidator=mock_consolidator,
        window_token_budget=110,
        overlap_chunks=1,
        raw_chunk_tokens=60,
    )
    out_dir = tmp_path / "ingest_out"
    report, ledger, packages, raw_chunks = ingestor.ingest_text(
        text=SAMPLE_TRANSCRIPT,
        source_path="sample.md",
        project_id="unit_test_proj",
        output_dir=out_dir,
    )

    assert len(calls) == report.window_count
    assert report.raw_chunk_count == len(raw_chunks)
    assert report.active_decision_count == 2
    assert report.superseded_decision_count == 1
    assert report.topic_package_count == 2
    assert (out_dir / "unit_test_proj.qmem").exists()
    assert (out_dir / "tier2_memory_bank.npz").exists()
    assert (out_dir / "tier2_memory_index.json").exists()
    assert (out_dir / "atomic_memory_bank.npz").exists()
    assert (out_dir / "atomic_memory_index.json").exists()
    assert (out_dir / "atomic_decisions_meta.json").exists()
    assert (out_dir / "raw_vault_chunks.jsonl").exists()
    assert (out_dir / "raw_vault_vectors.npz").exists()

    with np.load(out_dir / "tier2_memory_bank.npz", allow_pickle=False) as bank:
        assert bank["vectors"].shape == (2, 768)
    with np.load(out_dir / "atomic_memory_bank.npz", allow_pickle=False) as abank:
        assert abank["vectors"].shape == (2, 768)
    saved_report = json.loads((out_dir / "ingestion_report.json").read_text(encoding="utf-8"))
    assert saved_report["active_decision_count"] == 2


def test_auto_ingestor_bisects_window_on_parse_error(tmp_path: pathlib.Path) -> None:
    calls: List[int] = []

    def flaky_consolidator(w_idx: int, total_w: int, living_state: str, win_text: str) -> Dict[str, Any]:
        calls.append(len(win_text))
        # Fail ONLY on the very first call (full window), succeed on both bisected halves.
        if len(calls) == 1:
            return {"updates": [], "_parse_error": True}
        return {
            "updates": [
                {
                    "action": "ADD",
                    "topic": "agentic_pipeline_modules",
                    "decision_id": f"mod_part_{len(calls)}",
                    "milestone_state": "IMPLEMENTED",
                    "files": ["llm/aiscripting_integration.py"],
                    "summary": f"Recovered detail chunk {len(calls)} from bisected window",
                }
            ]
        }

    ingestor = AutoMemoryIngestor(
        encoder=CanonicalTextEncoder(mode="hash", dim=768),
        consolidator=flaky_consolidator,
        window_token_budget=500,
        overlap_chunks=0,
        raw_chunk_tokens=45,
    )
    report, ledger, _, _ = ingestor.ingest_text(
        text=SAMPLE_TRANSCRIPT,
        source_path="flaky.md",
        project_id="bisect_test",
        output_dir=tmp_path / "bisect_out",
    )
    assert len(calls) >= 3
    assert report.windows_failed == 0
    assert report.active_decision_count >= 2
    assert any("llm/aiscripting_integration.py" in d.files for d in ledger.active_decisions())
