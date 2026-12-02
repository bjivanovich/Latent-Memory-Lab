"""
Unit tests for ThreeStageMemoryRetriever (Dual Gate, Cartridge Entity Extraction,
IDF-Hybrid Tier-2 Atomic + Tier-3 Verbatim Fallback) and AntigravityHistoryIngestor.
"""

from __future__ import annotations

import pathlib
from typing import Any, Dict

from memory.ingestion.antigravity_history_ingestor import build_chronological_project_corpus
from memory.ingestion.auto_ingestor import AutoMemoryIngestor
from memory.retrieval.three_stage_retriever import (
    ThreeStageMemoryRetriever,
    extract_cartridge_entities,
)
from training.datasets.builder import CanonicalTextEncoder


MOCK_DOC = """### User Input
En aibot, el pruning de contexto corre en aiscripting_integration.py lineas 3962-4026.
Tambien configuramos MockMainApp con iPhone 13 Pro (390x844) y la tabla devices de phonedb.net con 4048 filas.

### Planner Response
Confirmado: aiscripting_integration.py L3962-4026 purga DOM/screenshots y MockMainApp impone 390x844.
"""


def test_extract_cartridge_entities_filters_generic_cs_terms() -> None:
    texts = [
        "[modules / pruning] aiscripting_integration.py L3962-4026 prunes DOM and screenshots in aibot.",
        "[mcp / baseline] MockMainApp loads devices/device.txt for iPhone 13 Pro (390x844).",
        "[db / schema] SQLite table user_agent_templates and devices from phonedb.net.",
    ]
    ents = extract_cartridge_entities(texts)
    assert "aiscripting_integration.py" in ents
    assert "mockmainapp" in ents
    assert "user_agent_templates" in ents
    assert "phonedb.net" in ents
    assert "aibot" in ents
    # Generic CS terms must NOT leak into cartridge-specific entity triggers
    assert "python" not in ents
    assert "git" not in ents
    assert "http" not in ents
    assert "sqlite" not in ents


def test_three_stage_retriever_dual_gate_and_tier3_fallback(tmp_path: pathlib.Path) -> None:
    def consolidator(w_idx: int, total_w: int, living_state: str, win_text: str) -> Dict[str, Any]:
        return {
            "updates": [
                {
                    "action": "ADD",
                    "topic": "aibot_modules",
                    "decision_id": "context_pruning",
                    "milestone_state": "IMPLEMENTED",
                    "files": ["llm/aiscripting_integration.py"],
                    "summary": "Context pruning in aiscripting_integration.py lines 3962-4026 purges DOM and screenshots.",
                },
                {
                    "action": "ADD",
                    "topic": "mcp_mobile",
                    "decision_id": "mockmainapp_baseline",
                    "milestone_state": "IMPLEMENTED",
                    "files": ["llm/mcp_server.py"],
                    "summary": "MockMainApp enforces iPhone 13 Pro (390x844) and devices table uses phonedb.net (4048 rows).",
                },
            ]
        }

    cart_dir = tmp_path / "cartridge"
    ingestor = AutoMemoryIngestor(
        encoder=CanonicalTextEncoder(mode="hash", dim=768),
        consolidator=consolidator,
        window_token_budget=500,
        overlap_chunks=0,
        raw_chunk_tokens=120,
    )
    ingestor.ingest_text(
        text=MOCK_DOC,
        source_path="mock.md",
        project_id="test_proj",
        output_dir=cart_dir,
    )

    ret = ThreeStageMemoryRetriever(
        cartridge_dir=cart_dir,
        encoder=CanonicalTextEncoder(mode="hash", dim=768),
        null_threshold=0.50,
        e5_gate_threshold=0.95,
    )

    # 1. Project query where W_q missed (null_prob=0.99) -> Dual Gate rescues via cartridge_entity!
    res_pos = ret.retrieve(
        "En que lineas funciona el pruning en aiscripting_integration.py?",
        stage1_null_prob=0.99,
        top_k_atomic=2,
        top_k_raw=1,
    )
    assert res_pos.gate.triggered is True
    assert res_pos.gate.reason == "cartridge_entity"
    assert "aiscripting_integration.py" in res_pos.gate.matched_entities
    assert len(res_pos.atomic_items) == 2
    assert res_pos.atomic_items[0].item_id == "context_pruning"
    assert len(res_pos.raw_vault_items) == 1

    prompt = ret.format_memory_prompt("Pregunta", res_pos)
    assert "DECISIONES ACTIVAS DEL PROYECTO" in prompt
    assert "EVIDENCIA LITERAL HISTORICA" in prompt

    # 2. General CS negative control -> must ABSTAIN (0 tokens!)
    res_neg = ret.retrieve(
        "What is the difference between git merge and git rebase?",
        stage1_null_prob=1.0,
        top_k_atomic=2,
        top_k_raw=1,
    )
    assert res_neg.gate.triggered is False
    assert res_neg.gate.reason == "abstain"
    assert len(res_neg.atomic_items) == 0
    assert len(res_neg.raw_vault_items) == 0


def test_build_chronological_project_corpus_filters_and_orders(tmp_path: pathlib.Path) -> None:
    brain = tmp_path / "brain"
    s1 = brain / "sess-old"
    s2 = brain / "sess-unrelated"
    s3 = brain / "sess-new"
    for d in (s1, s2, s3):
        d.mkdir(parents=True)

    f1 = s1 / "implementation_plan.md"
    f1.write_text("# Plan aibot v1\nInitial architecture for aiscripting_integration.py in aibot project.\n" * 3, encoding="utf-8")
    f_skip = s1 / "keybox_notes.md"
    f_skip.write_text("should never be included in aibot corpus\n" * 5, encoding="utf-8")

    f2 = s2 / "notes.md"
    f2.write_text("# Cooking recipes\nPasta and salad notes unrelated to software.\n" * 4, encoding="utf-8")

    f3 = s3 / "walkthrough.md"
    f3.write_text("# Walkthrough aibot v2\nUpdated mcp_server.py with 17 tools in aibot.\n" * 3, encoding="utf-8")

    out = tmp_path / "out"
    corpus_path, manifest, stats = build_chronological_project_corpus(
        brain_dir=brain,
        project_keywords=["aibot", "aiscripting", "mcp_server"],
        output_dir=out,
        include_transcripts=False,
    )
    assert stats["sessions_included"] == 2
    assert len(manifest) == 2
    text = corpus_path.read_text(encoding="utf-8")
    assert "Plan aibot v1" in text
    assert "Walkthrough aibot v2" in text
    assert "Cooking recipes" not in text
    assert "should never be included" not in text
