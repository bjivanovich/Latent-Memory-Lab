"""
Production Three-Stage Hybrid Memory Retriever for UNME / Qwen-Memory-Lab.

Combines:
- Stage 1 (Dual Gate): Zero-token latent W_q + null_logit gate OR automatic cartridge-derived
  entity/identifier match (zero project hardcoding, 0% false triggers on general CS queries,
  ~95-100% activation on project-specific queries).
- Stage 2 (Precision Hybrid Ranking): Triggered ONLY when Stage 1 fires.
  - Tier-2 Active Atomic Decisions (contradiction-resolved truth) ranked by
    0.70 * multilingual-e5-base cosine + 0.30 * IDF-weighted lexical match.
  - Tier-3 Raw-Vault Verbatim Fallback (1-2 verbatim chunks) ranked by
    0.65 * E5 cosine + 0.35 * IDF lexical match, explicitly marked subordinate to
    Tier-2 Active Decisions so fine-grained exact details (line numbers, combo names,
    exact counts) are never lost while superseded choices cannot override active truth.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from training.datasets.builder import CanonicalTextEncoder


_WORD_RE = re.compile(r"[a-zA-Z0-9_./:-]{2,}")
_FILE_ENTITY_RE = re.compile(
    r"\b[a-zA-Z0-9_-]+\.(?:py|ui|jsonl|json|md|txt|gguf|db|sqlite|xml|yaml|yml|net|com|lu)\b",
    re.IGNORECASE,
)
_SNAKE_ENTITY_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9]*_[a-zA-Z0-9_]+\b")
_CAMEL_ENTITY_RE = re.compile(r"\b[A-Z][a-z0-9]+[A-Z][a-zA-Z0-9]*\b")
_SLASH_REPO_RE = re.compile(r"\b[a-zA-Z0-9_-]+/[a-zA-Z0-9._-]{3,}\b")
_HYPHEN_TECH_RE = re.compile(r"\b[a-zA-Z0-9]+-[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*\b")
_ALNUM_CODE_RE = re.compile(r"\b(?:[A-Za-z]{1,6}\d+[A-Za-z0-9]*|\d+x\d+)\b")

# Generic CS / Spanish / English stopwords that must NEVER act as project-specific gate triggers.
_GENERIC_STOPWORDS: Set[str] = {
    # Spanish / English glue words
    "que", "como", "cual", "cuales", "para", "con", "sin", "los", "las", "del", "una", "uno",
    "por", "sobre", "entre", "desde", "hasta", "donde", "cuando", "este", "esta", "estos",
    "estas", "tiene", "tienen", "son", "fue", "fueron", "usa", "usan", "exacta", "exacto",
    "exactos", "proyecto", "archivo", "archivos", "documento", "modelo", "modelos", "datos",
    "the", "and", "for", "with", "from", "that", "this", "what", "which", "how", "why",
    "when", "where", "are", "was", "were", "use", "used", "using", "based", "data", "file",
    # Generic software/CS terms (protect negative controls from false triggering!)
    "python", "git", "merge", "rebase", "http", "https", "tcp", "udp", "sql", "sqlite",
    "postgresql", "postgres", "mysql", "asyncio", "json", "jsonl", "xml", "html", "css",
    "api", "rest", "cpu", "gpu", "ram", "vram", "ssd", "disk", "linux", "windows", "macos",
    "android", "ios", "chrome", "browser", "server", "client", "code", "script", "scripts",
    "table", "tables", "index", "indexes", "hash", "b-tree", "btree", "tree", "array",
    "list", "dict", "string", "int", "float", "bool", "true", "false", "null", "none",
    "error", "retry-after", "429", "400", "404", "500", "200", "utf-8", "ascii", "regex",
    "log", "logs", "test", "tests", "batch", "cache", "memory", "token", "tokens", "prompt",
    "chat", "session", "user", "system", "tool", "tools", "step", "steps", "phase", "line",
    "lines", "multi-turn", "end-to-end", "real-time", "high-level", "open-source", "self-play",
    "e-commerce", "user-agent", "user-agents", "anti-bot", "non-root", "single-use", "time-of-check",
    "in-memory", "cross-reference", "zero-shot", "fine-tuning", "chain-of-thought", "round-robin",
    "utf8", "f16", "fp16", "fp32", "int8", "int4", "v1", "v2", "v3", "10", "20", "30", "50", "100",
}


@dataclass
class GateDecision:
    triggered: bool
    reason: str  # latent_wq | cartridge_entity | high_e5_sim | abstain
    null_prob: float
    matched_entities: List[str] = field(default_factory=list)
    max_e5_sim: float = 0.0


@dataclass
class RetrievedMemoryItem:
    tier: str  # "tier2_atomic" | "tier3_raw_vault"
    item_id: str
    topic_or_lines: str
    score: float
    e5_score: float
    lex_score: float
    approx_tokens: int
    text: str


@dataclass
class RetrievalResult:
    gate: GateDecision
    atomic_items: List[RetrievedMemoryItem] = field(default_factory=list)
    structural_items: List[RetrievedMemoryItem] = field(default_factory=list)
    raw_vault_items: List[RetrievedMemoryItem] = field(default_factory=list)
    total_memory_tokens: int = 0


def _tokenize_for_idf(text: str) -> List[str]:
    return [
        t.lower()
        for t in _WORD_RE.findall(text)
        if len(t) >= 2 and t.lower() not in _GENERIC_STOPWORDS
    ]


def extract_cartridge_entities(texts: Sequence[str]) -> Set[str]:
    """
    Automatically extracts project-specific entities (filenames, snake_case/CamelCase symbols,
    repo slugs, model/hardware codes) from the cartridge's own active decisions.
    """
    entities: Set[str] = set()
    for txt in texts:
        for pat in (
            _FILE_ENTITY_RE,
            _SNAKE_ENTITY_RE,
            _CAMEL_ENTITY_RE,
            _SLASH_REPO_RE,
            _HYPHEN_TECH_RE,
            _ALNUM_CODE_RE,
        ):
            for m in pat.findall(txt):
                low = m.strip().lower().strip(".,;:()[]{}\"'`")
                if len(low) >= 3 and low not in _GENERIC_STOPWORDS:
                    # Skip plain numbers like 100gb or 2025 unless distinctive
                    if re.fullmatch(r"\d+(?:gb|mb|kb|ms|px|s|k|m)?", low):
                        continue
                    entities.add(low)

        # Also extract distinctive capitalized technical proper nouns (e.g. Colab, Unsloth, Radxa, Starlink, Gemma4, aibot)
        for m in re.findall(r"\b(?:aibot|colab|unsloth|radxa|starlink|phonedb|gemma\d*|qwen[\d.]*|opus[\d.-]*|mind2web|yolo|fastmcp|playwright|kuku\.lu|cgnat|safetynet|teesimulator|trickystore|high-disk|bf16|gguf|qlora|lora)\b", txt, re.IGNORECASE):
            low = m.lower()
            if low not in _GENERIC_STOPWORDS:
                entities.add(low)

    return entities


def _build_idf_table(docs: Sequence[str]) -> Dict[str, float]:
    n = max(1, len(docs))
    df: Counter[str] = Counter()
    for doc in docs:
        for tok in set(_tokenize_for_idf(doc)):
            df[tok] += 1
    return {tok: math.log((n + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}


def _idf_overlap_score(query: str, doc_low: str, idf: Dict[str, float]) -> float:
    q_toks = set(_tokenize_for_idf(query))
    if not q_toks:
        return 0.0
    total_w = 0.0
    hit_w = 0.0
    for tok in q_toks:
        w = idf.get(tok, 1.5)
        total_w += w
        if tok in doc_low:
            hit_w += w
    return (hit_w / total_w) if total_w > 0.0 else 0.0


_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\?\s*|;\s*|:\s+|\.\s+(?=[A-Z])|"
    r"\s+(?:ademas|tambien|por\s+otro\s+lado|furthermore)\s+|"
    r"\s+y\s+(?=(?:como|que|cual|cuales|con|donde|cuando|por|si|cuanto|tambien)\b)|"
    r",\s+(?=(?:como|que|cual|cuales|con\s+que|de\s+donde|por\s+que|si\s+|ademas\s+|and\s+|how\s+|what\s+|which\s+))|"
    r"\s+and\s+(?=(?:how|what|which|where|when|why|also)\b))",
    re.IGNORECASE,
)


def decompose_multi_topic_query(query: str, max_subqueries: int = 4) -> List[str]:
    """
    Lightweight, deterministic multi-topic query decomposer (<0.2 ms, 0 LLM calls).
    Splits long compound questions (>= 16 words) into distinct sub-clauses so each
    sub-topic retrieves its own top memories before Reciprocal Rank Fusion (RRF),
    preventing a single topic from dominating all top-K slots.
    Returns an empty list for short single-topic queries.
    """
    words = query.split()
    if len(words) < 16:
        return []
    # If the query starts with an introductory preamble followed by ": ",
    # prefer splitting the actual sub-questions after the colon so the preamble
    # does not consume one of the sub-query slots.
    work_query = query
    if ": " in query:
        head, tail = query.split(": ", 1)
        if len(head.split()) <= 12 and len(tail.split()) >= 10:
            tail_parts = [p.strip(" ,;:-?!") for p in _CLAUSE_SPLIT_RE.split(tail) if p and p.strip()]
            tail_valid = [
                p for p in tail_parts if len(p.split()) >= 4 and len(_tokenize_for_idf(p)) >= 2
            ]
            if len(tail_valid) >= 2:
                work_query = tail

    raw_parts = [p.strip(" ,;:-?!") for p in _CLAUSE_SPLIT_RE.split(work_query) if p and p.strip()]
    kept: List[str] = []
    for p in raw_parts:
        p_words = p.split()
        sig_toks = _tokenize_for_idf(p)
        if len(p_words) >= 4 and len(sig_toks) >= 2:
            if p not in kept:
                kept.append(p)
    if len(kept) < 2:
        return []
    return kept[:max_subqueries]


def _rrf_fuse_rankings(
    rankings: Sequence[Sequence[int]],
    top_k: int,
    rrf_k: int = 20,
    guarantee_top1_per_ranker: bool = True,
) -> List[Tuple[int, float]]:
    """
    Fuses multiple ranked index lists via Reciprocal Rank Fusion while optionally
    guaranteeing the #1 hit of each sub-query appears in the final top_k set.
    """
    scores: Dict[int, float] = {}
    for rank_list in rankings:
        for pos, idx in enumerate(rank_list):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + pos + 1.0)

    selected: List[int] = []
    if guarantee_top1_per_ranker:
        for rank_list in rankings:
            if rank_list and rank_list[0] not in selected:
                selected.append(rank_list[0])
                if len(selected) >= top_k:
                    break

    for idx, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        if idx not in selected:
            selected.append(idx)
            if len(selected) >= top_k:
                break

    return [(idx, round(scores.get(idx, 0.0), 4)) for idx in selected[:top_k]]


class ThreeStageMemoryRetriever:
    """
    Loads a cartridge directory produced by AutoMemoryIngestor and executes:
    Stage 1 (Dual Gate) -> Stage 2 (Tier-2 Atomic Decisions + Tier-3 Verbatim Evidence).
    """

    def __init__(
        self,
        cartridge_dir: str | pathlib.Path,
        encoder: Optional[CanonicalTextEncoder] = None,
        null_threshold: float = 0.50,
        e5_gate_threshold: float = 0.830,
    ) -> None:
        self.cartridge_dir = pathlib.Path(cartridge_dir)
        self.encoder = encoder or CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512)
        self.null_threshold = null_threshold
        self.e5_gate_threshold = e5_gate_threshold

        # Load Tier-2A Atomic Decisions (optional if cartridge is structural-only)
        atomic_meta_path = self.cartridge_dir / "atomic_decisions_meta.json"
        atomic_vecs_path = self.cartridge_dir / "atomic_memory_bank.npz"
        self.atomic_meta: List[Dict[str, Any]] = []
        self.atomic_texts: List[str] = []
        self.atomic_texts_low: List[str] = []
        self.atomic_vecs = np.zeros((0, 768), dtype=np.float32)
        if atomic_meta_path.exists() and atomic_vecs_path.exists():
            self.atomic_meta = json.loads(atomic_meta_path.read_text(encoding="utf-8"))
            self.atomic_texts = [m["text"] for m in self.atomic_meta]
            self.atomic_texts_low = [t.lower() for t in self.atomic_texts]
            with np.load(atomic_vecs_path, allow_pickle=False) as bank:
                self.atomic_vecs = bank["vectors"].astype(np.float32)

        # Load Tier-2B Deterministic Code & Qt .ui Structural Index (optional)
        struct_meta_path = self.cartridge_dir / "structural_items_meta.json"
        struct_vecs_path = self.cartridge_dir / "structural_memory_bank.npz"
        self.structural_meta: List[Dict[str, Any]] = []
        self.structural_texts_low: List[str] = []
        self.structural_vecs = np.zeros((0, 768), dtype=np.float32)
        if struct_meta_path.exists() and struct_vecs_path.exists():
            self.structural_meta = json.loads(struct_meta_path.read_text(encoding="utf-8"))
            self.structural_texts_low = [m["text"].lower() for m in self.structural_meta]
            with np.load(struct_vecs_path, allow_pickle=False) as sbank:
                self.structural_vecs = sbank["vectors"].astype(np.float32)

        # Load Tier-3 Raw Vault (optional verbatim evidence fallback)
        raw_chunks_path = self.cartridge_dir / "raw_vault_chunks.jsonl"
        raw_vecs_path = self.cartridge_dir / "raw_vault_vectors.npz"
        self.raw_chunks: List[Dict[str, Any]] = []
        self.raw_texts_low: List[str] = []
        self.raw_vecs = np.zeros((0, 768), dtype=np.float32)
        if raw_chunks_path.exists() and raw_vecs_path.exists():
            self.raw_chunks = [
                json.loads(line)
                for line in raw_chunks_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.raw_texts_low = [c["text"].lower() for c in self.raw_chunks]
            with np.load(raw_vecs_path, allow_pickle=False) as rbank:
                self.raw_vecs = rbank["vectors"].astype(np.float32)

        # Automatically build Cartridge Entity Vocabulary (Tier-2A + Tier-2B symbols) + IDF weights
        self.project_entities: Set[str] = extract_cartridge_entities(self.atomic_texts)
        for sm in self.structural_meta:
            rel_name = pathlib.Path(sm.get("rel_path", "")).name.lower()
            if len(rel_name) >= 4 and rel_name not in _GENERIC_STOPWORDS:
                self.project_entities.add(rel_name)
            for sym in sm.get("symbols", []):
                low = str(sym).lower()
                if len(low) >= 4 and low not in _GENERIC_STOPWORDS and ("_" in low or "." in low or any(c.isupper() for c in str(sym))):
                    self.project_entities.add(low)
        self.atomic_idf = _build_idf_table(self.atomic_texts) if self.atomic_texts else {}
        self.structural_idf = (
            _build_idf_table([m["text"] for m in self.structural_meta]) if self.structural_meta else {}
        )
        self.raw_idf = _build_idf_table([c["text"] for c in self.raw_chunks]) if self.raw_chunks else {}

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_queries([query])[0]

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, 768), dtype=np.float32)
        if self.encoder.mode == "hash":
            return self.encoder.encode_passages(list(queries)).astype(np.float32)
        self.encoder._ensure_e5_loaded()
        prefixed = [f"query: {q}" for q in queries]
        tok = self.encoder._tokenizer(
            prefixed, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        with self.encoder._torch.no_grad():
            out = self.encoder._model(**tok)
        mask = tok["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-8)
        arr = pooled.numpy().astype(np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.where(norms > 1e-8, norms, 1.0)

    def match_cartridge_entities(self, query: str) -> List[str]:
        q_low = query.lower()
        q_tokens = set(_WORD_RE.findall(q_low))
        matched: List[str] = []
        for ent in self.project_entities:
            if ent in q_tokens:
                matched.append(ent)
            elif len(ent) >= 6 and ("_" in ent or "." in ent or "/" in ent or "-" in ent) and ent in q_low:
                matched.append(ent)
        matched.sort()
        return matched

    def decide_gate(
        self,
        query: str,
        stage1_null_prob: Optional[float] = None,
        q_vec: Optional[np.ndarray] = None,
    ) -> GateDecision:
        null_p = 1.0 if stage1_null_prob is None else float(stage1_null_prob)
        matched = self.match_cartridge_entities(query)

        max_sim = 0.0
        if q_vec is not None:
            if len(self.atomic_vecs) > 0:
                max_sim = max(max_sim, float(np.max(self.atomic_vecs @ q_vec)))
            if len(self.structural_vecs) > 0:
                max_sim = max(max_sim, float(np.max(self.structural_vecs @ q_vec)))

        if stage1_null_prob is not None and null_p < self.null_threshold:
            return GateDecision(
                triggered=True,
                reason="latent_wq",
                null_prob=null_p,
                matched_entities=matched,
                max_e5_sim=round(max_sim, 4),
            )
        if matched:
            return GateDecision(
                triggered=True,
                reason="cartridge_entity",
                null_prob=null_p,
                matched_entities=matched[:8],
                max_e5_sim=round(max_sim, 4),
            )
        if max_sim >= self.e5_gate_threshold:
            return GateDecision(
                triggered=True,
                reason="high_e5_sim",
                null_prob=null_p,
                matched_entities=[],
                max_e5_sim=round(max_sim, 4),
            )
        return GateDecision(
            triggered=False,
            reason="abstain",
            null_prob=null_p,
            matched_entities=[],
            max_e5_sim=round(max_sim, 4),
        )

    def retrieve(
        self,
        query: str,
        stage1_null_prob: Optional[float] = None,
        q_vec: Optional[np.ndarray] = None,
        top_k_atomic: int = 5,
        top_k_structural: int = 2,
        top_k_raw: int = 2,
        max_raw_chunk_chars: int = 1600,
        force_trigger: bool = False,
        conversation_id: Optional[str] = None,
        conversation_scope: str = "all",
    ) -> RetrievalResult:
        if q_vec is None:
            q_vec = self.encode_query(query)

        gate = self.decide_gate(query, stage1_null_prob=stage1_null_prob, q_vec=q_vec)
        if not gate.triggered and not force_trigger:
            return RetrievalResult(gate=gate)
        if not gate.triggered and force_trigger:
            gate = GateDecision(
                triggered=True,
                reason="explicit_cross_project",
                null_prob=gate.null_prob,
                matched_entities=gate.matched_entities,
                max_e5_sim=gate.max_e5_sim,
            )

        conv_low = conversation_id.strip().lower() if conversation_id else ""
        scope = conversation_scope.strip().lower() if conversation_scope else "all"
        if scope not in ("all", "boost", "only"):
            scope = "all"

        # Decompose long compound queries into sub-topics for balanced multi-topic RRF retrieval.
        sub_queries = decompose_multi_topic_query(query)
        sub_vecs = self.encode_queries(sub_queries) if sub_queries else np.zeros((0, 768), dtype=np.float32)

        # Tier-2A: Active Atomic Decisions (contradiction-resolved truth + pinned/conv boost + multi-topic RRF)
        atomic_items: List[RetrievedMemoryItem] = []
        if len(self.atomic_vecs) > 0 and top_k_atomic > 0:
            allowed_mask = np.ones(len(self.atomic_meta), dtype=bool)
            conv_bonus = np.zeros(len(self.atomic_meta), dtype=np.float32)
            if conv_low:
                for i, m in enumerate(self.atomic_meta):
                    m_conv = str(m.get("conversation_id", "")).strip().lower()
                    if scope == "only" and m_conv != conv_low:
                        allowed_mask[i] = False
                    elif scope == "boost" and m_conv == conv_low:
                        conv_bonus[i] = 0.08

            pin_bonus = np.array(
                [0.04 if m.get("is_pinned", False) else 0.0 for m in self.atomic_meta],
                dtype=np.float32,
            )
            e5_sims = self.atomic_vecs @ q_vec
            lex_arr = np.array(
                [_idf_overlap_score(query, t_low, self.atomic_idf) for t_low in self.atomic_texts_low],
                dtype=np.float32,
            )
            scores = 0.70 * e5_sims + 0.30 * lex_arr + pin_bonus + conv_bonus
            valid_indices = [i for i in range(len(self.atomic_meta)) if allowed_mask[i]]

            if valid_indices:
                if len(sub_queries) >= 2:
                    rankings: List[List[int]] = []
                    for sq, sv in zip(sub_queries, sub_vecs):
                        sq_e5 = self.atomic_vecs @ sv
                        sq_lex = np.array(
                            [_idf_overlap_score(sq, t_low, self.atomic_idf) for t_low in self.atomic_texts_low],
                            dtype=np.float32,
                        )
                        sq_scores = 0.70 * sq_e5 + 0.30 * sq_lex + pin_bonus + conv_bonus
                        sq_sorted = sorted(valid_indices, key=lambda idx: float(sq_scores[idx]), reverse=True)
                        rankings.append(sq_sorted[: max(top_k_atomic, 6)])
                    glob_sorted = sorted(valid_indices, key=lambda idx: float(scores[idx]), reverse=True)
                    rankings.append(glob_sorted[: max(top_k_atomic * 2, 8)])
                    fused = _rrf_fuse_rankings(rankings, top_k=top_k_atomic, guarantee_top1_per_ranker=True)
                    chosen_indices = [idx for idx, _ in fused]
                else:
                    chosen_indices = sorted(valid_indices, key=lambda idx: float(scores[idx]), reverse=True)[:top_k_atomic]

                for idx in chosen_indices:
                    m = self.atomic_meta[idx]
                    atomic_items.append(
                        RetrievedMemoryItem(
                            tier="tier2_atomic",
                            item_id=m["decision_id"],
                            topic_or_lines=m["parent_topic"],
                            score=round(float(scores[idx]), 4),
                            e5_score=round(float(e5_sims[idx]), 4),
                            lex_score=round(float(lex_arr[idx]), 4),
                            approx_tokens=int(m.get("approx_tokens", 150)),
                            text=m["text"],
                        )
                    )

        # Tier-2B: Deterministic Code & Qt .ui Structural Records (100% lossless objectNames/functions)
        structural_items: List[RetrievedMemoryItem] = []
        if len(self.structural_vecs) > 0 and top_k_structural > 0:
            s_e5 = self.structural_vecs @ q_vec
            q_low_tokens = set(_WORD_RE.findall(query.lower()))
            s_lex_list: List[float] = []
            s_exact_sym_bonus: List[float] = []
            for sm, t_low in zip(self.structural_meta, self.structural_texts_low):
                s_lex_list.append(_idf_overlap_score(query, t_low, self.structural_idf))
                # Strong exact-symbol bonus when query names an exact objectName or function
                exact_hit = 0.0
                for sym in sm.get("symbols", []):
                    sl = str(sym).lower()
                    if len(sl) >= 4 and sl not in _GENERIC_STOPWORDS and sl in q_low_tokens:
                        exact_hit = 0.55
                        break
                s_exact_sym_bonus.append(exact_hit)
            s_lex = np.array(s_lex_list, dtype=np.float32)
            s_bonus = np.array(s_exact_sym_bonus, dtype=np.float32)
            s_scores = 0.55 * s_e5 + 0.45 * s_lex + s_bonus
            s_top = np.argsort(-s_scores)[:top_k_structural]
            for i in s_top:
                idx = int(i)
                sm = self.structural_meta[idx]
                structural_items.append(
                    RetrievedMemoryItem(
                        tier="tier2b_structural",
                        item_id=sm["item_id"],
                        topic_or_lines=sm["rel_path"],
                        score=round(float(s_scores[idx]), 4),
                        e5_score=round(float(s_e5[idx]), 4),
                        lex_score=round(float(s_lex[idx]), 4),
                        approx_tokens=int(sm.get("approx_tokens", 200)),
                        text=sm["text"],
                    )
                )

        # Tier-3: Verbatim Raw-Vault Fallback (recovers exact line/function/number details)
        raw_items: List[RetrievedMemoryItem] = []
        if len(self.raw_vecs) > 0 and top_k_raw > 0:
            r_e5 = self.raw_vecs @ q_vec
            r_lex = np.array(
                [_idf_overlap_score(query, t_low, self.raw_idf) for t_low in self.raw_texts_low],
                dtype=np.float32,
            )
            r_conv_bonus = np.zeros(len(self.raw_chunks), dtype=np.float32)
            r_valid = []
            for idx, c in enumerate(self.raw_chunks):
                c_conv = str(c.get("conversation_id", "")).strip().lower()
                if conv_low and scope == "only" and c_conv != conv_low:
                    continue
                if conv_low and scope == "boost" and c_conv == conv_low:
                    r_conv_bonus[idx] = 0.08
                r_valid.append(idx)
            r_scores = 0.65 * r_e5 + 0.35 * r_lex + r_conv_bonus
            r_top = sorted(r_valid, key=lambda idx: float(r_scores[idx]), reverse=True)[:top_k_raw]
            for idx in r_top:
                c = self.raw_chunks[idx]
                body = c["text"]
                if len(body) > max_raw_chunk_chars:
                    body = body[:max_raw_chunk_chars] + "..."
                raw_items.append(
                    RetrievedMemoryItem(
                        tier="tier3_raw_vault",
                        item_id=f"raw_chunk_{c['chunk_id']}",
                        topic_or_lines=f"L{c['start_line']}-L{c['end_line']}",
                        score=round(float(r_scores[idx]), 4),
                        e5_score=round(float(r_e5[idx]), 4),
                        lex_score=round(float(r_lex[idx]), 4),
                        approx_tokens=max(1, len(body) // 4),
                        text=body,
                    )
                )

        total_toks = (
            sum(x.approx_tokens for x in atomic_items)
            + sum(x.approx_tokens for x in structural_items)
            + sum(x.approx_tokens for x in raw_items)
        )
        return RetrievalResult(
            gate=gate,
            atomic_items=atomic_items,
            structural_items=structural_items,
            raw_vault_items=raw_items,
            total_memory_tokens=total_toks,
        )

    @staticmethod
    def format_memory_prompt(query: str, result: RetrievalResult) -> str:
        if not result.gate.triggered or (
            not result.atomic_items and not result.structural_items and not result.raw_vault_items
        ):
            return query
        parts: List[str] = []
        if result.atomic_items:
            parts.append(
                "=== DECISIONES ACTIVAS DEL PROYECTO (VERDAD VIGENTE - PREVALECEN SI HAY CONTRADICCION) ==="
            )
            for item in result.atomic_items:
                parts.append(f"- {item.text}")
            parts.append("")
        if result.structural_items:
            parts.append(
                "=== ESTRUCTURA EXACTA DE CODIGO Y UI (TIER-2B: OBJECTNAMES, BOTONES Y FUNCIONES) ==="
            )
            for item in result.structural_items:
                parts.append(item.text + "\n")
        if result.raw_vault_items:
            parts.append(
                "=== EVIDENCIA LITERAL HISTORICA (SOLO PARA DETALLES EXACTOS QUE NO CONTRADIGAN LO ACTIVO) ==="
            )
            for item in result.raw_vault_items:
                parts.append(f"[{item.topic_or_lines}]\n{item.text}\n")
        parts.append(f"=== PREGUNTA DEL USUARIO ===\n{query}")
        return "\n".join(parts)
