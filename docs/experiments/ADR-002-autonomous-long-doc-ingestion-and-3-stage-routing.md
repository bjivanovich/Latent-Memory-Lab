# ADR-002: Autonomous Long-Document Ingestion and 3-Stage Hybrid Routing for UNME

- **Status:** Empirically Validated (RTX 3090 24 GB VRAM, real 407.4 KB / 112,746-token transcript)
- **Date:** 2026-12-01
- **Models Evaluated:** `Qwen3.8-27B-Uncensored-EXL3-4bpw`, `Inkling-2-Mini-Uncensored-AD-IQ4_XS`, `Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0-noPLE` (+ PLE)

## 1. Context

Real user sessions and attached documents routinely exceed 100k-200k tokens (here, a real 407.4 KB conversation transcript measuring **112,746 real Qwen3.8 tokens / 124,379 Inkling tokens**). On a 24 GB VRAM GPU (RTX 3090), neither Gyro-Coder (~1.5 GB free VRAM) nor Qwen3.8-27B (~9 GB free VRAM) can ingest 112k-196k tokens in a single prefill pass without OOM or severe CPU spill, and harness compaction discards earlier decisions.

Crucially, in production (`UNME`), **no external frontier model or human** curates the memory: the memory engine itself must ingest raw documents/chats using the **local model**, resolve chronological contradictions, and expose a single canonical 768-dim cartridge shared across all three local models.

## 2. Autonomous Two-Stage Ingestion Results (`AutoMemoryIngestor`)

Executed 100% autonomously on RTX 3090 using `Qwen3.8-27B-Uncensored-EXL3-4bpw.gguf` via `llama-server` (`-ngl 99 -c 16384`):

- **Step A (Raw Vault, verbatim chunks + `multilingual-e5-base` 768-dim fp16):**
  - 359 verbatim chunks preserved (zero information loss).
  - Baseline E5 Top-5 retrieval over raw chunks (no LLM consolidation):
    - Recall@5: **78.6%** (11/14 benign engineering questions).
    - **Contradiction Stale Pollution Rate: 42.9%** (3/7 contradiction queries retrieved obsolete/superseded chunks alongside or instead of current decisions).
    - Mean retrieved context: **1,664.9 tokens** (up to 4,810 tokens on noisy hits).
- **Step B (Autonomous Windowed Consolidation, 13 sequential 10k-token windows, KV cache cleared between windows):**
  - Wall-clock time: **372.4 s** (~6.2 min total, **28.6 s/window**).
  - Extracted **38 active decisions** + explicit `SUPERSEDED` lineage into **8 Topic Packages** (**7,586 total tokens**, **15.6x compression**; Tier-1 Living State = **5,621 tokens**, **21.05x compression**).
  - Atomic decision bank: **38 crisp decision vectors = 58.4 KB fp16** (mean **154 tokens/decision**, zero E5 512-token truncation).
  - Autonomous survival on unseen benign engineering audit: **13/14 factual exact survival** (caught real chronological updates including Colab High-Disk `112.6 GB -> 235.7 GB`, MCP `8 -> 17 tools`, `iPhone 13 Pro 390x844`, `bf16=True`, `streaming=True`, `opus-4.7-reasoning-cot`, `4048` SQLite device rows; missed 1 fine UI nuance on `captcha_yolo.ui` dynamic population).

## 3. Critical Routing Discovery (Zero-Shot Out-of-Distribution)

Testing the existing zero-shot `W_q + null_logit` adapters (trained only on 1,459 LongMemEval + synthetic samples, NEVER on this document) across all 3 models on the same autonomous cartridge revealed a sharp functional separation:

1. **`W_q + null_logit` excels as a Zero-Token Binary Memory Gate (Stage 1):**
   - **0.0% false triggers** on unrelated general CS questions across **Qwen3.8-27B** (`p_null = 0.9999996`), **Gyro-Coder** (`p_null = 0.999998`), and **Inkling 2 Mini** (8-package pool, `p_null = 0.788`).
   - **78.6%-100.0% positive trigger rate** on real project-specific questions.
2. **A single linear `W_q` matrix trained on 1,459 samples cannot rank unseen domain-specific proper nouns zero-shot:**
   - Pure zero-shot `W_q` slot ranking dropped to **14%-57% Any@3** on unseen proper nouns (`ag_switch_tab`, `webui-75k-mobile`, `opus-4.7-reasoning-cot`, `phonedb.net`).
   - Meanwhile, running `multilingual-e5-base` (`query: <prompt>`) **ONLY when Stage 1 fires** (~8 ms on CPU) over the **38 atomic decisions (58.4 KB)** achieved:
     - **Top-1 = 10/14 (71.4%)**, **Any@3 = 12/14 (85.7%)** (**12/13 = 92.3%** of all decisions that survived ingestion!), injecting only **~250-450 tokens** (**>250x reduction vs 112,746 raw tokens**).
   - Native KV-state restore (`llama_state_seq_set_data`) succeeded **100%** whenever 1 atomic decision was selected (`13.3 ms` / `43.7 MB` on Inkling, `28.1 ms` / `117.4 MB` on Gyro-Coder [8/8], `38.0 ms` / `168.5 MB` on Qwen3.8).

## 4. Adopted Production Architecture for UNME

1. **Stage 0 (Autonomous Engine Ingestion):** Step A instant Raw Vault + Step B incremental windowed consolidation using the local model (1 window = ~28s during live chat before compaction, or full streaming ingest for giant uploaded files). Index **every atomic decision** individually (<512 tokens) with a `parent_topic` pointer to its Tier-2 Topic Package.
2. **Stage 1 (Zero-Token Latent Gate inside `L_q`):** `W_q + null_logit` decides in <0.1 ms with **0 tokens** whether external project memory is needed. General queries stop here (0% overhead, 0% context bloat).
3. **Stage 2 (Triggered Precision Lookup + Native KV Restore):** Executed ONLY when Stage 1 triggers (`p_null < threshold`). Ranks the atomic decision bank via canonical `E5(query)` (plus optional `W_q` fusion), restores precomputed KV/recurrent state when 1 decision/package wins, or injects the minimal 2-3 combined decisions (~300-450 tokens) when multi-decision synthesis is required.
