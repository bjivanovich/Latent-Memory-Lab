# Latent-Memory-Lab -> UNME Memory Engine Roadmap

Saved backlog of the 5 remaining engineering tasks to finalize the memory engine before migrating clean production modules to `D:\unme`.

## Current Validated Baseline (60/60 pytest passing - ALL 5/5 ROADMAP TASKS + ADR-003 DONE)
- Multi-architecture latent routing adapters (`.qmlw`, 7-15 MB) validated live on RTX 3090 for Inkling 2 Mini, Qwen3.8-27B, and Gyro-Coder MoE (4-branch HC + `prism.hadamard` fix).
- 100% native KV/recurrent state restore (`llama_state_seq_set_data`): 13.3 ms (Inkling), 28.1 ms (Gyro-Coder), 38.0 ms (Qwen3.8).
- Autonomous two-stage windowed ingestion (`AutoMemoryIngestor`): Step A Raw Vault + Step B bounded compact index (`<=2,200` tokens) + automatic retry and bisection on parse error / HTTP 400.
- Deterministic Tier-2B structural indexer (`structural_indexer.py`) for `.ui`, `.py`, and `.md` files with exact symbol boost.
- Multi-project isolation hub (`MultiProjectMemoryHub`) + OpenAI-compatible streaming HTTP proxy (`tools/memory_proxy_server.py`) supporting `model@project`, `linked_readonly`, on-demand cross-project read-only mounts, and `_global_patterns` promotion.
- Live auto-save (`LiveSessionWriter`), atomic CRUD with `PINNED` protection (`CartridgeEditor`), multi-topic RRF query decomposition (`three_stage_retriever.py`), native C++ `llama-server.exe` `/qml/gate` hook (`server-qml.h`), and clean standalone SDK (`MemoryEngine` + `manifest.json` in `dist/unme_memory_sdk/`), all verified end-to-end on RTX 3090.

## Tasks Status (Priority Order)

1. **[DONE] Live Auto-Save & Pre-Compaction Writeback in Proxy (CRITICAL)**
   - Implemented `memory/ingestion/live_session_writer.py` (`LiveSessionWriter`) and wired SSE streaming + non-streaming turn capture into `tools/memory_proxy_server.py` (with `<think>` stripping and original pre-injection user text capture).
   - Automatic non-blocking background flush every N turns / tokens (default 8 turns or 6,000 tokens) plus explicit pre-compaction endpoint `POST /memory/flush` and `GET /memory/buffer`.
   - Verbatim archival to Tier-3 Raw Vault (`raw_vault_chunks.jsonl` + `.npz`), incremental local-LLM consolidation (`ADD`/`SUPERSEDE`/`APPEND_DETAIL`), and immediate retriever hot-reload (`hub.invalidate_project`).
   - Verified live on RTX 3090 (`benchmarks/hybrid_memory/verify_live_autosave_crud.py`): SSE + non-streaming capture -> `Qwen3.8-27B` flush -> clean 0-history recall in 84.8 ms (197 tokens).

2. **[DONE] Controlled Forgetting, Pinning, and CRUD Endpoints (IMPORTANT)**
   - Implemented thread-safe, crash-resilient atomic `CartridgeEditor` (`memory/retrieval/cartridge_editor.py`) synchronizing `atomic_decisions_meta.json`, `atomic_memory_bank.npz`, `atomic_memory_index.json`, `ledger_full.json`, and `tier1_living_state.txt`.
   - Exposed `GET /memory/inspect`, `POST /memory/forget`, `POST /memory/pin`, `POST /memory/supersede`, and `POST /memory/remember` in `MultiProjectMemoryHub` and `tools/memory_proxy_server.py`.
   - Verified `PINNED` protection (`HTTP 403` without `force=True`, `HTTP 200` after unpin, reversible audit trail in `ledger["forgotten"]`, and `+0.04` retrieval priority bonus for pinned decisions).

3. **[DONE] Multi-Topic Query Decomposition for Cross-Window Synthesis (IMPORTANT)**
   - Implemented deterministic sub-clause decomposition (`decompose_multi_topic_query`, `<0.2 ms`, 0 LLM calls) + Reciprocal Rank Fusion (`_rrf_fuse_rankings` guaranteeing `#1` per sub-topic) in `memory/retrieval/three_stage_retriever.py`.
   - Verified on `step8_deep_50` (`multilingual-e5-base`): lifted Block H (`H_multi_window_synthesis`) retrieval fact coverage from `8/12 (66.7%)` to `9/12 (75.0%)` (with `4/4` on `q44`), zero regressions on `q42`/`q43`, identical token budget, and `0/6` false triggers on negative controls; also verified live 3-topic recall on RTX 3090.

4. **[DONE] Native `llama-server.exe` Hook Integration & Fast Consolidator Validation (OPTIMIZATION)**
   - Ported the `cb_eval` Stage-1 `W_q + null_logit` hook directly into `llamAmpere-Ultra` `llama-server.exe` (`tools/server/server-qml.h`, `--qml-weights`, `--qml-bank`, `GET /qml/status`, `POST /qml/gate`), compiled cleanly in `build-sm86` Release, and wired auto-detection into `memory_proxy_server.py` via `memory/retrieval/native_gate_client.py`.
   - Verified live on RTX 3090 for both Inkling 2 Mini (`99-103 ms` warm capture, `0.0000` positive vs `0.9966` negative `null_prob`) and Qwen3.8-27B (`133.7 ms` warm capture on layer 14, `0` tokens on negative control).
   - Benchmarked Inkling 2 Mini (IQ4_XS, ~2.8 GB VRAM) as fast background Step-B consolidator (`benchmarks/hybrid_memory/benchmark_inkling_consolidator.py`): mean `7.08 s` (`2.93x` faster than Qwen3.8-27B's `20.75 s`), `3/3` valid JSON, `6/6` exact facts extracted.

5. **[DONE] Clean Packaging for `D:\unme` Integration (FINAL HANDOFF)**
   - Implemented unified production facade `memory/engine.py` (`MemoryEngine`) and versioned cartridge manifest `memory/manifest.py` (`manifest.json` schema v1 unifying Tier-2A, Tier-2B, Tier-3, and `.qmlw` pointers).
   - Built standalone SDK packager `tools/export_unme_memory_sdk.py` -> exported clean 26-file runtime bundle to `dist/unme_memory_sdk/` (zero lab/benchmark clutter), upgraded all registered cartridges to v1 `manifest.json`, and verified standalone import outside the repo (`SDK_OK 1 unme 2`). `D:\unme` remains untouched until user requests copy-in.
