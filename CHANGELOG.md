# Changelog (`Qwen-Memory-Lab`)

All notable changes to the neural & multi-tier memory engine in `Qwen-Memory-Lab` are documented here.
Status: Ready to commit manually from `d:\Qwen-Memory-Lab` (NOT committed yet).

---

## [1.0.0] - 2026-12-02

### Added
- **Multi-Architecture Latent Routing & Calibration Pipeline**:
  - Trained & validated `.qmlw` Stage-1 routing adapters (7-15 MB) across Inkling 2 Mini (layer 5), Qwen3.8-27B (layer 14), and Gyro-Coder MoE 4-branch HC (layer 14).
  - Architecture Decision Records: `docs/experiments/ADR-001-latent-routing-vs-single-vector-injection.md`, `docs/experiments/ADR-002-autonomous-long-doc-ingestion-and-3-stage-routing.md`, and `docs/ROADMAP_MEMORY_ENGINE.md` (5/5 roadmap items `[DONE]`).
  - Bridge & evaluation tooling: `runtime/agentionai_fork/llamampere_bridge.py`, `runtime/agentionai_fork/eval_bundle.py`, `training/datasets/builder.py` (with lazy dataset loader imports for standalone SDK use), `training/train_adapter.py`.
- **Autonomous Two-Stage Ingestion & Deterministic Tier-2B Structural Indexing**:
  - `memory/ingestion/auto_ingestor.py`: Step A verbatim Raw Vault (Tier-3) + Step B windowed local-LLM consolidation with bounded compact index (`<=2,200` tokens), malformed-JSON retry, and recursive auto-bisection on `parse_error` / `HTTP 400` (`0` failed windows on 112k-token and 384k-token real histories).
  - `memory/ingestion/structural_indexer.py`: Pruned `os.walk` AST/XML/Markdown indexer for `.py`, `.ui`, and `.md` workspaces with exact-symbol boost.
  - `memory/ingestion/workspace_watcher.py`: Zero-dependency background `WorkspaceWatcher` that monitors registered `workspace_roots` and automatically re-indexes Tier-2B + refreshes `manifest.json` + hot-reloads the retriever on file changes.
- **Three-Stage Retriever, Dual Gate & Multi-Topic RRF**:
  - `memory/retrieval/three_stage_retriever.py`: Dual Gate (`W_q + null_logit` OR cartridge entity match OR E5 similarity `>= 0.830`), Tier-2A atomic decisions with `+0.04` `PINNED` priority, Tier-2B exact-symbol boost (`+0.55`), Tier-3 Raw Vault fallback, and deterministic `decompose_multi_topic_query` + Reciprocal Rank Fusion (`_rrf_fuse_rankings`) lifting `H_multi_window_synthesis` recall from `66.7%` to `75.0%` at constant token budget and `0/6` false triggers.
  - `memory/retrieval/native_gate_client.py`: Zero-dependency HTTP client (`NativeQmlGateClient`) for `llamAmpere-Ultra`'s native `GET /qml/status` and `POST /qml/gate` endpoints.
- **Multi-Project Isolation Hub & Atomic CRUD**:
  - `memory/retrieval/multi_project_router.py`: `MultiProjectMemoryHub` enforcing 1 writable `primary_project` + read-only mounts (`linked_readonly`, `model@proj+ref`, on-demand natural-language mentions, `_global_patterns` promotion), plus `ensure_project(...)` for dedicated `general` and auto-created `chat_<name>` isolated cartridges.
  - `memory/retrieval/cartridge_editor.py`: Thread-safe atomic `.tmp` + `fsync` + `os.replace` CRUD (`inspect`, `remember`, `pin`, `forget` with `PINNED` protection & reversible audit history, `supersede`, `apply_incremental_updates`, `append_raw_vault`), with optional `conversation_id` tagging & filtering (`conversation_scope`: `all` | `boost` | `only`).
- **Live Auto-Save, Past-Chat Backfill, Tool-Call Capture & OpenAI Proxy**:
  - `memory/ingestion/live_session_writer.py`: `LiveSessionWriter` with persistent SHA-1 deduplication (`seen_turn_hashes.json`), automatic past-conversation backfill (`backfill_history`), `tool_calls` + truncated `role="tool"` folding, idle-aware background flush (`is_upstream_busy`), dedicated `--consolidator-url` support, and `flush_all(sync=True)`.
  - `tools/memory_proxy_server.py`: Transparent OpenAI-compatible HTTP proxy (SSE streaming + non-streaming, upstream pass-through for `/props`, `/slots`, `/tokenize`, `/vmm/*`, `/qml/*`, merged `/v1/models`), automatic compaction/reset auto-flush, graceful `Ctrl+C` flush, optional `--rolling-window <K>` (`0` = disabled by default, `>0` trims older turns on complete `user` boundaries while preserving `system` + active tool chains), and full `/memory/*` REST management endpoints.
  - `tools/query_memory_cli.py`: Interactive / single-shot query CLI.
- **Production Packaging for `D:\unme`**:
  - `memory/manifest.py`: Unified versioned cartridge `manifest.json` (schema v1) tracking Tier-2A, Tier-2B, Tier-3, disk footprint, and `.qmlw` metadata.
  - `memory/engine.py`: Single clean `MemoryEngine` production facade.
  - `tools/export_unme_memory_sdk.py`: Clean 27-file runtime SDK packager to `dist/unme_memory_sdk/` (zero lab/benchmark dependencies, verified standalone import outside the repository).
- **Benchmarks & Test Suite**:
  - Live RTX 3090 verification scripts under `benchmarks/hybrid_memory/` (`verify_multi_project_proxy.py`, `verify_live_autosave_crud.py`, `benchmark_inkling_consolidator.py`, `verify_full_stack_proxy.py`).
  - Full automated unit & HTTP integration test suite (`tests/test_*.py`, **55/55 `pytest` passing**).

### Suggested Commit Message
```text
feat(memory): complete production multi-tier memory engine, native gate client, live proxy, and UNME SDK

- Implement 3-stage retriever with Dual Gate, native C++ /qml/gate client, and multi-topic RRF
- Implement atomic CartridgeEditor CRUD (inspect/remember/pin/supersede/forget with PIN protection)
- Implement LiveSessionWriter with past-chat backfill, tool_calls capture, dedup, and idle-aware flush
- Add WorkspaceWatcher for automatic Tier-2B .py/.ui/.md re-indexing
- Upgrade OpenAI memory proxy with transparent pass-through, compaction auto-flush, optional --rolling-window, general/chat_* cartridges, and conversation_id scoping
- Add unified MemoryEngine facade, v1 manifest.json, and standalone dist/unme_memory_sdk exporter (55/55 pytest)
```
