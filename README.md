# Latent-Memory-Lab

**Model-Agnostic, Multi-Tier Neural + Hybrid Long-Term Memory Engine for Local LLMs (`llama.cpp` / `llamAmpere-Ultra`), validated end-to-end on a single RTX 3090 (24 GB VRAM).**

Latent-Memory-Lab (formerly `Qwen-Memory-Lab`) is an open research and engineering repository that investigates how local quantized GGUF models — across Dense (Qwen3.8-27B), MoE Hyper-Connections (Gyro-Coder), and Hybrid/Recurrent (Inkling 2 Mini) architectures — can maintain months or years of persistent project and conversation memory without blowing up KV cache VRAM, suffering from context rot, or losing exact technical details during harness compaction. Validated production modules graduate cleanly into **UNME (Universal Neural Memory Engine)** via a standalone SDK exporter (`dist/unme_memory_sdk/`).

---

## Key Empirical Findings (No Hype, Measured on RTX 3090)

Before designing the final architecture, we tested pure latent-space injection directly against hybrid latent-gated retrieval and epistemic uncertainty probing on frozen quantized GGUF models ([ADR-001](docs/experiments/ADR-001-latent-routing-vs-single-vector-injection.md), [ADR-002](docs/experiments/ADR-002-autonomous-long-doc-ingestion-and-3-stage-routing.md), [ADR-003](docs/experiments/ADR-003-uncertainty-probe-and-adaptive-escalation.md)):

1. **Pure single-vector latent injection fails on exact recall (`2.3%`):**
   - Adding a single projected vector `delta_h` directly into an intermediate residual layer (`L5` or `L16`) consumes `0` tokens and `0` KV cache, and runs cleanly on GPU, **but a single 768-dim vector cannot carry exact identifiers** (port numbers, file paths, symbol names, error codes). On live GGUF evaluation it recovered only `~2.3%` of oracle NLL.
2. **Latent routing + targeted retrieval recovers `93%–101%` of oracle accuracy:**
   - Using a tiny trained per-model routing adapter (`.qmlw`, **7–15 MB**, mapping the model's own intermediate hidden state `h_L` into a shared 768-dim canonical `multilingual-e5-base` space via `W_q` + calibrated `null_logit`) as a **zero-token Stage-1 gate** cleanly separates memory-requiring queries from general CS questions (`0/6` false triggers -> `0` tokens injected on normal prompts), while delivering exact facts with `~300–1,200` tokens (~58x token compression vs raw history).
3. **One shared cartridge works across completely different model architectures:**
   - Because all cartridges live in a model-agnostic 768-dim fp16 vector space, the **exact same memory cartridge** works seamlessly across:
     - **Qwen3.8-27B Dense** (layer 14, `d_model=5120`, 15.7 MB `.qmlw`)
     - **Gyro-Coder MoE** (4-branch Hyper-Connections layer 14 `hc_combine-14`, `d_model=2560`, 7.9 MB `.qmlw`)
     - **Inkling 2 Mini** (hybrid/recurrent layer 5, `d_model=2304`, 7.1 MB `.qmlw`)
4. **CUDA-Graph-safe dynamic C++ hook (`0%` `tok/s` penalty):**
   - In `llamAmpere-Ultra`, `llama_set_eval_callback()` attaches `cb_eval` **only** during the single `/qml/gate` forward pass (`~97-134 ms` on RTX 3090) and detaches it immediately afterward, keeping CUDA Graphs (`GGML_CUDA_GRAPH_OPT=1`) 100% active during normal token generation (`99.7 tok/s` before gate -> `100.7 tok/s` after gate).
5. **Zero-extra-pass epistemic uncertainty probe (`q_hat`) + adaptive Tier-3 escalation ([ADR-003](docs/experiments/ADR-003-uncertainty-probe-and-adaptive-escalation.md)):**
   - A 768-dim linear probe (`ResidualUncertaintyProbe`, `< 0.01 ms` on the `q_hat` vector already returned by `/qml/gate`) cleanly separates pretraining facts from vague private questions with zero entity names: **`0.9575` (Inkling), `1.0000` (Qwen3.8-27B), `0.9775` (Gyro-Coder)** OOF AUROC — and transfers **zero-shot (`0.9200 / 1.0000 / 0.9511` AUROC)** to unseen phrasing-inverted adversarial queries (first-person general CS vs impersonal private facts).
   - For Stage-2 -> Stage-3, `TokenEntropyMonitor` inspects opening content-token entropy (filtering `<|message_model|>`, `<|content_thinking|>`, `<think>`, `<|channel>`) via head-buffered SSE/non-SSE streaming: queries resolved by Tier-2A stop immediately (saving ~400-634 raw tokens), while uncertain openings (`H > threshold`) escalate seamlessly to Tier-2A+3 before a single token reaches the client.

---

## Architecture Overview

```text
[Client / Paseo / OpenAI App]
            |
            |  Single URL (e.g. http://127.0.0.1:8080/v1)
            v
+-----------------------------------------------------------------------+
|  Memory Proxy Server (tools/memory_proxy_server.py)                   |
|                                                                       |
|  1. Past-Chat Backfill & Tool-Call Capture (LiveSessionWriter)        |
|     - Absorbs unseen prior turns from already-started chats (SHA-1    |
|       dedup in seen_turn_hashes.json), folds tool_calls & tool output |
|     - Optional --rolling-window K (keeps system + last K user turns)  |
|                                                                       |
|  2. Stage-1 Gate (Zero-Token Abstention)                              |
|     - Calls native C++ POST /qml/gate on llama-server (if loaded)     |
|     - Combined with Dual Gate (cartridge entity vocabulary + E5 sim)  |
|     - Abstains with 0 injected tokens on general non-memory questions |
|                                                                       |
|  3. Stage-2/3 Multi-Tier Retrieval + Multi-Topic RRF                  |
|     - Tier-2A: Contradiction-resolved Atomic Decisions (+PIN bonus)   |
|     - Tier-2B: Deterministic .py / .ui / .md Code Index (+0.55 exact) |
|     - Tier-3 : Verbatim Raw Vault (exact lines/quotes fallback)       |
|     - Multi-clause query decomposition + Reciprocal Rank Fusion (RRF) |
|                                                                       |
|  4. Background Consolidation & Auto-Watchers                          |
|     - Idle-aware flush every N turns / tokens, on compaction, Ctrl+C  |
|     - Tier-2B WorkspaceWatcher auto-reindexes modified .py/.ui/.md    |
+-----------------------------------------------------------------------+
            |
            |  Internal port (e.g. 127.0.0.1:18080)
            v
+-----------------------------------------------------------------------+
|  llama-server.exe (llamAmpere-Ultra C++ Engine on RTX 3090)           |
|  - --qml-weights <adapter.qmlw>  (GET /qml/status, POST /qml/gate)    |
|  - Dynamic llama_set_eval_callback() -> 100% CUDA Graph speed         |
|  - Native KV/recurrent state restore (13.3-38.0 ms)                   |
+-----------------------------------------------------------------------+
```

### Three Memory Tiers per Cartridge (Unified under `manifest.json` v1)

| Tier | Files in Cartridge | Role | Growth Behavior |
|---|---|---|---|
| **Tier-2A (Atomic Decisions)** | `atomic_decisions_meta.json`, `atomic_memory_bank.npz`, `ledger_full.json`, `tier1_living_state.txt` | Contradiction-resolved living truth (`ADD`, `SUPERSEDE`, `APPEND_DETAIL`, `PIN`, reversible `forget`) | Nearly flat (~0.5–1.5 MB/year; superseded items move to audit history) |
| **Tier-2B (Code & UI Structure)** | `structural_items_meta.json`, `structural_memory_bank.npz` | Deterministic AST/XML/Markdown index of classes, functions, signals, Qt `objectName`s, ADRs (`WorkspaceWatcher` keeps fresh) | Fixed by codebase size (~1–2 MB for 500+ files; does not grow over time) |
| **Tier-3 (Raw Vault)** | `raw_vault_chunks.jsonl`, `raw_vault_vectors.npz` | Lossless verbatim archive of every ingested document and live chat turn | Linear (~8–10 MB per 1,000,000 tokens in compressed fp16) |

---

## Verified Benchmarks (RTX 3090 24 GB)

| Metric | Result | Reference |
|---|---|---|
| **50-Question Deep Spanish Audit (112k-token real history)** | `97.7%` (43/44) activation, **`0.0%` (0/6) false triggers**, `77.9%` (102/131) exact fact recall (`100%` on module/audit blocks), **58x token compression** | [ADR-002](docs/experiments/ADR-002-autonomous-long-doc-ingestion-and-3-stage-routing.md) |
| **Multi-Topic RRF Synthesis Lift (`H_multi_window_synthesis`)** | Retrieval fact coverage lifted `66.7% -> 75.0%` (`q44: 3/4 -> 4/4`) at identical token budget and `0/6` false triggers | `three_stage_retriever.py` |
| **1-Year Real History Disk Footprint (384,309 tokens + 577 code/UI files)** | **`8.71 MB` total on disk** (`1.39 MB` Tier-2A + `1.89 MB` Tier-2B + `3.07 MB` Tier-3) vs `~24.6 GB` raw KV cache | `experiments/results/cartridges_registry.json` |
| **Native C++ `/qml/gate` Latency + CUDA Graph Speed** | Warm GPU capture `99–134 ms`; Inkling 2 Mini generation `99.7 tok/s` before gate -> **`100.7 tok/s` after gate** (`0%` slowdown) | `tools/server/server-qml.h` |
| **Native KV/Recurrent State Restore (`llama_state_seq_set_data`)** | `13.3 ms` (Inkling 2 Mini), `28.1 ms` (Gyro-Coder MoE), `38.0 ms` (Qwen3.8-27B) | `tools/qml-eval/qml-eval.cpp` |
| **Fast Low-VRAM Consolidator (`Inkling-2-Mini IQ4_XS`, ~2.8 GB VRAM)** | Mean **`7.08 s`** per window (**`2.93x` faster** than Qwen3.8-27B's `20.75 s`), `3/3` valid JSON, `6/6` exact facts | `benchmarks/hybrid_memory/benchmark_inkling_consolidator.py` |
| **ADR-003 Residual Uncertainty Probe (`q_hat`, zero extra pass)** | 60-query OOF AUROC: **`0.9575`** (Inkling), **`1.0000`** (Qwen3.8), **`0.9775`** (Gyro-Coder); Zero-shot phrasing-inverted Adv30 AUROC: **`0.9200 / 1.0000 / 0.9511`** | [ADR-003](docs/experiments/ADR-003-uncertainty-probe-and-adaptive-escalation.md) |
| **ADR-003 Adaptive Tier-2A -> Tier-3 Escalation (Live E2E Qwen3.8)** | General 1st-person abstains (`0` tok, `p_unc=0.09`); clear query stops at Tier-2A (`H=0.12`, `668` tok); ambiguous query escalates (`H=0.82 > 0.50`, `610 -> 1010` tok) in both non-stream & head-buffered SSE | `verify_adr003_live_proxy.py` |
| **Automated Unit & HTTP Integration Suite** | **60/60 `pytest` passing** | `tests/` |

---

## Multi-Project Isolation, General Chats & Per-Conversation Scoping

- **Strict Read/Write Isolation (`MultiProjectMemoryHub`):**
  - Only the active `primary_project` is writable.
  - Referenced projects (`linked_readonly`, explicit `model@proj+ref` or `model@proj+all`, and on-demand natural-language mentions like *"check how we solved X in project Y"*) are mounted strictly **read-only** and tagged with provenance (`[PROYECTO ACTIVO]` vs `[REFERENCIA SOLO-LECTURA]`).
  - Reusable patterns can be promoted cleanly into `_global_patterns` via `POST /memory/promote`.
- **Non-Project / General Conversations:**
  - Dedicated `general` cartridge isolated from code projects (`-Project general` or `model: "local@general"`).
  - Ad-hoc isolated per-chat cartridges auto-created on demand via `model: "local@chat_<topic>"` (e.g. `local@chat_finance`).
  - Optional per-conversation tagging inside any cartridge via `X-QML-Conversation` (or `conversation_id` body field) and `X-QML-Conversation-Scope`:
    - `all`: search entire cartridge.
    - `boost`: search entire cartridge with `+0.08` priority for the current conversation.
    - `only`: strictly isolate Tier-2A and Tier-3 retrieval to that conversation.

---

## Quick Start

### Option 1: Unified 1-Command / 1-URL Launch (`llamAmpere-Ultra` PowerShell Scripts)

Keep your existing client URL (`8080`, `8085`, or `18000`) unchanged — the launcher runs `llama-server.exe` on an internal port and exposes the Memory Proxy on your normal port, with automatic `Ctrl+C` flush before GPU shutdown:

```powershell
# Default: full history + native C++ gate + auto-save + past-chat backfill + Tier-2B watcher
.\run-atx-swift-27b.ps1                                # http://127.0.0.1:8080/v1 (project: unme)
.\run-gyro-coder.ps1 -Project unme                     # http://127.0.0.1:8085/v1
.\run-inkling-abliterated-385k.ps1 -Project general    # http://127.0.0.1:18000/v1

# Experimental Rolling Window mode (keep [system] + long-term memory + last 6 turns only)
.\run-atx-swift-27b.ps1 -RollingWindow 6

# Optional ADR-003 epistemic probe + adaptive Tier-2A -> Tier-3 escalation
.\run-atx-swift-27b.ps1 -UseUncertaintyProbe -AdaptiveTier3Threshold 0.50

# Raw llama-server without memory proxy
.\run-atx-swift-27b.ps1 -NoMemory
```

### Option 2: Direct Proxy + `llama-server.exe`

```powershell
# Terminal 1: llama-server with native Stage-1 latent gate (pre-trained adapters included in adapters/)
llama-server.exe -m <model.gguf> -ngl 99 -c 8192 --port 8080 --qml-weights adapters/qwen38-27b-l14-l16-v2-null.qmlw

# Terminal 2: OpenAI-compatible Memory Proxy (+ optional ADR-003 probe & adaptive Tier-3)
python tools/memory_proxy_server.py `
  --registry experiments/results/cartridges_registry.json `
  --upstream http://127.0.0.1:8080 `
  --port 8088 `
  --default-project unme `
  --uncertainty-probe adapters/probes/uncertainty_probe_qwen38.json `
  --adaptive-tier3-threshold 0.50 `
  --rolling-window 0
```

### Option 3: Python Production Facade (`MemoryEngine`)

```python
from memory.engine import MemoryEngine

engine = MemoryEngine(
    registry_path="experiments/results/cartridges_registry.json",
    default_project="unme",
    upstream_url="http://127.0.0.1:8080",
    autosave=True,
    use_native_gate=True,
)

# Query (Native C++ Gate + Dual Gate + Multi-Topic RRF)
res = engine.query("What isolation rules apply across project cartridges?")
if res.triggered:
    print(res.formatted_prompt)

# Record turns & flush (Tier-3 Raw Vault + Tier-2A consolidation + manifest.json)
engine.record_turn("We switched cache to Valkey 8 on port 6380.", "Confirmed.")
engine.flush(sync=True)

# Atomic CRUD with PINNED protection
engine.remember(topic="security", summary="JWT uses EdDSA", decision_id="auth_jwt", pinned=True)
engine.pin("auth_jwt", pinned=False)
engine.forget("auth_jwt", reason="superseded")
```

---

## REST Management Endpoints (Memory Proxy)

All non-memory `llama-server` endpoints (`/v1/models`, `/props`, `/slots`, `/tokenize`, `/vmm/*`, `/qml/*`, `/v1/completions`, `/v1/embeddings`, etc.) are transparently proxied to upstream.

| Method & Endpoint | Description |
|---|---|
| `GET /health` | Server health, active project, `autosave_enabled`, `native_qml_gate`, `rolling_window_turns` |
| `GET /memory/projects` | List all registered cartridges and metadata |
| `POST /memory/projects` | Create/register a new project or `chat_<name>` cartridge |
| `GET /memory/inspect` | Inspect active decisions (filters: `project`, `topic`, `query`, `conversation_id`, `pinned_only`, `include_history`) |
| `GET /memory/buffer` | Inspect live un-flushed turn buffer and last flush stats |
| `POST /memory/search` | Dry-run multi-project retrieval (supports `conversation_id`, `conversation_scope`, `extra_readonly`) |
| `POST /memory/flush` | Pre-compaction / manual flush (`{"project": "unme", "sync": true}`) |
| `POST /memory/remember` | Explicitly add a decision (supports `pinned`, `conversation_id`) |
| `POST /memory/pin` | Pin or unpin a decision (`PINNED` blocks `forget`/`supersede` with `HTTP 403`) |
| `POST /memory/supersede` | Replace an active decision while preserving audit history |
| `POST /memory/forget` | Reversible controlled forgetting (respects `PINNED` unless `force: true`) |
| `POST /memory/promote` | Promote a verified decision to `_global_patterns` |
| `GET /memory/watcher` / `POST /memory/watch` | Inspect or register workspace paths for automatic Tier-2B `.py`/`.ui`/`.md` re-indexing |

---

## Repository Structure & SDK Export

```text
Latent-Memory-Lab/
|-- adapters/                        # Pre-trained .qmlw Stage-1 adapters & ADR-003 probes JSON
|-- memory/
|   |-- engine.py                    # Unified MemoryEngine production facade
|   |-- manifest.py                  # Versioned cartridge manifest.json (schema v1)
|   |-- ingestion/
|   |   |-- auto_ingestor.py         # Autonomous 2-stage ingestion (Raw Vault + windowed consolidation)
|   |   |-- live_session_writer.py   # Live auto-save, past-chat backfill, tool_calls capture, dedup
|   |   |-- structural_indexer.py    # Deterministic .py / .ui / .md Tier-2B indexer
|   |   `-- workspace_watcher.py     # Automatic background Tier-2B file watcher
|   `-- retrieval/
|       |-- three_stage_retriever.py # Dual Gate, Tier-2A/2B/3 ranking, Multi-Topic RRF
|       |-- multi_project_router.py  # Strict isolation + read-only cross-project hub
|       |-- cartridge_editor.py      # Atomic CRUD + PINNED protection + reversible history
|       |-- native_gate_client.py    # Client for llamAmpere-Ultra C++ /qml/gate
|       `-- uncertainty_probe.py     # ADR-003 768-dim q_hat probe & TokenEntropyMonitor
|-- tools/
|   |-- memory_proxy_server.py       # OpenAI-compatible SSE/non-SSE transparent proxy (+ adaptive Tier-3)
|   |-- query_memory_cli.py          # Interactive / single-shot CLI
|   `-- export_unme_memory_sdk.py    # Clean 28-file runtime exporter -> dist/unme_memory_sdk/
|-- training/                        # Hybrid dataset builder & .qmlw Stage-1 router training
|-- benchmarks/hybrid_memory/        # Live RTX 3090 verification & benchmark suites
|-- tests/                           # 60 automated unit & HTTP integration tests
`-- docs/
    |-- ROADMAP_MEMORY_ENGINE.md     # 5/5 completed roadmap milestones + ADR-003
    `-- experiments/                 # ADR-001, ADR-002 & ADR-003 empirical reports
```

Export the clean, benchmark-free runtime SDK for external integration (e.g. `UNME`):

```powershell
python tools/export_unme_memory_sdk.py
pytest -q
```

---

## Documentation Index

- [CHANGELOG.md](CHANGELOG.md) — Full v1.0.0 changelog
- [docs/ROADMAP_MEMORY_ENGINE.md](docs/ROADMAP_MEMORY_ENGINE.md) — Completed engineering roadmap
- [docs/experiments/ADR-001-latent-routing-vs-single-vector-injection.md](docs/experiments/ADR-001-latent-routing-vs-single-vector-injection.md) — Latent routing vs single-vector injection analysis
- [docs/experiments/ADR-002-autonomous-long-doc-ingestion-and-3-stage-routing.md](docs/experiments/ADR-002-autonomous-long-doc-ingestion-and-3-stage-routing.md) — 3-stage retrieval & 50-question audit
- [docs/experiments/ADR-003-uncertainty-probe-and-adaptive-escalation.md](docs/experiments/ADR-003-uncertainty-probe-and-adaptive-escalation.md) — Residual `q_hat` uncertainty probe, adversarial phrasing validation & adaptive Tier-3 escalation
