# ADR-003: Latent Residual Uncertainty Probe (`q_hat`) and Adaptive Tier-2A -> Tier-3 Entropy Escalation

- **Status:** Empirically Validated and Integrated (opt-in, backward-compatible)
- **Date:** 2026-12-02
- **Models Evaluated (RTX 3090 24 GB VRAM):** `Inkling-2-Mini-Uncensored-AD-IQ4_XS` (L5), `Qwen3.8-27B-Uncensored-EXL3-4bpw` (L14), `Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0-noPLE` + PLE (HC4 L14 `hc_combine-14`)
- **Artifacts:**
  - `benchmarks/hybrid_memory/exp_uncertainty_probe.py`
  - `benchmarks/hybrid_memory/exp_uncertainty_adversarial.py`
  - `experiments/results/adr003_uncertainty_probe/report_{inkling,qwen38,gyro}.json`
  - `experiments/results/adr003_uncertainty_probe/report_adversarial_phrasing.json`
  - `experiments/results/adr003_uncertainty_probe/probes/uncertainty_probe_{inkling,qwen38,gyro}.json` (calibrated on balanced 90-query set: Inkling `thr=0.5201`, Qwen3.8 `thr=0.5486`, Gyro `thr=0.5293`)

## 1. Context & Problem Statement

In ADR-002, the native C++ Stage-1 gate (`W_q + null_logit` via `POST /qml/gate`) proved effective as a zero-token binary gate on clearly separated queries. However, two real-world failure modes remained:

1. **Vague private queries & domain-adjacent general queries (Stage-1):**
   - Private project questions containing zero entity/file names (e.g. "Which port did we end up configuring on our local server?") cannot be caught by entity gates and can under-trigger similarity-only gates.
   - Conversely, general CS/ML questions sharing vocabulary with a software cartridge (e.g. CAP theorem, ML overfitting, TCP/UDP, DNS) can collide with memory slots and produce `1 - null_prob -> 1.0`, collapsing `TPR@0FPR` to `0.0000`.
2. **Static Tier-3 raw-vault injection cost (Stage-2 -> Stage-3):**
   - Always injecting Tier-3 verbatim chunks alongside Tier-2A atomic decisions nearly doubles injected memory tokens (`767 -> 1,401` tokens on average) even when Tier-2A alone already resolves model uncertainty, and can add distractor noise on smaller models.

We investigated two complementary epistemic uncertainty signals:
- **Residual Uncertainty Probe on `q_hat`:** A lightweight 768-dim linear probe (`w_unc @ q_hat + b_unc`, `< 0.01 ms`, zero extra forward pass) operating directly on the projected residual vector already returned by `/qml/gate`.
- **Opening-Token Predictive Entropy (`logprobs`):** Pre-sampling Shannon entropy `H(p)` over the opening content tokens (filtering structural/reasoning control tokens such as `<|message_model|>`, `<|content_thinking|>`, `<think>`, `<|channel>`).

Note on `llamAmpere-Ultra` hook fix: during Gyro-Coder evaluation, `tools/server/server-qml.h` was updated so `num_branches > 1` targets `hc_combine-<layer>` (with fallback to `hc_out-<layer>` and F32/F16 capture), matching `qwen4exp`'s graph tensor naming (`hc_combine-14`).

## 2. Empirical Results

### 2.1 Three-Bucket Uncertainty Benchmark (60 queries: 20 general / 20 private_named / 20 private_vague)

| Model | Signal | All AUROC | Named AUROC | Vague AUROC | Vague TPR@0FPR | Median Latency |
|---|---|---:|---:|---:|---:|---:|
| **Inkling 2 Mini** (L5) | `1_native_gate_(1-null_prob)` | 0.9319 | 0.9712 | 0.8925 | 0.5000 | 104.5 ms |
| | `2_first_content_entropy` | 0.7688 | 0.5475 | 0.9900 | 0.8000 | 385.3 ms |
| | `3_mean_tok_entropy` | 0.8462 | 0.8050 | 0.8875 | 0.6500 | 385.3 ms |
| | `4_max_tok_entropy` | 0.8962 | 0.8550 | 0.9375 | 0.5500 | 385.3 ms |
| | **`6_residual_probe_oof`** | **0.9575** | **0.9575** | **0.9575** | **0.7000** | **104.5 ms (+0.01 ms)** |
| | `7_combined_oof` | 0.9775 | 0.9700 | 0.9850 | 0.9500 | 489.8 ms |
| **Qwen3.8-27B** (L14) | `1_native_gate_(1-null_prob)` | 0.8106 | 0.7238 | 0.8975 | 0.0000 | 96.6 ms |
| | `2_first_content_entropy` | 0.8825 | 0.8875 | 0.8775 | 0.2500 | 771.3 ms |
| | `3_mean_tok_entropy` | 0.9431 | 0.9300 | 0.9563 | 0.7000 | 771.3 ms |
| | `5_mean_(1-p1)` | 0.9387 | 0.9225 | 0.9550 | 0.7500 | 771.3 ms |
| | **`6_residual_probe_oof`** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **96.6 ms (+0.01 ms)** |
| | `7_combined_oof` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 867.9 ms |
| **Gyro-Coder MoE** (HC4 L14) | `1_native_gate_(1-null_prob)` | 0.9056 | 0.9387 | 0.8725 | 0.0000 | 433.8 ms |
| | `2_first_content_entropy` | 0.9075 | 0.8725 | 0.9425 | 0.5500 | 1299.5 ms |
| | `3_mean_tok_entropy` | 0.6675 | 0.6250 | 0.7100 | 0.1500 | 1299.5 ms |
| | `4_max_tok_entropy` | 0.7362 | 0.7200 | 0.7525 | 0.0500 | 1299.5 ms |
| | **`6_residual_probe_oof`** | **0.9775** | **0.9800** | **0.9750** | **0.8000** | **433.8 ms (+0.01 ms)** |
| | `7_combined_oof` | 0.9712 | 0.9725 | 0.9700 | 0.7500 | 1733.2 ms |

### 2.2 Adversarial Phrasing-Inversion Validation (Anti-Leakage Control)

To verify that `w_unc` on `q_hat` captures genuine epistemic uncertainty rather than pronoun/style shortcuts, we created 30 unseen adversarial queries with inverted phrasing:
- 15 `adv_general_first_person` (label=0): textbook CS/ML facts written in first-person project style ("En nuestro servidor HTTP local...", "En el proyecto que construimos...").
- 15 `adv_private_neutral` (label=1): private project facts written in impersonal textbook style (zero first-person pronouns).

A ridge probe trained strictly on the original 60 queries transferred zero-shot to the 30 phrasing-inverted queries as follows:

| Model | Zero-Shot Orig60 -> Adv30 (`Native Gate`) | **Zero-Shot Orig60 -> Adv30 (`q_hat` Probe)** | Balanced 90 OOF (`All90` / `Adv30` / `Vague vs Gen-1stPerson`) |
|---|---:|---:|---|
| **Inkling 2 Mini** | AUROC 0.8622 (TPR@0FPR 0.4667) | **AUROC 0.9200 (TPR@0FPR 0.7333)** | 0.9574 / 0.9689 / 0.9467 |
| **Qwen3.8-27B** | AUROC 0.7178 (TPR@0FPR 0.2000) | **AUROC 1.0000 (TPR@0FPR 1.0000)** | 0.9979 / 0.9956 / 1.0000 |
| **Gyro-Coder MoE** | AUROC 0.8933 (TPR@0FPR 0.6000) | **AUROC 0.9511 (TPR@0FPR 0.8000)** | 0.9771 / 0.9689 / 0.9867 |

This confirms that the projected residual `q_hat` encodes a strong, phrasing-invariant epistemic uncertainty direction across dense, small thinking, and MoE HC4 architectures.

### 2.3 Adaptive Tier-2A -> Tier-3 Escalation (10 real project queries)

Average injected tokens: Tier-2A = `767` tokens vs Tier-2A+3 = `1,401` tokens (`+634` tokens).

| Model | Mean Entropy (`No-Mem -> Tier-2A -> Tier-2A+3`) | Peak Entropy (`No-Mem -> Tier-2A -> Tier-2A+3`) | `2A < No-Mem` | `2A+3 < 2A` |
|---|---|---|---:|---:|
| **Inkling 2 Mini** | `0.4111 -> 0.2853 (-30.6%) -> 0.2906` | `1.5079 -> 1.2460 -> 1.2488` | 6/10 | 2/10 |
| **Qwen3.8-27B** | `0.6828 -> 0.3810 (-44.2%) -> 0.3251 (-52.4%)` | `1.9675 -> 1.3666 -> 1.2486` | 8/10 | 5/10 |
| **Gyro-Coder MoE** | `1.1080 -> 0.6497 (-41.4%) -> 0.5143 (-53.6%)` | `2.3556 -> 2.1379 -> 1.9511` | 9/10 | 8/10 |

Per-query breakdown shows clear selective value:
- Queries already resolved by Tier-2A (e.g. `q02_qlora_hyperparams`: Inkling `0.851 -> 0.142`, Qwen3.8 `0.398 -> 0.348`) gain nothing from Tier-3 and save ~634 tokens by stopping at Tier-2A.
- Queries left uncertain after Tier-2A experience sharp entropy drops once Tier-3 verbatim evidence is added (e.g. `q01_colab_disk_upgrade`: Inkling `0.710 -> 0.328` [-53.8%], Qwen3.8 `0.797 -> 0.231` [-71.0%]; `q04_disk_cleanup_sequence`: Qwen3.8 `0.619 -> 0.484` [-21.8%], Gyro `1.231 -> 0.876` [-28.8%]).

## 3. Adopted Production Decisions

1. **Stage-1 Gate Enhancement (`memory/retrieval/uncertainty_probe.py` + `NativeQmlGateClient` + `MemoryEngine`):**
   - Do **not** use 16-token `logprobs` as a Stage-1 pre-pass (3x-8x slower and inconsistent on MoE/thinking models).
   - Provide an opt-in, zero-extra-pass `ResidualUncertaintyProbe` (768-dim JSON artifact, `< 0.01 ms`) attached to `NativeQmlGateClient` / `MemoryEngine` (`--uncertainty-probe` in `memory_proxy_server.py`).
   - When attached, `NativeQmlGateClient.probe_query()` scores `q_hat` directly and computes `effective_null_prob` (configurable blend via `uncertainty_probe_weight`, default `1.0` when explicitly attached), while preserving raw `null_prob` for telemetry and full backward compatibility when no probe is attached.
2. **Adaptive Stage-2 -> Stage-3 Escalator (`TokenEntropyMonitor` + `tools/memory_proxy_server.py`):**
   - Expose opt-in `--adaptive-tier3-threshold <float>` (default `0.0` = disabled) and `--adaptive-tier3-window <int>` (default `12` opening content tokens).
   - When enabled on a triggered turn:
     1. First pass retrieves **Tier-2A + Tier-2B only (`top_k_primary_raw=0`)** and requests upstream `logprobs=True, top_logprobs=20`.
     2. `TokenEntropyMonitor` evaluates opening content-token entropy (skipping `<|...|>` / `<think>` / whitespace tokens). For SSE streaming, only the first `K` content chunks are buffered before headers are sent.
     3. If `mean_entropy <= threshold`, the Tier-2A response streams/returns immediately at **zero extra forward-pass cost**, saving ~634 tokens.
     4. If `mean_entropy > threshold`, the proxy transparently aborts the Tier-2A stream (before any bytes reach the client), retrieves **Tier-2A + Tier-3 (`top_k_primary_raw=2`)**, and returns/streams the escalated answer with `X-QML-Tier3-Escalated: true` and `qml_memory.tier3_escalated = true`.
   - Recommended starting thresholds when enabling adaptive Tier-3: `~0.40` (Inkling), `~0.50` (Qwen3.8-27B), `~0.75` (Gyro-Coder MoE).
