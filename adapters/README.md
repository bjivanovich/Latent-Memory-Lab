# Pre-Trained Stage-1 Latent Gate Adapters (`.qmlw`) & ADR-003 Uncertainty Probes

Ready-to-use Stage-1 latent routing adapters (768-dim canonical `multilingual-e5-base` target space) and calibrated ADR-003 `ResidualUncertaintyProbe` JSON files validated live on an RTX 3090 (24 GB VRAM).

> Note: These artifacts contain **numerical weights and benchmark metadata only** (zero private chat text or cartridge data). The core memory engine (`tools/memory_proxy_server.py`, `MemoryEngine`, 3-tier cartridges, Dual Gate, and Adaptive Tier-3 escalation) works on **any** LLM even without `.qmlw` adapters.

## Included Files

### Stage-1 `.qmlw` Adapters (`llamAmpere-Ultra --qml-weights`)

| File | Target Model Family | Capture Tensor | `d_model` / Branches | Size | SHA-256 |
|---|---|---|---:|---:|---|
| `qwen38-27b-l14-l16-v2-null.qmlw` | Qwen3.8-27B Dense (4bpw / Q4 / Q5 / Q6 / Q8) | `l_out-14` | `5120` / `1` | 15.00 MB | `c66f6350e0b11c33fcd4733943826b970fef19aa84eb68e0245094dfb583a02e` |
| `gyro-coder-hc4-l14-l16-v1-null.qmlw` | Gyro-Coder MoE HC4 (`qwen4exp`, 256 experts + PLE) | `hc_combine-14` | `2560` / `4` | 7.50 MB | `926ea8cc63e223d67ff2c57cd4f8f445638e33be568b309015411e43dc31d610` |
| `inkling-2-mini-l5-prelude-v3-null.qmlw` | Inkling 2 Mini Hybrid/Recurrent | `l_out-5` | `2304` / `1` | 6.75 MB | `b2f3bb6f5622f86d86667413ade6519707d159cf9f4da74718a7bf9753172913` |

### ADR-003 Calibrated Residual Uncertainty Probes (`--uncertainty-probe`)

Trained on the phrasing-balanced 90-query benchmark (35 general [20 neutral + 15 first-person] vs 55 private [20 named + 20 vague + 15 neutral]) with OOF Youden-J threshold calibration (`< 0.01 ms`, zero extra forward pass on `q_hat`):

| File | Model | Calibrated Threshold | Balanced 90 OOF AUROC | Zero-Shot Adv30 AUROC | SHA-256 |
|---|---|---:|---:|---:|---|
| `probes/uncertainty_probe_qwen38.json` | Qwen3.8-27B | `0.5486` | `0.9979` | `1.0000` | `43f7590e8f74346ce5591a87917c1124c717e3363aaf5a5b7b7922724eb006df` |
| `probes/uncertainty_probe_gyro.json` | Gyro-Coder MoE | `0.5293` | `0.9771` | `0.9511` | `c4cca9b45cb40ac3005784486be6fdfdb6b6c60ba415b76cbfe3810e49038108` |
| `probes/uncertainty_probe_inkling.json` | Inkling 2 Mini | `0.5201` | `0.9574` | `0.9200` | `7ab790227a54d8adea7a74a324533cf5221f1df28ea8a9668412ae77f3e6893d` |

## Cross-Quantization & Variant Compatibility

- **Different GGUF quantizations of the same base model** (e.g., `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `EXL3 4bpw`): directly compatible because the intermediate residual basis (`l_out-14` / `l_out-5`) is determined by the base weights.
- **Finetuned / abliterated derivatives of the same base** (e.g., other Inkling 2 Mini or Qwen3.8-27B finetunes) or **expert-count variants** (e.g., 512-expert `Qwen3.8-Flash-Next` vs 256-expert pruned `Gyro-Coder`): the `.qmlw` loads cleanly as long as `d_model`, layer index, and branch count match; re-running `benchmarks/hybrid_memory/exp_uncertainty_adversarial.py --export-probes` (~20 s) is recommended to verify or recalibrate the 12.8 KB probe threshold.
- **Unrelated model families** (Llama, DeepSeek, Mistral, Gemma): omit `--qml-weights` and `--uncertainty-probe`; `tools/memory_proxy_server.py` automatically falls back to the model-agnostic Dual Gate (E5 + entity vocabulary) and still supports Adaptive Tier-3 escalation via standard OpenAI `logprobs`.

## Quick Usage

```powershell
# Terminal 1: llamAmpere-Ultra llama-server.exe with native C++ Stage-1 hook
llama-server.exe -m <Qwen3.8-27B.gguf> -ngl 99 -c 8192 --port 8080 --qml-weights adapters/qwen38-27b-l14-l16-v2-null.qmlw

# Terminal 2: Transparent Memory Proxy with ADR-003 uncertainty probe + adaptive Tier-3 escalation
python tools/memory_proxy_server.py `
  --registry experiments/results/cartridges_registry.json `
  --upstream http://127.0.0.1:8080 `
  --port 8088 `
  --default-project unme `
  --uncertainty-probe adapters/probes/uncertainty_probe_qwen38.json `
  --adaptive-tier3-threshold 0.50
```
