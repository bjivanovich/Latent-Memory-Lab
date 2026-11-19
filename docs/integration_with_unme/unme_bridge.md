# UNME Bridge and Prior Research Assets

## 1. Local Codebase Integration (D:\unme)

Qwen-Memory-Lab integrates with the verified UNME implementation located at `D:\unme`. The following mature subsystems are imported and reused directly:

- `unme.adapter.adapter.QwenAdapter`: Complete neural adapter with canonical projection (W_q, W_o), cross-attention, and learned gating.
- `unme.calibration.capture`: PyTorch forward and gradient hooks for capturing hidden states (h_inj) and gradient signals (g_inj).
- `unme.training.surrogate_trainer.SurrogateTrainer`: Offline adapter training without maintaining the LLM base in VRAM.
- `unme.runtime.hook_manager.MemoryHookManager`: Zero-stall runtime forward injection in `model.layers[L]`.
- `unme.runtime.prefetcher.MemoryPrefetcher`: Asynchronous NVMe/RAM to VRAM prefetching.
- `unme.canonical.encoder.MultilingualE5BaseEncoder`: 768-dimensional L2-normalized canonical vector representations.

## 2. Incorporating Prior Research Findings

### 2.1. Delta-Mem (Declare Lab, May 2026)
- **Role:** Volatile intra-session working memory.
- **Formulation:** Compact 8x8 low-rank associative matrix updated online:
  $$S_t = S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$$
- **Advantage:** Eliminates NVMe disk I/O latency for immediate multi-turn context before background consolidation.

### 2.2. Titans / MIRAS (Google Research, Dec 2024)
- **Role:** Surprise-guided memory admission and adaptive forgetting.
- **Formulation:** Local gradient magnitude $\|g_{inj}\|$ acts as the novelty signal:
  $$\mathcal{S}_t = \nabla_{\theta} \mathcal{L}(M_t(x_t), y_t)$$
  $$M_t = (1 - \alpha_t) M_{t-1} + \eta_t \mathcal{S}_t$$
- **Advantage:** Prevents storing redundant facts and gives mathematically grounded decay rates.

### 2.3. Zep / Graphiti & Mem0
- **Role:** Bi-temporal knowledge graph (valid time vs. transaction time) and atomic fact conflict resolution.
- **Advantage:** Prevents catastrophic forgetting and resolves contradictions without blind tensor overwriting.
