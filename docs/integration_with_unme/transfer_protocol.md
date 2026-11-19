# Transfer Protocol: Qwen-Memory-Lab to UNME

## 1. Objective

This protocol outlines the exact criteria, artifact structures, and processes required to graduate experimental findings from Qwen-Memory-Lab into the core UNME repository.

## 2. Categorization and Destination Mapping

| Category | Source in Lab | Destination in UNME | Graduation Criteria |
|---|---|---|---|
| Generic Core Logic | `memory/` interfaces and store engines | `unme-core/` | 100% test coverage, model-agnostic, zero Qwen-specific dependencies |
| Retrieval Strategies | `memory/retrieval/` | `unme-retrieval/` (GAR) | Statistically significant performance gain over standard baseline |
| Model Adapters | `models/qwen_*/` and `neural/memory_adapter/` | `unme-compat-qwen/` | Complete configuration schema, metadata tagging, validated checkpoint |
| Trained Weights | `checkpoints/` | Versioned Model Registry | Verified against evaluation benchmark; packaged with manifest |
| Negative Results | `experiments/results/` | `docs/adrs/` and research logs | Documented hypothesis, test methodology, and failure analysis |
| Benchmark Suites | `benchmarks/` | `unme-eval/` | Deterministic seeds, reproducible runner script, standardized metrics |

## 3. Model Adapter Manifest Specification

Trained weights intended for UNME compatibility must include a manifest conforming to the following structure:

```json
{
  "adapter_id": "qwen2.5-7b-layer16-res-v1",
  "base_model": {
    "family": "qwen",
    "architecture": "dense",
    "variant": "7B",
    "revision": "2.5"
  },
  "injection_layer": 16,
  "injection_type": "residual_add",
  "input_dim": 1536,
  "hidden_dim": 3584,
  "checkpoint_file": "adapter_weights.safetensors",
  "metrics": {
    "recall_at_5": 0.88,
    "latency_overhead_ms": 1.45
  }
}
```
