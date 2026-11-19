# Architecture Overview: Qwen-Memory-Lab

## 1. System Mission

Qwen-Memory-Lab is a targeted research repository established to explore, benchmark, and validate neural memory mechanisms on Qwen model families (Dense and Mixture-of-Experts). It serves as an experimental staging ground before migrating mature architectural components into UNME (Universal Neural Memory Engine).

## 2. Architectural Principles

1. Modular Decoupling: Memory persistence, vector indexing, neural capture, and runtime injection are cleanly isolated via abstract interfaces.
2. Direct UNME Alignment: Data structures (e.g. MemoryRecord, MemoryQuery) are mapped to UNME's Universal Memory Representation (UMR) specification to avoid interface divergence.
3. Architecture-Specific Adaptations: Model-specific quirks (e.g. Qwen MoE routing weights, specific activation dimensions) remain inside the `models/` subpackage and are cataloged as specialized compatibility modules.
4. Systematic Benchmarking: Every hypothesis (e.g. intermediate injection vs. prompt-level RAG) must be evaluated on identical test datasets with measured latency and retrieval accuracy.

## 3. Subsystem Breakdown

### 3.1 Memory Tier (`memory/`)
- Store: Persistent and in-memory key-value stores holding serialized memory records.
- Indexing: Vector representations, lexical scoring (BM25), and hybrid indices.
- Retrieval: Query execution and multi-stage re-ranking.

### 3.2 Neural Tier (`neural/`)
- Activation Capture: PyTorch forward hook harnesses to intercept layer representations without full fine-tuning.
- Memory Adapter: Multi-layer perceptrons or cross-attention projections mapping memory embeddings into model hidden dimensions.
- Injection: Residual stream additive modifications ($h_l \leftarrow h_l + \alpha \cdot \text{adapter}(m)$) and KV-cache prefix modulations.

### 3.3 Model Tier (`models/`)
- `qwen_dense`: Layer mappings and dimension specs for standard Qwen dense variants (0.5B, 1.5B, 7B, 14B, 72B).
- `qwen_moe`: Router gate hook integrations and expert-level routing statistics for MoE variants (A2.7B, 57B-A14B).

### 3.4 Runtime Tier (`runtime/`)
- `llama_cpp`: Bindings and patch harnesses for running quantized inference with activation access.
- `agentionai_fork`: Custom fork hooks enabling runtime memory injection at inference time.
