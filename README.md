# Qwen-Memory-Lab

Research, experimentation, and validation lab for neural memory mechanisms and intermediate-layer memory injection for Qwen models (Dense and MoE), designed to feed validated components into UNME (Universal Neural Memory Engine).

## Overview and Relationship with UNME

Qwen-Memory-Lab operates as an independent research sandbox. Its goal is to validate hypotheses, architectures, and algorithms before graduating them into UNME core infrastructure.

### Responsibilities Division

| Dimension | Qwen-Memory-Lab | UNME |
|---|---|---|
| Focus | Experimental, exploratory, model-specific | Core infrastructure, production standards |
| Scope | Qwen Dense and MoE architectures | Universal model support |
| Target Mechanisms | Activation capture, intermediate injection, neural adapters, delta-mem | Canonical memory representation (UMR), GAR, CML, provenance, encryption |
| Output | Validation data, checkpoints, negative findings, reference adapters | Universal memory runtime, storage engines, unified API |

### Transfer Taxonomy

| Result | Destination in UNME |
|---|---|
| Validated generic code | UNME Core |
| Retrieval algorithms | UNME Retrieval Engine (GAR) |
| Qwen-specific adapters | UNME Qwen Compatibility Module |
| Trained weights and checkpoints | Versioned Model Artifacts (tagged by arch, version, and config) |
| Negative results | Experimental Records / Architecture Decision Records |
| Benchmarks and datasets | UNME Validation and Evaluation Suite |

## Repository Structure

```
Qwen-Memory-Lab/
|-- memory/                  # Conventional and baseline memory abstractions
|   |-- store/               # Vector and key-value persistence
|   |-- indexing/            # Embedding indexing and hierarchical search
|   `-- retrieval/           # Retrieval strategies (BM25, vector, hybrid)
|-- neural/                  # Deep neural memory subsystems
|   |-- activation_capture/  # Hooks to extract intermediate layer representations
|   |-- memory_adapter/      # Parameterized adapters projecting memories into latent space
|   |-- attention/           # Cross-attention and memory-augmented attention modules
|   `-- injection/           # Injection mechanisms for transformer residual stream
|-- models/                  # Architecture-specific implementations
|   |-- qwen_dense/          # Hooks, configs, and adapters for Qwen Dense
|   `-- qwen_moe/            # Expert-level hooks and routing-aware adapters for Qwen MoE
|-- training/                # Training pipelines
|   |-- calibration/         # Activation calibration and scale normalization
|   |-- adapter_training/    # Supervised and self-supervised adapter training loops
|   `-- datasets/            # Training synthetic corpora and task datasets
|-- runtime/                 # Runtime integration bridges
|   |-- llama_cpp/           # Interfacing with llama.cpp backend
|   `-- agentionai_fork/     # Integration with custom llama.cpp forks
|-- benchmarks/              # Systematic comparison suites
|   |-- rag_baseline/        # Standard text-based RAG baseline
|   |-- neural_memory/       # Latent intermediate injection benchmark
|   `-- hybrid_memory/       # Combined retrieval and latent injection
|-- experiments/             # Experiment tracking
|   |-- configs/             # YAML configurations per experiment
|   `-- results/             # Run logs, metrics, and analysis
`-- docs/                    # Architecture and validation documentation
    |-- architecture/        # Technical blueprints
    |-- experiments/         # Empirical logs and conclusions
    `-- integration_with_unme/ # Interface contracts and migration guides
```

## Development Phases

1. Phase 1 - Baseline: Storage, embedding generation, conventional retrieval, latency/quality evaluation.
2. Phase 2 - Qwen Dense: Activation capture hooks, layer sensitivity analysis, neural memory adapters.
3. Phase 3 - Qwen MoE: Expert routing analysis, sparse activation injection, routing-aware adapters.
4. Phase 4 - Dynamic Memory: Online update rules, Titans/MIRAS/delta-mem recurrent memory, forgetting mechanisms.
5. Phase 5 - UNME Transfer: Extract generalized contracts and validated algorithms into UNME.
