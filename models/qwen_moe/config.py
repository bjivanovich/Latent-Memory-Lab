"""
Configuration specifications for Qwen3.8-Flash-Next — Gyro-Coder TQ2_0 (MoE).
Corrected architectural parameters: hidden_size = 2560, 48 layers, 4 Gated Residual branches.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class QwenMoEConfig:
    model_name: str = "Qwen3.8-Flash-Next-Gyro-Coder"
    architecture: str = "moe_hybrid"
    base_architecture_params: str = "125B base"
    selected_experts_per_layer: int = 256  # Pruned from 512 original
    total_experts: int = 256
    active_experts_per_token: int = 8
    expert_weights_format: str = "TQ2_0 (~19.92 GiB on GPU)"
    ple_ngram_table: str = "External 51B N-gram + 4B MTP (--ple / --ngram-on-disk)"
    
    # Fundamental tensor dimensions
    d_model: int = 2560            # Official hidden_size = 2560 (NOT 4096)
    num_layers: int = 48           # Official layer count
    gated_residual_branches: int = 4 # 4 Gated Residual branches (bottleneck rank 320)
    gated_residual_bottleneck_rank: int = 320
    
    # Layer exploration parameters (experimental, not dogmatic)
    query_layer: int = 14          # Initial candidate query layer
    injection_layer: int = 16      # Initial candidate injection layer
    candidate_injection_layers: List[int] = field(default_factory=lambda: [10, 12, 14, 16, 20, 24])
    
    # Injection topology variants across the 4 Gated Residual branches
    injection_variants: List[str] = field(default_factory=lambda: [
        "shared_pre_branch",        # 2560-dim injection into common trunk before branch split
        "branch_conditioned",       # Shared 2560-dim memory with 4-way learned branch gates
        "per_branch_independent",   # 4 separate 2560-dim adapter projections
    ])
    primary_injection_variant: str = "shared_pre_branch"
    
    canonical_dim: int = 768       # d_c: UNME canonical vector dimension
    context_limit: int = 262144    # 256K native context window
    default_operational_context: int = 32768 # Standard operational window on consumer hardware
    rotation_threshold_ratio: float = 0.875 # Configurable rotation ratio (e.g. 28K on 32K window)
    
    # Parameter footprint (fp16)
    w_q_shape: tuple = (2560, 768)
    w_o_shape: tuple = (768, 2560)
    matrix_weights_fp16_mb: float = 7.86 # (2560*768 + 768*2560) * 2 bytes = 7.86 MB
