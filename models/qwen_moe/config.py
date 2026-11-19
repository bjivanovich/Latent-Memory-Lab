"""
Configuration specifications for Qwen MoE 178B (125B base + 53B PLE n-gram table).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class QwenMoEConfig:
    model_name: str = "Qwen-MoE-178B"
    architecture: str = "moe"
    base_dense_params: str = "125B"
    ple_table_params: str = "53B"
    total_params: str = "178B"
    d_model: int = 4096            # Shared trunk / residual stream dimension
    num_layers: int = 88
    num_experts: int = 64
    active_experts_per_token: int = 8
    query_layer: int = 14          # L_q: Prior shared dense representation
    injection_layer: int = 16      # L_inj: Shared residual stream IMMEDIATELY BEFORE MoE router block
    canonical_dim: int = 768       # d_c: UNME canonical vector dimension
    context_limit: int = 32768     # 32K token window limit
    rotation_threshold: int = 28672 # 28K trigger for context rotation
    adapter_vram_mb: float = 12.6  # Estimated fp16 adapter footprint in VRAM
    injection_target: str = "shared_residual_pre_router" # Never inject inside sparse experts
