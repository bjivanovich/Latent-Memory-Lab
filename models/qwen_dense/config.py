"""
Configuration specifications for Qwen3.8-27B (Dense Hybrid).
Aligned with llamAmpere-Ultra qwen35 architecture:
- 64 layers with 16 blocks of [3x Gated DeltaNet + 1x Full Gated Attention]
- hidden_size = 5120, single residual trunk (num_branches = 1)
"""

from dataclasses import dataclass, field
from typing import List
from models.base import ModelMemorySpec


@dataclass(frozen=True)
class QwenDenseConfig(ModelMemorySpec):
    model_name: str = "Qwen3.8-27B"
    model_family: str = "qwen3.8"
    llamampere_arch: str = "qwen35"
    architecture: str = "dense_hybrid"
    d_model: int = 5120
    num_layers: int = 64
    effective_layers: int = 64
    num_attention_heads: int = 24
    num_kv_heads: int = 4
    gdn_value_heads: int = 48
    gdn_qk_heads: int = 16
    full_attention_interval: int = 4   # Layers 3, 7, 11, 15, 19, 23, ... are full attention
    num_branches: int = 1
    loop_passes: int = 1
    query_layer: int = 14              # L_q: Candidate query extraction layer
    injection_layer: int = 16          # L_inj: Baseline candidate injection layer
    # Includes full-attention boundaries (15, 19, 23) and post-attention layers (16, 20, 24)
    candidate_injection_layers: List[int] = field(
        default_factory=lambda: [12, 15, 16, 19, 20, 23, 24]
    )
    canonical_dim: int = 768           # d_c: UNME canonical vector dimension (multilingual-e5-base)
    context_limit: int = 32768         # Operational 32K token window limit on 24GB GPU (RTX 3090)
    native_context_limit: int = 262144 # 256K native context window
    default_operational_context: int = 32768
    rotation_threshold: int = 28672    # 28K trigger for context rotation
    rotation_threshold_ratio: float = 0.875
    primary_injection_variant: str = "shared"
    llamampere_hook_tensor: str = "l_out"
    adapter_vram_mb: float = 15.73     # (5120*768 + 768*5120) * 2 bytes = 15.73 MB
