"""
Configuration specifications for Qwen3.8-27B (Dense).
"""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class QwenDenseConfig:
    model_name: str = "Qwen3.8-27B"
    architecture: str = "dense"
    d_model: int = 5120
    num_layers: int = 64
    num_attention_heads: int = 40
    query_layer: int = 14          # L_q: Candidate query extraction layer
    injection_layer: int = 16      # L_inj: Baseline candidate injection layer
    candidate_injection_layers: List[int] = field(default_factory=lambda: [12, 14, 16, 20, 24]) # Experimental sweep
    canonical_dim: int = 768       # d_c: UNME canonical vector dimension (multilingual-e5-base)
    context_limit: int = 32768     # 32K token window limit
    rotation_threshold: int = 28672 # 28K trigger for context rotation
    adapter_vram_mb: float = 15.7  # Estimated fp16 adapter footprint in VRAM
