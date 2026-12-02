"""
Configuration specifications for Inkling 2 Mini (Looped Multimodal MoE).
Aligned with llamAmpere-Ultra inkling2-loop architecture:
- hidden_size = 2304, 24 physical layers -> 48 effective layer visits per token
- Prelude: layers [0, 6) run once
- Loop Core: layers [6, 18) run 3 passes with shared weights, separate KV caches,
  and gated rank-64 inter-pass messages (each pass starts from the prelude output)
- Coda: layers [18, 24) run once
"""

from dataclasses import dataclass, field
from typing import List, Tuple
from models.base import ModelMemorySpec


@dataclass(frozen=True)
class InklingMiniConfig(ModelMemorySpec):
    model_name: str = "Inkling-2-Mini"
    model_family: str = "inkling2"
    llamampere_arch: str = "inkling2_loop"
    architecture: str = "moe_looped"
    total_params_b: float = 26.4
    active_params_per_pass_b: float = 3.4
    effective_active_params_b: float = 5.4
    total_experts: int = 128
    active_experts_per_token: int = 8

    # Fundamental tensor dimensions
    d_model: int = 2304                # Official hidden_size = 2304
    num_layers: int = 24               # Physical decoder layers on disk
    effective_layers: int = 48         # 6 prelude + 3 * 12 loop core + 6 coda
    num_attention_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 128
    full_attention_interval: int = 1
    num_branches: int = 1

    # Looped transformer structure (matches llamAmpere-Ultra inkling2-loop.cpp)
    prelude_range: Tuple[int, int] = (0, 6)     # [0, 6) -> 6 layers, 1 pass
    loop_core_range: Tuple[int, int] = (6, 18)  # [6, 18) -> 12 layers, 3 passes
    coda_range: Tuple[int, int] = (18, 24)      # [18, 24) -> 6 layers, 1 pass
    loop_passes: int = 3
    loop_gate_rank: int = 64

    # Default safe baseline: inject once at Prelude exit (layer 5), which feeds all 3 loop passes
    query_layer: int = 5
    injection_layer: int = 5
    target_loop_pass: int = 0          # Active pass when injecting inside loop_core_range
    candidate_injection_layers: List[int] = field(
        default_factory=lambda: [5, 8, 11, 14, 17, 18]
    )

    # Looped injection strategies
    injection_variants: List[str] = field(default_factory=lambda: [
        "prelude_exit",       # Single injection at layer 5 output (propagates into passes 0, 1, 2)
        "single_pass",        # Inject only on (injection_layer, target_loop_pass) inside loop core
        "pass_conditioned",   # Inject inside loop core with 3 learned per-pass gates (pass_alphas)
    ])
    primary_injection_variant: str = "prelude_exit"
    llamampere_hook_tensor: str = "l_out"

    canonical_dim: int = 768           # d_c: UNME canonical vector dimension
    context_limit: int = 1048576       # 1M native context window
    default_operational_context: int = 32768 # Operational window on 24GB GPU (RTX 3090)
    rotation_threshold_ratio: float = 0.875

    # Parameter footprint (fp16)
    w_q_shape: tuple = (2304, 768)
    w_o_shape: tuple = (768, 2304)
    matrix_weights_fp16_mb: float = 7.08 # (2304*768 + 768*2304) * 2 bytes = 7.08 MB

    def is_in_loop_core(self, physical_layer: int) -> bool:
        """Returns True if physical_layer belongs to the 3-pass looped core [6, 18)."""
        start, end = self.loop_core_range
        return start <= physical_layer < end

    def resolve_logical_layer(self, physical_layer: int, loop_pass: int = 0) -> int:
        """
        Maps (physical_layer, loop_pass) to the logical KV/cache slot index in llamAmpere-Ultra:
        - Prelude [0, 6) and Coda [18, 24): logical_slot == physical_layer (pass must be 0)
        - Loop Core [6, 18), pass 0: logical_slot == physical_layer (6..17)
        - Loop Core [6, 18), pass 1: logical_slot == 24 + (physical_layer - 6) (24..35)
        - Loop Core [6, 18), pass 2: logical_slot == 36 + (physical_layer - 6) (36..47)
        """
        if not self.is_in_loop_core(physical_layer):
            return physical_layer
        if loop_pass < 0 or loop_pass >= self.loop_passes:
            raise ValueError(
                f"Invalid loop_pass={loop_pass} for {self.model_name} (expected 0..{self.loop_passes - 1})"
            )
        if loop_pass == 0:
            return physical_layer
        start, end = self.loop_core_range
        core_len = end - start
        return self.num_layers + (loop_pass - 1) * core_len + (physical_layer - start)
