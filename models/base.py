"""
Base model specification contracts for multi-architecture latent memory adaptation.
Supports Qwen3.8 Dense (hybrid GDN + Attention), Qwen3.8 MoE (4-branch Gated Residual / HC),
and Inkling 2 Mini (Looped Multimodal MoE), aligned with llamAmpere-Ultra graph layouts.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class HookPointSpec:
    """
    Uniquely identifies an activation capture or memory injection point.
    For looped architectures (e.g., Inkling 2 Mini), physical_layer alone is ambiguous
    because core layers execute multiple passes per forward call; loop_pass disambiguates it.
    """
    physical_layer: int
    loop_pass: Optional[int] = None
    logical_slot: Optional[int] = None
    tensor_name: str = "l_out"


@dataclass(frozen=True)
class ModelMemorySpec:
    """
    Shared specification contract for all architectures evaluated in Qwen-Memory-Lab.
    """
    model_name: str = "unknown"
    model_family: str = "unknown"
    llamampere_arch: str = "unknown"
    architecture: str = "dense"
    d_model: int = 4096
    num_layers: int = 32
    effective_layers: int = 32
    canonical_dim: int = 768
    query_layer: int = 14
    injection_layer: int = 16
    candidate_injection_layers: List[int] = field(default_factory=lambda: [12, 16, 20])
    num_branches: int = 1
    loop_passes: int = 1
    full_attention_interval: int = 1
    context_limit: int = 32768
    default_operational_context: int = 32768
    rotation_threshold_ratio: float = 0.875
    primary_injection_variant: str = "shared"
    llamampere_hook_tensor: str = "l_out"

    @property
    def operational_rotation_threshold(self) -> int:
        """Token threshold triggering context rotation on the operational window."""
        return int(self.default_operational_context * self.rotation_threshold_ratio)

    def estimate_adapter_fp16_mb(self, variant: Optional[str] = None) -> float:
        """
        Estimates fp16 VRAM footprint in megabytes for W_q and W_o projection matrices.
        """
        active_variant = variant or self.primary_injection_variant
        if active_variant == "per_branch_independent" and self.num_branches > 1:
            # 1 shared W_q + num_branches independent W_o matrices
            params = (self.d_model * self.canonical_dim) + (
                self.num_branches * self.canonical_dim * self.d_model
            )
        else:
            params = 2 * self.d_model * self.canonical_dim
        return round((params * 2) / 1_000_000.0, 2)

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """
        Returns True if the 0-indexed physical layer uses full/sparse attention
        rather than recurrent linear attention (Gated DeltaNet).
        Matches llamAmpere-Ultra convention: ((il + 1) % full_attn_interval == 0).
        """
        if self.full_attention_interval <= 1:
            return True
        return ((layer_idx + 1) % self.full_attention_interval) == 0

    def resolve_logical_layer(self, physical_layer: int, loop_pass: int = 0) -> int:
        """
        Maps (physical_layer, loop_pass) to the logical cache/layer slot index.
        Non-looped models use identity mapping.
        """
        return physical_layer

    def get_hook_point(
        self,
        physical_layer: Optional[int] = None,
        loop_pass: Optional[int] = None,
    ) -> HookPointSpec:
        """Builds a resolved HookPointSpec for capture or injection."""
        layer = self.injection_layer if physical_layer is None else physical_layer
        resolved_pass = 0 if loop_pass is None else loop_pass
        return HookPointSpec(
            physical_layer=layer,
            loop_pass=loop_pass,
            logical_slot=self.resolve_logical_layer(layer, resolved_pass),
            tensor_name=self.llamampere_hook_tensor,
        )

    def model_signature(
        self,
        query_layer: Optional[int] = None,
        injection_layer: Optional[int] = None,
        loop_pass: Optional[int] = None,
    ) -> str:
        """Generates a stable UNME-compatible signature string for calibration records."""
        lq = self.query_layer if query_layer is None else query_layer
        linj = self.injection_layer if injection_layer is None else injection_layer
        base = f"{self.llamampere_arch}:{self.model_name}:L{lq}:L{linj}"
        if self.loop_passes > 1 and loop_pass is not None:
            return f"{base}:P{loop_pass}"
        return base

    def to_manifest_base_model(self) -> Dict[str, Any]:
        """Exports base_model metadata conforming to the UNME transfer manifest."""
        return {
            "family": self.model_family,
            "architecture": self.architecture,
            "llamampere_arch": self.llamampere_arch,
            "model_name": self.model_name,
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "effective_layers": self.effective_layers,
            "num_branches": self.num_branches,
            "loop_passes": self.loop_passes,
        }
