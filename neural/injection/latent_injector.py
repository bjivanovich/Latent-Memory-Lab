"""
Latent Residual Stream Injector.
Modulates the internal hidden state h_inj of the target layer with the adapted memory signal.
Supports single-trunk (Qwen3.8 Dense), multi-branch Gated Residual (Qwen3.8 MoE),
and loop-pass-aware injection (Inkling 2 Mini) while consuming zero prompt tokens
and zero KV-cache slots.
"""

from typing import Optional, Tuple
import torch
from neural.interfaces import BaseLayerInjector
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter


class LatentResidualInjector(BaseLayerInjector):
    """
    Applies zero-token residual stream injection at layer L_inj:
    - Single trunk: h_new = h_old + alpha * delta_h
    - Multi-branch HC: h_new[:, :, b, :] = h_old[:, :, b, :] + alpha_b * delta_h_b
    - Looped core: gated or filtered by loop_pass index
    """

    def __init__(self, adapter: LatentMemoryAdapter) -> None:
        self.adapter = adapter

    def inject(
        self,
        hidden_states: torch.Tensor,
        memory_signal: torch.Tensor,
        layer_idx: int = 16,
        loop_pass: Optional[int] = None,
    ) -> Tuple[torch.Tensor, float]:
        """
        hidden_states: (batch, seq, d_model) or (batch, seq, num_branches, d_model)
        memory_signal: (K, d_c) canonical memory vectors in VRAM buffer
        layer_idx: Physical layer index (metadata/routing)
        loop_pass: Loop iteration index (0..loop_passes-1) for looped transformers
        """
        _ = layer_idx
        return self.adapter.apply_residual_injection(
            hidden_state=hidden_states,
            canonical_memories=memory_signal,
            loop_pass=loop_pass,
        )
