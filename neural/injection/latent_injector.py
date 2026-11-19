"""
Latent Residual Stream Injector.
Modulates the internal hidden state h_inj of the target layer with the adapted memory signal.
Consumes zero prompt tokens and zero KV-cache slots.
"""

from typing import Any, Tuple
import torch
from neural.interfaces import BaseLayerInjector
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter


class LatentResidualInjector(BaseLayerInjector):
    """
    Applies zero-token residual stream injection at layer L_inj.
    h_new = h_old + alpha * delta_h
    """

    def __init__(self, adapter: LatentMemoryAdapter) -> None:
        self.adapter = adapter

    def inject(
        self,
        hidden_states: torch.Tensor,
        memory_signal: torch.Tensor,
        layer_idx: int = 16,
    ) -> Tuple[torch.Tensor, float]:
        """
        hidden_states: (batch, seq, d_model)
        memory_signal: (K, d_c) canonical memory vectors in VRAM buffer
        """
        delta_h, effective_alpha = self.adapter.compute_latent_memory_delta(
            hidden_states,
            memory_signal,
        )

        if effective_alpha == 0.0 or delta_h is None:
            return hidden_states, 0.0

        # Residual stream addition
        modified_hidden_states = hidden_states + (effective_alpha * delta_h)
        return modified_hidden_states, effective_alpha
