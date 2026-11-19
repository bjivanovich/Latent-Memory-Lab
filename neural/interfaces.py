"""
Interfaces for neural memory extraction, adaptation, and layer injection.
Supports both Qwen Dense and Qwen MoE architectures.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class LayerActivation(BaseModel):
    """
    Captured activation representation from a specific model layer.
    """
    layer_index: int
    module_name: str
    shape: List[int]
    dtype: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BaseActivationCapture(ABC):
    """
    Abstract hook manager for intercepting hidden states and activations.
    """

    @abstractmethod
    def register_hooks(self, target_layers: List[int]) -> None:
        """Register forward hooks on selected transformer layers."""
        pass

    @abstractmethod
    def remove_hooks(self) -> None:
        """Remove active forward hooks."""
        pass

    @abstractmethod
    def get_activations(self) -> Dict[int, Any]:
        """Retrieve collected activation tensors by layer index."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear cached activations."""
        pass


class BaseMemoryAdapter(ABC):
    """
    Neural module projecting memory representations (e.g. embeddings or latent vectors)
    into the target model's hidden representation dimension.
    """

    @abstractmethod
    def forward(self, memory_inputs: Any) -> Any:
        """Transform memory representations into layer-compatible latent vectors."""
        pass

    @abstractmethod
    def get_config(self) -> Dict[str, Any]:
        """Return adapter configuration (input_dim, output_dim, architecture)."""
        pass


class BaseLayerInjector(ABC):
    """
    Mechanism for injecting adapted memory signals into intermediate model layers.
    Supported strategies:
    - Residual stream addition (h_l = h_l + alpha * adapted_mem)
    - Prefix KV token injection
    - Cross-attention modulation
    """

    @abstractmethod
    def inject(self, hidden_states: Any, memory_signal: Any, layer_idx: int) -> Any:
        """Apply memory injection into target layer hidden states."""
        pass
