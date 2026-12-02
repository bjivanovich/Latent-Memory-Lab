"""
Model configuration registry for Qwen-Memory-Lab.
"""

from typing import Dict, Type
from models.base import HookPointSpec, ModelMemorySpec
from models.qwen_dense.config import QwenDenseConfig
from models.qwen_moe.config import QwenMoEConfig
from models.inkling_mini.config import InklingMiniConfig

MODEL_CONFIG_REGISTRY: Dict[str, Type[ModelMemorySpec]] = {
    "qwen3.8-dense": QwenDenseConfig,
    "qwen3.8-27b": QwenDenseConfig,
    "qwen35": QwenDenseConfig,
    "qwen3.8-moe": QwenMoEConfig,
    "gyro-coder": QwenMoEConfig,
    "qwen4exp": QwenMoEConfig,
    "inkling-2-mini": InklingMiniConfig,
    "inkling2_loop": InklingMiniConfig,
}


def get_model_config(name: str) -> ModelMemorySpec:
    """Returns a default ModelMemorySpec instance for the requested architecture alias."""
    key = name.strip().lower()
    if key not in MODEL_CONFIG_REGISTRY:
        supported = ", ".join(sorted(MODEL_CONFIG_REGISTRY.keys()))
        raise KeyError(f"Unknown model config '{name}'. Supported aliases: {supported}")
    return MODEL_CONFIG_REGISTRY[key]()


__all__ = [
    "HookPointSpec",
    "ModelMemorySpec",
    "QwenDenseConfig",
    "QwenMoEConfig",
    "InklingMiniConfig",
    "MODEL_CONFIG_REGISTRY",
    "get_model_config",
]
