"""
Topology-aware PyTorch forward/gradient capture and live injection hooks.
Supports all three Qwen-Memory-Lab architectures:
1. Qwen3.8-27B Dense Hybrid (single trunk, GDN + Full Attention)
2. Qwen3.8-Flash-Next / Gyro-Coder MoE (4-branch Gated Residual / Hyper-Connection)
3. Inkling 2 Mini Looped MoE (shared physical layers executed across multiple loop passes)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn

from models.base import ModelMemorySpec
from neural.activation_capture.capture_records import CapturedActivationRecord
from neural.injection.latent_injector import LatentResidualInjector
from neural.interfaces import BaseActivationCapture


def _extract_hidden_tensor(output: Any, hidden_state_index: int = 0) -> Tuple[torch.Tensor, Tuple[Any, ...], bool]:
    """
    Unpacks layer output into (hidden_states, rest_tuple, is_tuple).
    Standard decoder layers return either a Tensor or (hidden_states, ...).
    """
    if isinstance(output, tuple):
        return output[hidden_state_index], output, True
    return output, (), False


def _repack_hidden_tensor(
    new_hidden: torch.Tensor,
    original_tuple: Tuple[Any, ...],
    is_tuple: bool,
    hidden_state_index: int = 0,
) -> Any:
    """Rebuilds the original layer output structure with a replaced hidden state tensor."""
    if not is_tuple:
        return new_hidden
    items = list(original_tuple)
    items[hidden_state_index] = new_hidden
    return tuple(items)


class TopologyActivationCapture(BaseActivationCapture):
    """
    Context manager and hook harness that captures hidden states from a frozen LLM
    at (query_layer, query_loop_pass) and (injection_layer, injection_loop_pass),
    as well as optional sweep layers via register_hooks().

    Loop-pass safety:
    - Maintains per-physical-layer invocation counters reset automatically before each
      forward pass on the root model (via forward_pre_hook) or manually via clear()/reset_pass_counters().
    - Safely handles query_layer == injection_layer (e.g. Inkling 2 Mini Prelude exit layer 5)
      without double-hooking the same module.
    """

    def __init__(
        self,
        model_layers: Sequence[nn.Module],
        model_spec: ModelMemorySpec,
        model: Optional[nn.Module] = None,
        query_layer: Optional[int] = None,
        injection_layer: Optional[int] = None,
        query_loop_pass: Optional[int] = None,
        injection_loop_pass: Optional[int] = None,
        hidden_state_index: int = 0,
        session_id: int = 0,
    ) -> None:
        self._model = model
        self._layers = model_layers
        self._spec = model_spec
        self._query_layer = model_spec.query_layer if query_layer is None else query_layer
        self._injection_layer = (
            model_spec.injection_layer if injection_layer is None else injection_layer
        )
        default_pass = getattr(model_spec, "target_loop_pass", 0) if model_spec.loop_passes > 1 else 0
        self._query_loop_pass = default_pass if query_loop_pass is None else query_loop_pass
        self._injection_loop_pass = (
            default_pass if injection_loop_pass is None else injection_loop_pass
        )
        self._hidden_state_index = hidden_state_index
        self._session_id = session_id

        self._hooks: List[Any] = []
        self._pre_hook: Any = None
        self._pass_counts: Dict[int, int] = {}
        self._activations: Dict[int, np.ndarray] = {}
        self._pass_activations: Dict[Tuple[int, int], np.ndarray] = {}
        self._h_Lq: Optional[np.ndarray] = None
        self._h_Linj: Optional[np.ndarray] = None

    def __enter__(self) -> "TopologyActivationCapture":
        self.register_hooks([self._query_layer, self._injection_layer])
        return self

    def __exit__(self, *_: object) -> None:
        self.remove_hooks()

    def reset_pass_counters(self) -> None:
        """Resets per-layer loop invocation counters before a new forward pass."""
        self._pass_counts.clear()

    def clear(self) -> None:
        """Clears cached activations and resets pass counters."""
        self._pass_counts.clear()
        self._activations.clear()
        self._pass_activations.clear()
        self._h_Lq = None
        self._h_Linj = None

    def register_hooks(self, target_layers: List[int]) -> None:
        """Registers forward hooks on unique physical layer indices."""
        self.remove_hooks()

        if self._model is not None:
            self._pre_hook = self._model.register_forward_pre_hook(
                lambda _module, _inputs: self.reset_pass_counters()
            )

        unique_layers = sorted(set(target_layers))
        for layer_idx in unique_layers:
            if layer_idx < 0 or layer_idx >= len(self._layers):
                raise IndexError(
                    f"Layer index {layer_idx} out of range for model with {len(self._layers)} layers."
                )
            handle = self._layers[layer_idx].register_forward_hook(
                self._make_layer_hook(layer_idx)
            )
            self._hooks.append(handle)

    def remove_hooks(self) -> None:
        """Removes all active forward and pre-forward hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if self._pre_hook is not None:
            self._pre_hook.remove()
            self._pre_hook = None

    def _next_pass_index(self, layer_idx: int) -> int:
        current_pass = self._pass_counts.get(layer_idx, 0)
        self._pass_counts[layer_idx] = current_pass + 1
        return current_pass

    def _is_query_match(self, layer_idx: int, pass_idx: int) -> bool:
        if layer_idx != self._query_layer:
            return False
        if self._spec.loop_passes <= 1:
            return pass_idx == 0
        # Non-looped prelude/coda layers in a looped model only execute pass 0
        if hasattr(self._spec, "is_in_loop_core") and not self._spec.is_in_loop_core(layer_idx):
            return pass_idx == 0
        return pass_idx == self._query_loop_pass

    def _is_injection_match(self, layer_idx: int, pass_idx: int) -> bool:
        if layer_idx != self._injection_layer:
            return False
        if self._spec.loop_passes <= 1:
            return pass_idx == 0
        if hasattr(self._spec, "is_in_loop_core") and not self._spec.is_in_loop_core(layer_idx):
            return pass_idx == 0
        return pass_idx == self._injection_loop_pass

    def _make_layer_hook(self, layer_idx: int):
        def hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            pass_idx = self._next_pass_index(layer_idx)
            h, _, _ = _extract_hidden_tensor(output, self._hidden_state_index)

            captured = h[0].detach().cpu().to(dtype=torch.float16).numpy()
            self._pass_activations[(layer_idx, pass_idx)] = captured
            if pass_idx == 0 or self._is_injection_match(layer_idx, pass_idx):
                self._activations[layer_idx] = captured

            if self._is_query_match(layer_idx, pass_idx):
                self._h_Lq = captured
            if self._is_injection_match(layer_idx, pass_idx):
                self._h_Linj = captured
            return None

        return hook

    def get_activations(self) -> Dict[int, np.ndarray]:
        """Returns captured activations keyed by physical layer index."""
        return dict(self._activations)

    def get_pass_activations(self) -> Dict[Tuple[int, int], np.ndarray]:
        """Returns captured activations keyed by (physical_layer, loop_pass)."""
        return dict(self._pass_activations)

    def get_record(
        self,
        token_ids: np.ndarray,
        record_index: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CapturedActivationRecord:
        """Assembles a CapturedActivationRecord from the most recent forward pass."""
        if self._h_Lq is None or self._h_Linj is None:
            raise RuntimeError(
                f"Incomplete capture: h_Lq captured={self._h_Lq is not None}, "
                f"h_Linj captured={self._h_Linj is not None}. Run a forward pass inside the session."
            )

        q_pass = self._query_loop_pass if self._spec.loop_passes > 1 else None
        inj_pass = self._injection_loop_pass if self._spec.loop_passes > 1 else None
        resolved_q_pass = 0 if q_pass is None else q_pass
        resolved_inj_pass = 0 if inj_pass is None else inj_pass

        branch_count = (
            int(self._h_Linj.shape[1]) if self._h_Linj.ndim == 3 else 1
        )
        record_meta = {
            "query_is_full_attention": self._spec.is_full_attention_layer(self._query_layer),
            "injection_is_full_attention": self._spec.is_full_attention_layer(self._injection_layer),
            "architecture": self._spec.architecture,
        }
        if metadata:
            record_meta.update(metadata)

        return CapturedActivationRecord(
            h_Lq=self._h_Lq.astype(np.float16),
            h_Linj=self._h_Linj.astype(np.float16),
            token_ids=np.asarray(token_ids, dtype=np.int32),
            model_name=self._spec.model_name,
            llamampere_arch=self._spec.llamampere_arch,
            model_signature=self._spec.model_signature(
                query_layer=self._query_layer,
                injection_layer=self._injection_layer,
                loop_pass=inj_pass,
            ),
            query_layer=self._query_layer,
            injection_layer=self._injection_layer,
            logical_query_slot=self._spec.resolve_logical_layer(
                self._query_layer, resolved_q_pass
            ),
            logical_injection_slot=self._spec.resolve_logical_layer(
                self._injection_layer, resolved_inj_pass
            ),
            query_loop_pass=q_pass,
            injection_loop_pass=inj_pass,
            branch_count=branch_count,
            record_index=record_index,
            session_id=self._session_id,
            metadata=record_meta,
        )


class TopologyGradientCapture(TopologyActivationCapture):
    """
    Extends TopologyActivationCapture to capture activation gradients g_inj = dL/dh_Linj
    without unfreezing any base LLM parameters.

    Mechanism:
    - On the exact (injection_layer, injection_loop_pass) invocation, detaches h_Linj
      from upstream frozen weights and re-enables grad as a leaf tensor.
    - Downstream layers (and subsequent loop passes in looped models) flow through this leaf.
    - Calling loss.backward() populates h_Linj_leaf.grad without computing parameter gradients.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._h_Linj_leaf: Optional[torch.Tensor] = None

    def clear(self) -> None:
        super().clear()
        self._h_Linj_leaf = None

    def _make_layer_hook(self, layer_idx: int):
        def hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            pass_idx = self._next_pass_index(layer_idx)
            h_original, orig_tuple, is_tuple = _extract_hidden_tensor(
                output, self._hidden_state_index
            )

            captured = h_original[0].detach().cpu().to(dtype=torch.float16).numpy()
            self._pass_activations[(layer_idx, pass_idx)] = captured
            if pass_idx == 0 or self._is_injection_match(layer_idx, pass_idx):
                self._activations[layer_idx] = captured

            if self._is_query_match(layer_idx, pass_idx):
                self._h_Lq = captured

            if self._is_injection_match(layer_idx, pass_idx):
                h_leaf = h_original.detach().requires_grad_(True)
                self._h_Linj_leaf = h_leaf
                self._h_Linj = captured
                return _repack_hidden_tensor(
                    h_leaf, orig_tuple, is_tuple, self._hidden_state_index
                )
            return None

        return hook

    def get_record(
        self,
        token_ids: np.ndarray,
        record_index: int = 0,
        loss_val: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CapturedActivationRecord:
        """Assembles a CapturedActivationRecord with g_inj after loss.backward()."""
        if self._h_Linj_leaf is None:
            raise RuntimeError(
                "TopologyGradientCapture: h_Linj leaf was never created. "
                "Verify forward pass reached the target (injection_layer, injection_loop_pass)."
            )
        if self._h_Linj_leaf.grad is None:
            raise RuntimeError(
                "h_Linj_leaf.grad is None. Call loss.backward() before get_record()."
            )

        record = super().get_record(
            token_ids=token_ids,
            record_index=record_index,
            metadata=metadata,
        )
        record.g_inj = (
            self._h_Linj_leaf.grad[0].detach().cpu().to(dtype=torch.float16).numpy()
        )
        record.loss_val = float(loss_val)
        return record


class TopologyRuntimeHookManager:
    """
    Live forward-pass hook manager applying LatentResidualInjector to a frozen LLM.
    Handles single-trunk (Qwen3.8 Dense), multi-branch HC (Qwen3.8 MoE),
    and multi-pass looped execution (Inkling 2 Mini) with zero-stall safety.
    """

    def __init__(
        self,
        model_layers: Sequence[nn.Module],
        injector: LatentResidualInjector,
        model_spec: ModelMemorySpec,
        model: Optional[nn.Module] = None,
        injection_layer: Optional[int] = None,
        hidden_state_index: int = 0,
        top_k_max: int = 5,
    ) -> None:
        self._model = model
        self._layers = model_layers
        self._injector = injector
        self._spec = model_spec
        self._injection_layer = (
            model_spec.injection_layer if injection_layer is None else injection_layer
        )
        self._hidden_state_index = hidden_state_index
        self._top_k_max = top_k_max

        self._hook_handle: Any = None
        self._pre_hook_handle: Any = None
        self._memory_buffer: torch.Tensor = torch.empty(0)
        self._pass_counter: int = 0
        self._last_pass_alphas: Dict[int, float] = {}
        self._is_registered: bool = False

    def set_memory_buffer(self, canonical_values: torch.Tensor) -> None:
        """Loads top-K canonical memory vectors (K, d_c) into the runtime buffer."""
        if canonical_values.numel() > 0 and canonical_values.shape[0] > self._top_k_max:
            canonical_values = canonical_values[: self._top_k_max]
        self._memory_buffer = canonical_values

    def clear_memory_buffer(self) -> None:
        """Clears the memory buffer (enforces zero-stall identity pass-through)."""
        self._memory_buffer = torch.empty(0)

    def reset_pass_counters(self) -> None:
        """Resets loop pass counter before a new forward pass."""
        self._pass_counter = 0
        self._last_pass_alphas.clear()

    @property
    def is_registered(self) -> bool:
        return self._is_registered

    @property
    def last_pass_alphas(self) -> Dict[int, float]:
        """Effective alpha logged per loop_pass during the most recent forward pass."""
        return dict(self._last_pass_alphas)

    @property
    def last_alpha(self) -> float:
        """Effective alpha of the most recent active injection (0.0 if none)."""
        if not self._last_pass_alphas:
            return 0.0
        active = [a for a in self._last_pass_alphas.values() if a > 0.0]
        return active[-1] if active else 0.0

    def register(self) -> None:
        """Registers the injection forward hook on the target physical layer."""
        if self._is_registered:
            raise RuntimeError("Hook is already registered. Call remove() before re-registering.")
        if self._injection_layer < 0 or self._injection_layer >= len(self._layers):
            raise IndexError(
                f"Injection layer {self._injection_layer} out of range for {len(self._layers)} layers."
            )

        if self._model is not None:
            self._pre_hook_handle = self._model.register_forward_pre_hook(
                lambda _module, _inputs: self.reset_pass_counters()
            )

        def _hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            current_pass = self._pass_counter
            self._pass_counter += 1

            h, orig_tuple, is_tuple = _extract_hidden_tensor(
                output, self._hidden_state_index
            )
            if self._memory_buffer.numel() == 0:
                self._last_pass_alphas[current_pass] = 0.0
                return output

            h_mod, alpha = self._injector.inject(
                hidden_states=h,
                memory_signal=self._memory_buffer,
                layer_idx=self._injection_layer,
                loop_pass=current_pass,
            )
            self._last_pass_alphas[current_pass] = alpha
            if alpha == 0.0:
                return output
            return _repack_hidden_tensor(
                h_mod, orig_tuple, is_tuple, self._hidden_state_index
            )

        self._hook_handle = self._layers[self._injection_layer].register_forward_hook(_hook)
        self._is_registered = True

    def remove(self) -> None:
        """Removes all active hooks."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        if self._pre_hook_handle is not None:
            self._pre_hook_handle.remove()
            self._pre_hook_handle = None
        self._is_registered = False

    def __enter__(self) -> "TopologyRuntimeHookManager":
        self.register()
        return self

    def __exit__(self, *_: object) -> None:
        self.remove()
