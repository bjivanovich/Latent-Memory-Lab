"""
Calibration and activation capture record schemas for Qwen-Memory-Lab.
Stores float16 hidden states (h_Lq, h_Linj) and optional task-loss activation gradients (g_inj),
with full metadata for single-trunk, multi-branch Gated Residual, and looped transformers.
Compatible with D:\\unme calibration records and SurrogateTrainer.
"""

from dataclasses import dataclass, field
import pathlib
import time
from typing import Any, Dict, Optional
import numpy as np


@dataclass
class CapturedActivationRecord:
    """
    Single forward (and optionally backward) capture snapshot from a frozen LLM.
    Shapes:
    - Single trunk / looped: h_Lq, h_Linj, g_inj have shape (seq_len, d_model) float16
    - Multi-branch HC:       h_Lq, h_Linj, g_inj have shape (seq_len, num_branches, d_model) float16
    """
    h_Lq: np.ndarray
    h_Linj: np.ndarray
    token_ids: np.ndarray
    model_name: str
    llamampere_arch: str
    model_signature: str
    query_layer: int
    injection_layer: int
    logical_query_slot: int
    logical_injection_slot: int
    query_loop_pass: Optional[int] = None
    injection_loop_pass: Optional[int] = None
    branch_count: int = 1
    g_inj: Optional[np.ndarray] = None
    loss_val: Optional[float] = None
    record_index: int = 0
    session_id: int = 0
    timestamp_ns: int = field(default_factory=time.time_ns)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_gradient(self) -> bool:
        """Returns True if task-loss activation gradient g_inj was captured."""
        return self.g_inj is not None

    @property
    def is_multi_branch(self) -> bool:
        """Returns True if activations retain an explicit branch axis."""
        return self.h_Linj.ndim == 3 and self.branch_count > 1

    def to_unme_payload(self, reduce_branches: bool = True) -> Dict[str, Any]:
        """
        Exports a dictionary matching D:\\unme CalibrationRecord / GradientCalibrationRecord fields.
        If reduce_branches=True and tensors are 3D (seq, branches, d_model), reduces via branch mean
        to produce standard 2D (seq, d_model) float16 arrays for legacy UNME trainers.
        """
        h_lq = self.h_Lq
        h_linj = self.h_Linj
        g_inj = self.g_inj

        if reduce_branches and h_lq.ndim == 3:
            h_lq = h_lq.astype(np.float32).mean(axis=1).astype(np.float16)
        if reduce_branches and h_linj.ndim == 3:
            h_linj = h_linj.astype(np.float32).mean(axis=1).astype(np.float16)
        if reduce_branches and g_inj is not None and g_inj.ndim == 3:
            g_inj = g_inj.astype(np.float32).mean(axis=1).astype(np.float16)

        payload: Dict[str, Any] = {
            "h_Lq": h_lq.astype(np.float16),
            "h_Linj": h_linj.astype(np.float16),
            "token_ids": np.asarray(self.token_ids, dtype=np.int32),
            "model_signature": self.model_signature,
            "session_id": self.session_id,
            "record_index": self.record_index,
            "timestamp_ns": self.timestamp_ns,
        }
        if g_inj is not None:
            payload["g_inj"] = g_inj.astype(np.float16)
            payload["loss_val"] = float(0.0 if self.loss_val is None else self.loss_val)
        return payload

    def save_npz(self, path: str | pathlib.Path) -> pathlib.Path:
        """Persists the record to a compressed .npz artifact for offline calibration."""
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {
            "h_Lq": self.h_Lq.astype(np.float16),
            "h_Linj": self.h_Linj.astype(np.float16),
            "token_ids": np.asarray(self.token_ids, dtype=np.int32),
            "model_name": np.array(self.model_name),
            "llamampere_arch": np.array(self.llamampere_arch),
            "model_signature": np.array(self.model_signature),
            "query_layer": np.array(self.query_layer, dtype=np.int32),
            "injection_layer": np.array(self.injection_layer, dtype=np.int32),
            "logical_query_slot": np.array(self.logical_query_slot, dtype=np.int32),
            "logical_injection_slot": np.array(self.logical_injection_slot, dtype=np.int32),
            "query_loop_pass": np.array(-1 if self.query_loop_pass is None else self.query_loop_pass, dtype=np.int32),
            "injection_loop_pass": np.array(-1 if self.injection_loop_pass is None else self.injection_loop_pass, dtype=np.int32),
            "branch_count": np.array(self.branch_count, dtype=np.int32),
            "record_index": np.array(self.record_index, dtype=np.int64),
            "session_id": np.array(self.session_id, dtype=np.int64),
            "timestamp_ns": np.array(self.timestamp_ns, dtype=np.int64),
            "has_gradient": np.array(self.has_gradient, dtype=np.bool_),
        }
        if self.g_inj is not None:
            arrays["g_inj"] = self.g_inj.astype(np.float16)
            arrays["loss_val"] = np.array(0.0 if self.loss_val is None else self.loss_val, dtype=np.float32)

        np.savez_compressed(target, **arrays)
        return target

    @classmethod
    def load_npz(cls, path: str | pathlib.Path) -> "CapturedActivationRecord":
        """Loads a CapturedActivationRecord previously saved via save_npz."""
        with np.load(path, allow_pickle=False) as data:
            q_pass_raw = int(data["query_loop_pass"].item())
            inj_pass_raw = int(data["injection_loop_pass"].item())
            has_grad = bool(data["has_gradient"].item())
            return cls(
                h_Lq=data["h_Lq"].astype(np.float16),
                h_Linj=data["h_Linj"].astype(np.float16),
                token_ids=data["token_ids"].astype(np.int32),
                model_name=str(data["model_name"].item()),
                llamampere_arch=str(data["llamampere_arch"].item()),
                model_signature=str(data["model_signature"].item()),
                query_layer=int(data["query_layer"].item()),
                injection_layer=int(data["injection_layer"].item()),
                logical_query_slot=int(data["logical_query_slot"].item()),
                logical_injection_slot=int(data["logical_injection_slot"].item()),
                query_loop_pass=None if q_pass_raw < 0 else q_pass_raw,
                injection_loop_pass=None if inj_pass_raw < 0 else inj_pass_raw,
                branch_count=int(data["branch_count"].item()),
                g_inj=data["g_inj"].astype(np.float16) if has_grad else None,
                loss_val=float(data["loss_val"].item()) if has_grad else None,
                record_index=int(data["record_index"].item()),
                session_id=int(data["session_id"].item()),
                timestamp_ns=int(data["timestamp_ns"].item()),
            )
