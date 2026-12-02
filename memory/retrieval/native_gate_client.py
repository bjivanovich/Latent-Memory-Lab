"""
Client for llamAmpere-Ultra's native C++ Stage-1 latent gate (`GET /qml/status`, `POST /qml/gate`).

When `llama-server.exe` is started with `--qml-weights <adapter.qmlw>`, this client queries the
loaded GGUF model's hidden state at `query_layer` via ggml's `cb_eval` hook (0 generated tokens,
~15-25 ms on GPU), obtains the unit-normalized 768-dim latent query vector `q_hat`, `attn_scale`,
and `null_logit`, and computes exact `stage1_null_prob` against any live cartridge's atomic bank.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from memory.retrieval.uncertainty_probe import ResidualUncertaintyProbe


@dataclass
class NativeGateProbe:
    available: bool = False
    null_prob: Optional[float] = None
    effective_null_prob: Optional[float] = None
    capture_ms: float = 0.0
    query_layer: int = -1
    n_tokens: int = 0
    best_slot: int = -1
    best_prob: float = 0.0
    uncertainty_score: Optional[float] = None
    uncertainty_prob: Optional[float] = None
    uncertainty_triggered: Optional[bool] = None
    q_hat: Optional[np.ndarray] = None
    error: str = ""


class NativeQmlGateClient:
    """Zero-dependency HTTP client for `llama-server`'s native `/qml/gate` endpoint."""

    def __init__(
        self,
        upstream_url: str,
        timeout_sec: float = 15.0,
        uncertainty_probe: Optional[ResidualUncertaintyProbe] = None,
        uncertainty_probe_weight: float = 1.0,
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.uncertainty_probe: Optional[ResidualUncertaintyProbe] = uncertainty_probe
        self.uncertainty_probe_weight: float = float(np.clip(uncertainty_probe_weight, 0.0, 1.0))
        self._status_checked = False
        self._loaded = False
        self._meta: Dict[str, Any] = {}

    def set_uncertainty_probe(
        self,
        probe: Optional[ResidualUncertaintyProbe],
        weight: Optional[float] = None,
    ) -> None:
        self.uncertainty_probe = probe
        if weight is not None:
            self.uncertainty_probe_weight = float(np.clip(weight, 0.0, 1.0))

    def check_status(self, force: bool = False) -> Dict[str, Any]:
        if self._status_checked and not force:
            return dict(self._meta)
        self._status_checked = True
        try:
            req = urllib.request.Request(f"{self.upstream_url}/qml/status", method="GET")
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self._loaded = bool(data.get("loaded", False))
                self._meta = data
                return dict(data)
        except Exception as exc:
            self._loaded = False
            self._meta = {"loaded": False, "error": str(exc)}
            return dict(self._meta)

    @property
    def is_available(self) -> bool:
        if not self._status_checked:
            self.check_status()
        return self._loaded

    def probe_query(
        self,
        query: str,
        atomic_vecs: Optional[np.ndarray] = None,
        bank_path: str = "",
        top_k: int = 5,
    ) -> NativeGateProbe:
        if not self.is_available:
            return NativeGateProbe(available=False)

        need_q_hat = (atomic_vecs is not None and len(atomic_vecs) > 0) or (
            self.uncertainty_probe is not None
        )
        payload: Dict[str, Any] = {
            "query": query,
            "top_k": top_k,
            "return_query_vec": need_q_hat,
        }
        if bank_path:
            payload["bank_path"] = bank_path

        try:
            req = urllib.request.Request(
                f"{self.upstream_url}/qml/gate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return NativeGateProbe(available=False, error=str(exc))

        if not data.get("ok"):
            return NativeGateProbe(available=False, error=str(data.get("error", "gate failed")))

        probe = NativeGateProbe(
            available=True,
            capture_ms=float(data.get("capture_ms", 0.0)),
            query_layer=int(data.get("query_layer", -1)),
            n_tokens=int(data.get("n_tokens", 0)),
        )

        q_hat: Optional[np.ndarray] = None
        if isinstance(data.get("q_hat"), list) and len(data["q_hat"]) > 0:
            q_hat = np.asarray(data["q_hat"], dtype=np.float32)
            probe.q_hat = q_hat

        # If caller supplied live cartridge vectors, score q_hat directly against them in 0.05 ms.
        if atomic_vecs is not None and len(atomic_vecs) > 0 and q_hat is not None:
            scale = float(np.clip(float(data.get("attn_scale", 10.0)), 1.0, 50.0))
            null_logit = float(data.get("null_logit", 0.0))
            vecs = atomic_vecs.astype(np.float32, copy=False)
            logits = (vecs @ q_hat) * scale
            all_logits = np.append(logits, np.float32(null_logit))
            shifted = all_logits - np.max(all_logits)
            exps = np.exp(shifted)
            probs = exps / np.maximum(np.sum(exps), 1e-12)
            probe.null_prob = float(probs[-1])
            slot_probs = probs[:-1]
            best_idx = int(np.argmax(slot_probs))
            probe.best_slot = best_idx
            probe.best_prob = float(slot_probs[best_idx])
        elif data.get("bank_loaded"):
            probe.null_prob = float(data.get("null_prob", 1.0))
            probe.best_slot = int(data.get("best_slot", -1))
            probe.best_prob = float(data.get("best_prob", 0.0))

        # ADR-003: Optional zero-extra-pass epistemic uncertainty probe on projected residual q_hat
        probe.effective_null_prob = probe.null_prob
        if self.uncertainty_probe is not None and q_hat is not None and q_hat.size == self.uncertainty_probe.dim:
            u = self.uncertainty_probe.score(q_hat)
            probe.uncertainty_score = round(u.raw_score, 4)
            probe.uncertainty_prob = round(u.uncertainty_prob, 4)
            probe.uncertainty_triggered = u.triggered
            probe_null = 1.0 - u.uncertainty_prob
            if probe.null_prob is not None:
                w = self.uncertainty_probe_weight
                probe.effective_null_prob = float(w * probe_null + (1.0 - w) * probe.null_prob)
            else:
                probe.effective_null_prob = float(probe_null)

        return probe
