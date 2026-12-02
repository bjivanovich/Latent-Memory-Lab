"""
ADR-003 Latent Residual Uncertainty Probe & Opening-Token Entropy Monitor.

Provides two zero-external-dependency runtime primitives validated in ADR-003:

1. `ResidualUncertaintyProbe`:
   A 768-dim linear epistemic uncertainty probe (`w_unc @ q_hat + b_unc`, <0.01 ms,
   zero extra forward pass) operating on the projected residual vector `q_hat` already
   produced by `llamAmpere-Ultra`'s `POST /qml/gate`.

2. `TokenEntropyMonitor`:
   Filters leading structural/reasoning control tokens (`<|message_model|>`,
   `<|content_thinking|>`, `<think>`, `<|channel>`, etc.) and computes opening
   content-token Shannon entropy from pre-sampling `logprobs` to drive selective
   Tier-2A -> Tier-3 escalation in `memory_proxy_server.py`.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


SCHEMA_VERSION = 1

STRUCTURAL_TOKEN_STRS = {
    "",
    "<think>",
    "</think>",
    "<thought>",
    "</thought>",
    "<|thought|>",
    "<|/thought|>",
    "<|channel>",
    "<channel|>",
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "thought",
    "analysis",
    "final",
}


def is_structural_token(tok_str: str) -> bool:
    """Return True if `tok_str` is a chat-template/reasoning control token or pure whitespace."""
    s = tok_str.strip()
    if s in STRUCTURAL_TOKEN_STRS:
        return True
    if (s.startswith("<|") and (s.endswith("|>") or s.endswith(">"))) or (
        s.startswith("<") and s.endswith("|>")
    ):
        return True
    return False


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


@dataclass(frozen=True)
class UncertaintyScore:
    raw_score: float
    uncertainty_prob: float
    triggered: bool
    threshold: float


class ResidualUncertaintyProbe:
    """
    Lightweight L2-regularized linear probe over the 768-dim projected residual `q_hat`.
    Higher `raw_score` / `uncertainty_prob` indicates higher epistemic uncertainty
    (query requires external project memory rather than pretraining knowledge).
    """

    def __init__(
        self,
        weights: np.ndarray,
        bias: float = 0.0,
        threshold: float = 0.50,
        temperature: float = 0.15,
        model_hint: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        w = np.asarray(weights, dtype=np.float32).reshape(-1)
        if w.size == 0:
            raise ValueError("ResidualUncertaintyProbe weights cannot be empty")
        self.weights: np.ndarray = w
        self.bias: float = float(bias)
        self.threshold: float = float(threshold)
        self.temperature: float = max(1e-3, float(temperature))
        self.model_hint: str = str(model_hint or "")
        self.metadata: Dict[str, Any] = dict(metadata or {})

    @property
    def dim(self) -> int:
        return int(self.weights.shape[0])

    def score(self, q_hat: Sequence[float] | np.ndarray) -> UncertaintyScore:
        vec = np.asarray(q_hat, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.weights.shape[0]:
            raise ValueError(
                f"q_hat dimension mismatch: got {vec.shape[0]}, expected {self.weights.shape[0]}"
            )
        raw = float(np.dot(self.weights, vec)) + self.bias
        prob = _sigmoid((raw - self.threshold) / self.temperature)
        return UncertaintyScore(
            raw_score=raw,
            uncertainty_prob=prob,
            triggered=(raw >= self.threshold),
            threshold=self.threshold,
        )

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: Sequence[int] | np.ndarray,
        l2_reg: float = 2.0,
        calibrate_threshold: bool = True,
        temperature: float = 0.15,
        model_hint: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "ResidualUncertaintyProbe":
        """Fit a deterministic closed-form ridge probe on `(X, y)` where `y in {0, 1}`."""
        X64 = np.asarray(X, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64).reshape(-1)
        if X64.ndim != 2 or X64.shape[0] != y64.shape[0] or X64.shape[0] < 4:
            raise ValueError("X must be 2D (N, D) with N >= 4 matching y")

        def _solve(Xm: np.ndarray, ym: np.ndarray) -> Tuple[np.ndarray, float]:
            X_aug = np.hstack([Xm, np.ones((Xm.shape[0], 1), dtype=np.float64)])
            d = X_aug.shape[1]
            eye = np.eye(d, dtype=np.float64)
            eye[-1, -1] = 0.0
            w_full = np.linalg.solve(X_aug.T @ X_aug + float(l2_reg) * eye, X_aug.T @ ym)
            return w_full[:-1], float(w_full[-1])

        w_final, b_final = _solve(X64, y64)
        thr = 0.50

        if calibrate_threshold and np.any(y64 == 0) and np.any(y64 == 1):
            # Calibrate threshold via stratified K-fold OOF maximizing Youden's J (TPR - FPR)
            pos_idx = np.where(y64 == 1)[0]
            neg_idx = np.where(y64 == 0)[0]
            n_folds = min(5, len(pos_idx), len(neg_idx))
            if n_folds >= 2:
                fold_ids = np.zeros(len(y64), dtype=np.int32)
                for k, idx in enumerate(pos_idx):
                    fold_ids[idx] = k % n_folds
                for k, idx in enumerate(neg_idx):
                    fold_ids[idx] = k % n_folds
                oof = np.zeros(len(y64), dtype=np.float64)
                for f in range(n_folds):
                    val_mask = fold_ids == f
                    wf, bf = _solve(X64[~val_mask], y64[~val_mask])
                    oof[val_mask] = X64[val_mask] @ wf + bf

                cand = np.unique(oof)
                best_j = -2.0
                best_thr = 0.50
                for c in cand:
                    tpr = float(np.mean(oof[pos_idx] >= c))
                    fpr = float(np.mean(oof[neg_idx] >= c))
                    j = tpr - fpr
                    if j > best_j:
                        best_j = j
                        best_thr = float(c)
                thr = best_thr

        meta = dict(metadata or {})
        meta.setdefault("n_samples", int(X64.shape[0]))
        meta.setdefault("l2_reg", float(l2_reg))
        return cls(
            weights=w_final.astype(np.float32),
            bias=b_final,
            threshold=thr,
            temperature=temperature,
            model_hint=model_hint,
            metadata=meta,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "dim": self.dim,
            "bias": round(self.bias, 8),
            "threshold": round(self.threshold, 8),
            "temperature": round(self.temperature, 8),
            "model_hint": self.model_hint,
            "metadata": self.metadata,
            "weights": [round(float(x), 7) for x in self.weights.tolist()],
        }

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=True), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "ResidualUncertaintyProbe":
        p = pathlib.Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        if int(data.get("schema_version", 0)) != SCHEMA_VERSION:
            raise ValueError(f"Unsupported uncertainty probe schema_version: {data.get('schema_version')}")
        return cls(
            weights=np.asarray(data["weights"], dtype=np.float32),
            bias=float(data.get("bias", 0.0)),
            threshold=float(data.get("threshold", 0.50)),
            temperature=float(data.get("temperature", 0.15)),
            model_hint=str(data.get("model_hint", "")),
            metadata=dict(data.get("metadata") or {}),
        )


def token_entropy_and_p1(tok_lp: Dict[str, Any]) -> Tuple[float, float, float]:
    """Compute Shannon entropy H(p), top-1 prob p1, and top1-top2 margin from one logprob entry."""
    top_lps = tok_lp.get("top_logprobs") or []
    probs: List[float] = []
    for item in top_lps:
        lp = float(item.get("logprob", -20.0))
        probs.append(math.exp(max(lp, -30.0)))
    if not probs:
        p1 = math.exp(max(float(tok_lp.get("logprob", -20.0)), -30.0))
        probs = [p1]

    total_p = sum(probs)
    if total_p < 1.0:
        probs.append(max(1e-9, 1.0 - total_p))
    else:
        probs = [p / total_p for p in probs]

    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    p1 = probs[0]
    p2 = probs[1] if len(probs) > 1 else 0.0
    return float(entropy), float(p1), float(max(0.0, p1 - p2))


@dataclass(frozen=True)
class EntropyWindowResult:
    n_content_tokens: int
    mean_entropy: float
    max_entropy: float
    first_entropy: float
    should_escalate: bool
    threshold: float


class TokenEntropyMonitor:
    """
    Stateful streaming/batch opening-token entropy monitor for Adaptive Tier-2A -> Tier-3
    escalation. Filters leading chat-template/thinking tokens before counting content tokens.
    """

    def __init__(
        self,
        threshold: float = 0.50,
        window_tokens: int = 12,
        min_content_tokens: int = 4,
    ) -> None:
        self.threshold = float(threshold)
        self.window_tokens = max(1, int(window_tokens))
        self.min_content_tokens = max(1, min(int(min_content_tokens), self.window_tokens))
        self._started = False
        self._entropies: List[float] = []

    @property
    def n_content_tokens(self) -> int:
        return len(self._entropies)

    @property
    def window_complete(self) -> bool:
        return len(self._entropies) >= self.window_tokens

    def feed_logprobs(self, content_lps: Sequence[Dict[str, Any]]) -> None:
        """Consume one or more OpenAI-style `logprobs.content` token entries."""
        for tok_lp in content_lps:
            if self.window_complete:
                break
            if not isinstance(tok_lp, dict):
                continue
            tok_str = str(tok_lp.get("token", ""))
            if not self._started:
                if is_structural_token(tok_str):
                    continue
                self._started = True
            if is_structural_token(tok_str):
                continue
            ent, _, _ = token_entropy_and_p1(tok_lp)
            self._entropies.append(ent)

    def evaluate(self, final: bool = False) -> EntropyWindowResult:
        n = len(self._entropies)
        if n == 0:
            return EntropyWindowResult(
                n_content_tokens=0,
                mean_entropy=0.0,
                max_entropy=0.0,
                first_entropy=0.0,
                should_escalate=False,
                threshold=self.threshold,
            )
        mean_ent = float(sum(self._entropies) / n)
        max_ent = float(max(self._entropies))
        first_ent = float(self._entropies[0])
        enough = (n >= self.min_content_tokens) or (final and n >= 1)
        escalate = bool(self.threshold > 0.0 and enough and mean_ent > self.threshold)
        return EntropyWindowResult(
            n_content_tokens=n,
            mean_entropy=round(mean_ent, 4),
            max_entropy=round(max_ent, 4),
            first_entropy=round(first_ent, 4),
            should_escalate=escalate,
            threshold=self.threshold,
        )
