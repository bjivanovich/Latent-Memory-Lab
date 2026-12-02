"""
Two-Stage Latent-Triggered Hybrid Memory Router (ADR-001).

Stage 1 (Zero-Token Latent Trigger & Selection):
  Uses the trained W_q + attn_logit_scale + null_memory_logit inside layer L_q
  to decide whether external memory is required (p_null < null_threshold) and
  which memory slot k in [0..K-1] best matches the internal hidden state h_Lq.

Stage 2 (Triggered Exact-Fidelity Delivery):
  - If not triggered (p_null >= null_threshold): zero extra tokens, zero KV cost.
  - If triggered: returns ONLY the winning top-1 memory record for exact KV-state
    splicing or minimal top-1 prefix injection (eliminating distractors and full-history bloat).
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence
import torch
import torch.nn.functional as F

from neural.memory_adapter.latent_adapter import LatentMemoryAdapter


@dataclass(frozen=True)
class RoutingDecision:
    """Output of Stage 1 latent memory gating and selection."""
    triggered: bool
    selected_slot: Optional[int]
    selected_prob: float
    null_prob: float
    slot_probs: List[float]
    selected_text: Optional[str] = None


class LatentMemoryRouter:
    """
    Wraps a trained LatentMemoryAdapter to perform zero-token gating and top-1
    memory slot selection directly from an LLM's intermediate hidden state h_Lq.
    """

    def __init__(
        self,
        adapter: LatentMemoryAdapter,
        null_threshold: float = 0.5,
    ) -> None:
        self.adapter = adapter
        self.null_threshold = null_threshold

    @torch.no_grad()
    def route(
        self,
        hidden_state: torch.Tensor,
        canonical_memories: torch.Tensor,
        candidate_texts: Optional[Sequence[str]] = None,
    ) -> RoutingDecision:
        """
        Evaluates h_Lq against K canonical memory vectors plus the learned null slot.
        hidden_state: (1, 1, d_model), (1, 1, branches, d_model), (d_model,), or (branches, d_model)
        canonical_memories: (K, d_c)
        """
        if canonical_memories is None or canonical_memories.numel() == 0 or canonical_memories.shape[0] == 0:
            return RoutingDecision(
                triggered=False,
                selected_slot=None,
                selected_prob=0.0,
                null_prob=1.0,
                slot_probs=[],
                selected_text=None,
            )

        h = hidden_state
        if h.dim() == 1:
            h = h.unsqueeze(0).unsqueeze(0)
        elif h.dim() == 2:
            # Treat 2D as (branches, d_model) for multi-branch HC models
            h = h.unsqueeze(0).unsqueeze(0)

        q_c = self.adapter.project_query(h)[0, -1]  # (d_c,)
        mem = canonical_memories.to(device=q_c.device, dtype=q_c.dtype)  # (K, d_c)
        scale = self.adapter.attn_logit_scale.exp().clamp(min=1.0, max=50.0).to(
            device=q_c.device, dtype=q_c.dtype
        )
        scores = torch.matmul(mem, q_c) * scale  # (K,)
        null_score = self.adapter.null_memory_logit.to(device=q_c.device, dtype=q_c.dtype).view(1)
        probs_ext = F.softmax(torch.cat([scores, null_score], dim=0), dim=0)  # (K + 1,)

        null_prob = float(probs_ext[-1].item())
        slot_probs_t = probs_ext[:-1]
        best_idx = int(torch.argmax(slot_probs_t).item())
        best_prob = float(slot_probs_t[best_idx].item())
        triggered = null_prob < self.null_threshold

        selected_text: Optional[str] = None
        if triggered and candidate_texts is not None and best_idx < len(candidate_texts):
            selected_text = str(candidate_texts[best_idx])

        return RoutingDecision(
            triggered=triggered,
            selected_slot=best_idx if triggered else None,
            selected_prob=best_prob,
            null_prob=null_prob,
            slot_probs=[float(p) for p in slot_probs_t.tolist()],
            selected_text=selected_text,
        )
