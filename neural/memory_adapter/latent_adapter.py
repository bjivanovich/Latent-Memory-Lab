"""
Latent Memory Adapter for multi-architecture zero-token residual memory injection.
Interfaces internal hidden states with UNME canonical memory (d_c=768) without adding
prompt tokens or consuming KV-cache slots.

Supported topologies:
- Qwen3.8-27B Dense Hybrid (d_model=5120, single residual trunk)
- Qwen3.8-Flash-Next / Gyro-Coder MoE (d_model=2560, 4 Gated Residual / HC branches)
- Inkling 2 Mini Looped MoE (d_model=2304, 3-pass looped core with pass-aware gating)
"""

import math
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.base import ModelMemorySpec
from neural.interfaces import BaseMemoryAdapter


class LatentMemoryAdapter(nn.Module, BaseMemoryAdapter):
    """
    Neural adapter for latent memory injection.
    Projects intermediate hidden states (d_model) to canonical space (d_c=768),
    computes scaled dot-product cross-attention over retrieved canonical memories in VRAM,
    and projects back to d_model for gated residual injection.

    Injection variants:
    - "shared" / "shared_pre_branch" / "prelude_exit": single W_o and scalar gate alpha.
    - "branch_conditioned": single W_o with num_branches learned per-branch gates.
    - "per_branch_independent": num_branches independent W_o projections with per-branch gates.
    - "single_pass": scalar gate applied only when loop_pass == target_loop_pass.
    - "pass_conditioned": single W_o with num_loop_passes learned per-pass gates.
    """

    def __init__(
        self,
        d_model: int = 5120,
        d_c: int = 768,
        num_branches: int = 1,
        num_loop_passes: int = 1,
        injection_variant: str = "shared",
        target_loop_pass: Optional[int] = None,
        init_gate_bias: float = -4.0,  # sigmoid(-4.0) ~ 0.018 (safe near-identity init)
        init_attn_scale: float = 12.0, # Cosine-similarity logit temperature for L2-normalized vectors
        init_null_logit: float = 0.0,  # Learnable null-memory slot logit for negative-control suppression
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_c = d_c
        self.num_branches = num_branches
        self.num_loop_passes = num_loop_passes
        self.injection_variant = injection_variant
        self.target_loop_pass = target_loop_pass

        # W_q: Projects hidden state to canonical query space
        self.w_q = nn.Linear(d_model, d_c, bias=False)

        # Learnable log-temperature for cosine-similarity cross-attention over unit vectors
        self.attn_logit_scale = nn.Parameter(
            torch.tensor(math.log(max(init_attn_scale, 1.0)), dtype=torch.float32)
        )
        # Learnable logit for an implicit zero-vector null memory slot (K+1)
        self.null_memory_logit = nn.Parameter(
            torch.tensor(float(init_null_logit), dtype=torch.float32)
        )

        # W_o: Projects attended memory representation back to model hidden dimension
        if num_branches > 1 and injection_variant == "per_branch_independent":
            self.w_o = None
            self.w_o_branches = nn.ModuleList(
                [nn.Linear(d_c, d_model, bias=False) for _ in range(num_branches)]
            )
        else:
            self.w_o = nn.Linear(d_c, d_model, bias=False)
            self.w_o_branches = None

        # Gate parameterization by topology variant
        self.gate_raw: Optional[nn.Parameter] = None
        self.branch_gates_raw: Optional[nn.Parameter] = None
        self.pass_gates_raw: Optional[nn.Parameter] = None

        if num_branches > 1 and injection_variant in ("branch_conditioned", "per_branch_independent"):
            self.branch_gates_raw = nn.Parameter(
                torch.full((num_branches,), init_gate_bias, dtype=torch.float32)
            )
        elif num_loop_passes > 1 and injection_variant == "pass_conditioned":
            self.pass_gates_raw = nn.Parameter(
                torch.full((num_loop_passes,), init_gate_bias, dtype=torch.float32)
            )
        else:
            self.gate_raw = nn.Parameter(
                torch.tensor([init_gate_bias], dtype=torch.float32)
            )

    @classmethod
    def from_model_config(
        cls,
        config: ModelMemorySpec,
        injection_variant: Optional[str] = None,
        target_loop_pass: Optional[int] = None,
        init_gate_bias: float = -4.0,
        init_attn_scale: float = 12.0,
        init_null_logit: float = 0.0,
    ) -> "LatentMemoryAdapter":
        """Builds an adapter matching a ModelMemorySpec instance."""
        variant = injection_variant or config.primary_injection_variant
        resolved_target_pass = target_loop_pass
        if resolved_target_pass is None and hasattr(config, "target_loop_pass"):
            resolved_target_pass = getattr(config, "target_loop_pass")
        return cls(
            d_model=config.d_model,
            d_c=config.canonical_dim,
            num_branches=config.num_branches,
            num_loop_passes=config.loop_passes,
            injection_variant=variant,
            target_loop_pass=resolved_target_pass,
            init_gate_bias=init_gate_bias,
            init_attn_scale=init_attn_scale,
            init_null_logit=init_null_logit,
        )

    @property
    def alpha(self) -> float:
        """Effective scalar gating coefficient bounded in [0, 1] for logging."""
        if self.gate_raw is not None:
            return float(torch.sigmoid(self.gate_raw).item())
        if self.branch_gates_raw is not None:
            return float(torch.sigmoid(self.branch_gates_raw).mean().item())
        if self.pass_gates_raw is not None:
            return float(torch.sigmoid(self.pass_gates_raw).mean().item())
        return 0.0

    @property
    def branch_alphas(self) -> Optional[torch.Tensor]:
        """Differentiable per-branch gating coefficients bounded in [0, 1]."""
        if self.branch_gates_raw is not None:
            return torch.sigmoid(self.branch_gates_raw)
        return None

    @property
    def pass_alphas(self) -> Optional[torch.Tensor]:
        """Differentiable per-loop-pass gating coefficients bounded in [0, 1]."""
        if self.pass_gates_raw is not None:
            return torch.sigmoid(self.pass_gates_raw)
        return None

    def should_inject_on_pass(self, loop_pass: Optional[int]) -> bool:
        """
        Determines whether injection is active for the given loop pass index.
        For single_pass looped models, non-target passes are skipped cleanly.
        """
        if self.injection_variant == "single_pass" and self.target_loop_pass is not None:
            if loop_pass is None:
                return True
            return loop_pass == self.target_loop_pass
        return True

    def _reduce_for_query(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Collapses multi-branch residual states (batch, seq, num_branches, d_model)
        into a canonical query trunk (batch, seq, d_model) via branch mean.
        Standard 3D hidden states (batch, seq, d_model) pass through unchanged.
        """
        if hidden_state.dim() == 4:
            if hidden_state.shape[2] != self.num_branches:
                raise ValueError(
                    f"Expected {self.num_branches} branches in dim 2, got shape {tuple(hidden_state.shape)}"
                )
            return hidden_state.mean(dim=2)
        if hidden_state.dim() == 3:
            return hidden_state
        raise ValueError(
            f"Unsupported hidden_state rank {hidden_state.dim()}; expected 3D (B, S, D) or 4D (B, S, branches, D)."
        )

    def project_query(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Projects hidden state to L2-normalized canonical query.
        hidden_state: (batch, seq, d_model) or (batch, seq, num_branches, d_model)
        Returns: (batch, seq, d_c)
        """
        query_trunk = self._reduce_for_query(hidden_state)
        q = self.w_q(query_trunk)
        return F.normalize(q, p=2, dim=-1)

    @property
    def effective_attn_scale(self) -> float:
        """Effective cosine-attention temperature scalar clamped to [1.0, 50.0]."""
        return float(self.attn_logit_scale.exp().clamp(min=1.0, max=50.0).item())

    @property
    def effective_null_logit(self) -> float:
        """Current null-memory slot logit."""
        return float(self.null_memory_logit.item())

    def _compute_attended_canonical(
        self,
        hidden_state: torch.Tensor,
        canonical_memories: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes cosine-scaled cross-attended canonical representation (batch, seq, d_c)
        with an implicit zero-vector null memory slot at index K.
        """
        q_c = self.project_query(hidden_state)  # (batch, seq, d_c)
        mem = canonical_memories.to(device=q_c.device, dtype=q_c.dtype)

        scale = self.attn_logit_scale.exp().clamp(min=1.0, max=50.0).to(device=q_c.device, dtype=q_c.dtype)
        scores = torch.matmul(q_c, mem.transpose(0, 1)) * scale  # (batch, seq, K)
        null_score = self.null_memory_logit.to(device=q_c.device, dtype=q_c.dtype).expand(
            scores.shape[0], scores.shape[1], 1
        )
        probs_ext = F.softmax(torch.cat([scores, null_score], dim=-1), dim=-1)  # (batch, seq, K + 1)
        attn_weights = probs_ext[..., :-1]  # Null slot contributes zero vector
        return torch.matmul(attn_weights, mem)  # (batch, seq, d_c)

    def _resolve_gate_tensor(
        self,
        hidden_state: torch.Tensor,
        loop_pass: Optional[int] = None,
    ) -> Tuple[torch.Tensor, float]:
        """
        Returns (differentiable_gate_tensor, scalar_alpha_for_logging) broadcastable
        to delta_h with autograd preserved.
        """
        dtype = hidden_state.dtype
        device = hidden_state.device

        if self.branch_gates_raw is not None:
            alphas = torch.sigmoid(self.branch_gates_raw).to(device=device, dtype=dtype)
            if hidden_state.dim() == 4:
                return alphas.view(1, 1, self.num_branches, 1), float(alphas.mean().item())
            mean_alpha = alphas.mean()
            return mean_alpha, float(mean_alpha.item())

        if self.pass_gates_raw is not None:
            idx = 0 if loop_pass is None else loop_pass
            if idx < 0 or idx >= self.num_loop_passes:
                raise ValueError(
                    f"loop_pass={idx} out of bounds for num_loop_passes={self.num_loop_passes}"
                )
            pass_alpha = torch.sigmoid(self.pass_gates_raw[idx]).to(device=device, dtype=dtype)
            return pass_alpha, float(pass_alpha.item())

        assert self.gate_raw is not None
        scalar_alpha = torch.sigmoid(self.gate_raw).to(device=device, dtype=dtype)
        return scalar_alpha, float(scalar_alpha.item())

    def compute_latent_memory_delta(
        self,
        hidden_state: torch.Tensor,
        canonical_memories: torch.Tensor,
        loop_pass: Optional[int] = None,
    ) -> Tuple[torch.Tensor, float]:
        """
        Computes ungated residual delta from retrieved canonical memories.
        canonical_memories: (K, d_c) where K is number of retrieved memories in VRAM.

        Zero-stall guarantee:
        If canonical_memories is empty (K=0) or loop_pass is inactive,
        returns zeros matching hidden_state shape and effective alpha = 0.0.
        """
        if (
            canonical_memories is None
            or canonical_memories.numel() == 0
            or canonical_memories.shape[0] == 0
            or not self.should_inject_on_pass(loop_pass)
        ):
            return torch.zeros_like(hidden_state), 0.0

        m_c = self._compute_attended_canonical(hidden_state, canonical_memories)

        if self.w_o_branches is not None:
            # Independent output projection per residual branch -> (batch, seq, num_branches, d_model)
            branch_deltas = torch.stack(
                [proj(m_c) for proj in self.w_o_branches], dim=2
            )
            delta_h = branch_deltas if hidden_state.dim() == 4 else branch_deltas.mean(dim=2)
        else:
            assert self.w_o is not None
            delta_trunk = self.w_o(m_c)  # (batch, seq, d_model)
            if hidden_state.dim() == 4:
                # Broadcast across branches (mirrors hc_combine scatter in qwen4exp.cpp)
                delta_h = delta_trunk.unsqueeze(2).expand(-1, -1, self.num_branches, -1)
            else:
                delta_h = delta_trunk

        _, effective_alpha = self._resolve_gate_tensor(hidden_state, loop_pass=loop_pass)
        return delta_h, effective_alpha

    def apply_residual_injection(
        self,
        hidden_state: torch.Tensor,
        canonical_memories: torch.Tensor,
        loop_pass: Optional[int] = None,
    ) -> Tuple[torch.Tensor, float]:
        """
        Applies gated residual injection with full autograd support through all gates
        (scalar gate_raw, per-branch branch_gates_raw, or per-pass pass_gates_raw).
        """
        if (
            canonical_memories is None
            or canonical_memories.numel() == 0
            or canonical_memories.shape[0] == 0
            or not self.should_inject_on_pass(loop_pass)
        ):
            return hidden_state, 0.0

        m_c = self._compute_attended_canonical(hidden_state, canonical_memories)

        if self.w_o_branches is not None:
            branch_deltas = torch.stack(
                [proj(m_c) for proj in self.w_o_branches], dim=2
            )
            delta_h = branch_deltas if hidden_state.dim() == 4 else branch_deltas.mean(dim=2)
        else:
            assert self.w_o is not None
            delta_trunk = self.w_o(m_c)
            if hidden_state.dim() == 4:
                delta_h = delta_trunk.unsqueeze(2)
            else:
                delta_h = delta_trunk

        gate_tensor, effective_alpha = self._resolve_gate_tensor(
            hidden_state, loop_pass=loop_pass
        )
        modified_hidden = hidden_state + (gate_tensor * delta_h)
        return modified_hidden, effective_alpha

    def forward(self, memory_inputs: Any) -> Any:
        """BaseMemoryAdapter abstract interface implementation."""
        if isinstance(memory_inputs, tuple) and len(memory_inputs) == 2:
            hidden_state, canonical_memories = memory_inputs
            return self.compute_latent_memory_delta(hidden_state, canonical_memories)
        if isinstance(memory_inputs, tuple) and len(memory_inputs) == 3:
            hidden_state, canonical_memories, loop_pass = memory_inputs
            return self.compute_latent_memory_delta(
                hidden_state, canonical_memories, loop_pass=loop_pass
            )
        raise ValueError(
            "Expected (hidden_state, canonical_memories[, loop_pass]) tuple as input."
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "d_model": self.d_model,
            "d_c": self.d_c,
            "num_branches": self.num_branches,
            "num_loop_passes": self.num_loop_passes,
            "injection_variant": self.injection_variant,
            "target_loop_pass": self.target_loop_pass,
            "alpha": self.alpha,
        }
