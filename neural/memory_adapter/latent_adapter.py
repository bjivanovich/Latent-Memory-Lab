"""
Latent Memory Adapter for Qwen models.
Directly interfaces internal hidden states with UNME canonical memory (768-dim)
without adding any text tokens to the prompt context.
Supports Qwen3.8-27B (d_model=5120) and Gyro-Coder / Flash-Next (d_model=2560, 4 Gated Residual branches).
"""

from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from neural.interfaces import BaseMemoryAdapter


class LatentMemoryAdapter(nn.Module, BaseMemoryAdapter):
    """
    Neural adapter for latent memory injection.
    Projects LLM intermediate hidden states (d_model) to canonical space (d_c=768),
    computes cross-attention against retrieved canonical memories in VRAM,
    and projects the result back to d_model for residual injection.

    Supports:
    - Standard single residual trunk (e.g. Qwen3.8-27B, d_model=5120, num_branches=1)
    - Multi-branch Gated Residual (e.g. Gyro-Coder, d_model=2560, num_branches=4)
    """

    def __init__(
        self,
        d_model: int = 5120,
        d_c: int = 768,
        num_branches: int = 1,
        injection_variant: str = "shared",  # "shared" or "branch_conditioned"
        init_gate_bias: float = -4.0,       # sigmoid(-4.0) ~ 0.018 (safe baseline init)
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_c = d_c
        self.num_branches = num_branches
        self.injection_variant = injection_variant

        # W_q: Projects hidden state to canonical query space
        self.w_q = nn.Linear(d_model, d_c, bias=False)

        # W_o: Projects attended memory representation back to model hidden dimension
        self.w_o = nn.Linear(d_c, d_model, bias=False)

        if num_branches > 1 and injection_variant == "branch_conditioned":
            # Per-branch learned gating for models with Gated Residual branches (Gyro-Coder)
            self.branch_gates_raw = nn.Parameter(
                torch.full((num_branches,), init_gate_bias, dtype=torch.float32)
            )
            self.gate_raw = None
        else:
            # Single scalar gate
            self.gate_raw = nn.Parameter(torch.tensor([init_gate_bias], dtype=torch.float32))
            self.branch_gates_raw = None

    @property
    def alpha(self) -> float:
        """Effective scalar gating coefficient bounded in [0, 1]."""
        if self.gate_raw is not None:
            return float(torch.sigmoid(self.gate_raw).item())
        elif self.branch_gates_raw is not None:
            return float(torch.sigmoid(self.branch_gates_raw).mean().item())
        return 0.0

    @property
    def branch_alphas(self) -> Optional[torch.Tensor]:
        """Per-branch effective gating coefficients bounded in [0, 1]."""
        if self.branch_gates_raw is not None:
            return torch.sigmoid(self.branch_gates_raw)
        return None

    def project_query(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Projects hidden state to L2-normalized canonical query.
        hidden_state: (batch, seq, d_model)
        Returns: (batch, seq, d_c)
        """
        q = self.w_q(hidden_state)
        return F.normalize(q, p=2, dim=-1)

    def compute_latent_memory_delta(
        self,
        hidden_state: torch.Tensor,
        canonical_memories: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """
        Computes residual delta from retrieved canonical memories.
        canonical_memories: (K, d_c) where K is number of retrieved memories in VRAM.

        Zero-stall guarantee:
        If canonical_memories is empty (K=0), returns zeros and effective alpha = 0.0.
        """
        if canonical_memories is None or canonical_memories.numel() == 0 or canonical_memories.shape[0] == 0:
            return torch.zeros_like(hidden_state), 0.0

        # 1. Project query
        q_c = self.project_query(hidden_state)  # (batch, seq, d_c)

        # 2. Scaled dot-product cross-attention over memory slots
        # q_c: (batch, seq, d_c), K_mem: (K, d_c) -> scores: (batch, seq, K)
        scale = 1.0 / (self.d_c ** 0.5)
        scores = torch.matmul(q_c, canonical_memories.transpose(0, 1)) * scale
        attn_weights = F.softmax(scores, dim=-1)  # (batch, seq, K)

        # 3. Aggregate memory representations: M = attn_weights @ V_mem
        m_c = torch.matmul(attn_weights, canonical_memories)  # (batch, seq, d_c)

        # 4. Project back to LLM residual dimension: delta_h = W_o(M)
        delta_h = self.w_o(m_c)  # (batch, seq, d_model)

        effective_alpha = self.alpha
        return delta_h, effective_alpha

    def forward(self, memory_inputs: Any) -> Any:
        """BaseMemoryAdapter abstract interface implementation."""
        if isinstance(memory_inputs, tuple) and len(memory_inputs) == 2:
            hidden_state, canonical_memories = memory_inputs
            return self.compute_latent_memory_delta(hidden_state, canonical_memories)
        raise ValueError("Expected (hidden_state, canonical_memories) tuple as input.")

    def get_config(self) -> Dict[str, Any]:
        return {
            "d_model": self.d_model,
            "d_c": self.d_c,
            "num_branches": self.num_branches,
            "injection_variant": self.injection_variant,
            "alpha": self.alpha,
        }
