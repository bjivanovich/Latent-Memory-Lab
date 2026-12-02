"""
Offline multi-architecture adapter trainer for Qwen-Memory-Lab.
Runs 100% offline in PyTorch (CPU or GPU, 0 LLM VRAM) and supports two objectives:
1. teacher_student (primary for GGUF models in llamAmpere-Ultra):
   Minimizes MSE + cosine alignment between predicted residual delta and
   delta_h* = h_teacher_Linj - h_student_Linj (with delta_h* = 0 on negative controls),
   plus optional cross-attention supervision over the top-K VRAM memory slots.
2. surrogate (compatible with D:\\unme GradientCalibrationRecord):
   Minimizes -<g_inj, delta_h> + lambda_reg * ||delta_h||^2.

Supports Qwen3.8 Dense (single trunk), Qwen3.8 MoE (4 Gated Residual branches),
and Inkling 2 Mini (prelude_exit, single_pass, pass_conditioned).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import pathlib
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from safetensors.torch import save_file as save_safetensors

from models.base import ModelMemorySpec
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter


@dataclass
class DistillationSampleRecord:
    """
    Single offline training record pairing student/teacher hidden states (or g_inj)
    with the top-K canonical memory vectors retrieved into the VRAM buffer.
    Shapes:
    - Single trunk / looped: (d_model,)
    - Multi-branch HC:       (num_branches, d_model)
    - memory_vectors:        (K, d_c) float16
    """
    sample_id: str
    h_student_Lq: np.ndarray
    h_student_Linj: np.ndarray
    memory_vectors: np.ndarray
    h_teacher_Linj: Optional[np.ndarray] = None
    g_inj: Optional[np.ndarray] = None
    positive_count: int = 1
    is_negative_control: bool = False
    loop_pass: Optional[int] = None


@dataclass
class DistillationTrainerConfig:
    objective: str = "teacher_student"  # "teacher_student" or "surrogate"
    lr: float = 1e-3
    betas: Tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 1e-4
    lambda_reg: float = 1e-3
    lambda_cos: float = 0.25
    lambda_attn: float = 0.25
    lambda_neg_attn: float = 1.0
    batch_size: int = 32
    grad_clip: Optional[float] = 1.0
    device: str = "cpu"
    checkpoint_dir: str = "experiments/results/checkpoints"


@dataclass
class DistillationEpochMetrics:
    n_records: int = 0
    n_positive: int = 0
    n_negative: int = 0
    total_loss: float = 0.0
    total_mse: float = 0.0
    total_cosine_sim: float = 0.0
    total_attn_pos_prob: float = 0.0
    total_neg_null_prob: float = 0.0
    total_neg_delta_norm: float = 0.0
    total_pos_delta_norm: float = 0.0
    elapsed_seconds: float = 0.0

    @property
    def mean_loss(self) -> float:
        return self.total_loss / max(self.n_records, 1)

    @property
    def mean_mse(self) -> float:
        return self.total_mse / max(self.n_records, 1)

    @property
    def mean_cosine_sim(self) -> float:
        return self.total_cosine_sim / max(self.n_positive, 1)

    @property
    def mean_attn_pos_prob(self) -> float:
        return self.total_attn_pos_prob / max(self.n_positive, 1)

    @property
    def mean_neg_null_prob(self) -> float:
        return self.total_neg_null_prob / max(self.n_negative, 1)

    @property
    def mean_neg_delta_norm(self) -> float:
        return self.total_neg_delta_norm / max(self.n_negative, 1)

    @property
    def mean_pos_delta_norm(self) -> float:
        return self.total_pos_delta_norm / max(self.n_positive, 1)

    def to_dict(self) -> Dict[str, float]:
        return {
            "n_records": float(self.n_records),
            "n_positive": float(self.n_positive),
            "n_negative": float(self.n_negative),
            "mean_loss": self.mean_loss,
            "mean_mse": self.mean_mse,
            "mean_cosine_sim": self.mean_cosine_sim,
            "mean_attn_pos_prob": self.mean_attn_pos_prob,
            "mean_neg_null_prob": self.mean_neg_null_prob,
            "mean_pos_delta_norm": self.mean_pos_delta_norm,
            "mean_neg_delta_norm": self.mean_neg_delta_norm,
            "elapsed_seconds": self.elapsed_seconds,
        }


def _to_batched_hidden(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    Normalizes a single token hidden state to PyTorch batched form:
    - (d_model,)              -> (1, 1, d_model)
    - (num_branches, d_model) -> (1, 1, num_branches, d_model)
    """
    t = torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(device)
    if t.dim() == 1:
        return t.unsqueeze(0).unsqueeze(0)
    if t.dim() == 2:
        return t.unsqueeze(0).unsqueeze(0)
    raise ValueError(f"Expected 1D (d_model,) or 2D (branches, d_model) tensor, got shape {tuple(t.shape)}")


class ResidualDistillationTrainer:
    """
    Trains LatentMemoryAdapter offline using Teacher-Student residual distillation
    or gradient surrogate alignment across all Qwen-Memory-Lab model topologies.
    """

    def __init__(
        self,
        model_spec: ModelMemorySpec,
        adapter: LatentMemoryAdapter,
        config: Optional[DistillationTrainerConfig] = None,
    ) -> None:
        self.model_spec = model_spec
        self.config = config or DistillationTrainerConfig()
        self.device = torch.device(self.config.device)
        self.adapter = adapter.to(device=self.device, dtype=torch.float32)

        # Separate weight decay: regularize projection matrices, never decay gate logits
        proj_params: List[nn.Parameter] = [self.adapter.w_q.weight]
        if self.adapter.w_o is not None:
            proj_params.append(self.adapter.w_o.weight)
        if self.adapter.w_o_branches is not None:
            proj_params.extend(branch.weight for branch in self.adapter.w_o_branches)

        gate_params: List[nn.Parameter] = [
            self.adapter.attn_logit_scale,
            self.adapter.null_memory_logit,
        ]
        for g in (self.adapter.gate_raw, self.adapter.branch_gates_raw, self.adapter.pass_gates_raw):
            if g is not None:
                gate_params.append(g)

        self.optimizer = optim.AdamW(
            [
                {"params": proj_params, "weight_decay": self.config.weight_decay},
                {"params": gate_params, "weight_decay": 0.0},
            ],
            lr=self.config.lr,
            betas=self.config.betas,
        )
        self.global_step: int = 0
        self.checkpoint_dir = pathlib.Path(self.config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _forward_adapter_with_attention(
        self,
        h_lq: torch.Tensor,
        h_linj: torch.Tensor,
        v_mem: torch.Tensor,
        loop_pass: Optional[int],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Computes gated residual delta using h_lq for query projection and cross-attention,
        returning (delta_h_gated, attn_weights).
        """
        if v_mem.numel() == 0 or not self.adapter.should_inject_on_pass(loop_pass):
            return torch.zeros_like(h_linj), None

        q_c = self.adapter.project_query(h_lq)  # (1, 1, d_c)
        scale = self.adapter.attn_logit_scale.exp().clamp(min=1.0, max=50.0).to(
            device=q_c.device, dtype=q_c.dtype
        )
        scores = torch.matmul(q_c, v_mem.transpose(0, 1)) * scale  # (1, 1, K)
        null_score = self.adapter.null_memory_logit.to(device=q_c.device, dtype=q_c.dtype).view(1, 1, 1)
        probs_ext = F.softmax(torch.cat([scores, null_score], dim=-1), dim=-1)  # (1, 1, K + 1)
        attn_weights = probs_ext[..., :-1]        # (1, 1, K)
        m_c = torch.matmul(attn_weights, v_mem)   # (1, 1, d_c)

        if self.adapter.w_o_branches is not None:
            branch_deltas = torch.stack(
                [proj(m_c) for proj in self.adapter.w_o_branches], dim=2
            )
            delta_raw = branch_deltas if h_linj.dim() == 4 else branch_deltas.mean(dim=2)
        else:
            assert self.adapter.w_o is not None
            delta_trunk = self.adapter.w_o(m_c)
            delta_raw = delta_trunk.unsqueeze(2) if h_linj.dim() == 4 else delta_trunk

        gate_tensor, _ = self.adapter._resolve_gate_tensor(h_linj, loop_pass=loop_pass)
        delta_gated = gate_tensor * delta_raw
        return delta_gated, probs_ext.squeeze(0).squeeze(0)

    def _compute_loss(
        self,
        record: DistillationSampleRecord,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        h_lq = _to_batched_hidden(record.h_student_Lq, self.device)
        h_linj = _to_batched_hidden(record.h_student_Linj, self.device)
        v_mem = torch.from_numpy(
            np.asarray(record.memory_vectors, dtype=np.float32)
        ).to(self.device)

        delta_pred, probs_ext = self._forward_adapter_with_attention(
            h_lq=h_lq,
            h_linj=h_linj,
            v_mem=v_mem,
            loop_pass=record.loop_pass,
        )

        flat_pred = delta_pred.reshape(-1)
        reg_loss = self.config.lambda_reg * flat_pred.pow(2).mean()
        delta_norm = float(flat_pred.detach().norm().item())

        attn_pos_prob = 0.0
        neg_null_prob = 0.0
        attn_loss = torch.tensor(0.0, device=self.device)
        if probs_ext is not None and probs_ext.numel() >= 2:
            if record.is_negative_control:
                null_mass = probs_ext[-1].clamp(min=1e-7, max=1.0)
                neg_null_prob = float(null_mass.detach().item())
                if self.config.lambda_neg_attn > 0.0:
                    attn_loss = -self.config.lambda_neg_attn * torch.log(null_mass)
            elif record.positive_count > 0 and (probs_ext.numel() - 1) >= record.positive_count:
                pos_mass = probs_ext[: record.positive_count].sum().clamp(min=1e-7, max=1.0)
                attn_pos_prob = float(pos_mass.detach().item())
                if self.config.lambda_attn > 0.0:
                    attn_loss = -self.config.lambda_attn * torch.log(pos_mass)

        if self.config.objective == "surrogate":
            if record.g_inj is None:
                raise ValueError(f"Record '{record.sample_id}' missing g_inj for surrogate objective.")
            g_inj = _to_batched_hidden(record.g_inj, self.device).reshape(-1)
            alignment = torch.dot(g_inj, flat_pred)
            loss = -alignment + reg_loss + attn_loss
            cos_sim = float(
                F.cosine_similarity(flat_pred.unsqueeze(0), g_inj.unsqueeze(0), eps=1e-8)
                .detach()
                .item()
            )
            return loss, {
                "loss": float(loss.detach().item()),
                "mse": 0.0,
                "cosine_sim": cos_sim,
                "attn_pos_prob": attn_pos_prob,
                "neg_null_prob": neg_null_prob,
                "delta_norm": delta_norm,
            }

        # Primary objective: teacher_student residual distillation
        if record.is_negative_control:
            target_delta = torch.zeros_like(flat_pred)
            mse_loss = F.mse_loss(flat_pred, target_delta)
            loss = mse_loss + reg_loss + attn_loss
            cos_sim = 0.0
        else:
            if record.h_teacher_Linj is None:
                raise ValueError(
                    f"Record '{record.sample_id}' missing h_teacher_Linj for teacher_student objective."
                )
            h_teacher = _to_batched_hidden(record.h_teacher_Linj, self.device)
            target_delta = (h_teacher - h_linj).reshape(-1)
            mse_loss = F.mse_loss(flat_pred, target_delta)
            cos_tensor = F.cosine_similarity(
                flat_pred.unsqueeze(0), target_delta.unsqueeze(0), eps=1e-8
            ).squeeze(0)
            cos_loss = self.config.lambda_cos * (1.0 - cos_tensor)
            loss = mse_loss + cos_loss + reg_loss + attn_loss
            cos_sim = float(cos_tensor.detach().item())

        return loss, {
            "loss": float(loss.detach().item()),
            "mse": float(mse_loss.detach().item()),
            "cosine_sim": cos_sim,
            "attn_pos_prob": attn_pos_prob,
            "neg_null_prob": neg_null_prob,
            "delta_norm": delta_norm,
        }

    def train_step(self, record: DistillationSampleRecord) -> Dict[str, float]:
        """Executes a single optimization step on one DistillationSampleRecord."""
        self.adapter.train()
        self.optimizer.zero_grad()
        loss, stats = self._compute_loss(record)
        loss.backward()

        if self.config.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.adapter.parameters(), self.config.grad_clip)

        self.optimizer.step()
        self.global_step += 1
        return stats

    def _can_vectorize_batch(self, batch_records: List[DistillationSampleRecord]) -> bool:
        if (
            self.config.objective != "teacher_student"
            or self.adapter.w_o is None
            or self.adapter.pass_gates_raw is not None
            or self.adapter.injection_variant == "single_pass"
        ):
            return False
        if not batch_records:
            return False
        first_shape = batch_records[0].h_student_Lq.shape
        return len(first_shape) in (1, 2) and all(
            r.h_student_Lq.shape == first_shape and r.memory_vectors.shape[0] > 0
            for r in batch_records
        )

    def _run_vectorized_batch_ts(
        self,
        batch_records: List[DistillationSampleRecord],
        backward: bool,
    ) -> Dict[str, float]:
        """
        Vectorized mini-batch forward/backward for both single-trunk (B, d_model)
        and multi-branch HC (B, num_branches, d_model) teacher_student distillation,
        including learnable null-memory slot supervision on negative controls.
        """
        B = len(batch_records)
        d_c = self.adapter.d_c
        k_max = max(r.memory_vectors.shape[0] for r in batch_records)
        is_multi_branch = batch_records[0].h_student_Lq.ndim == 2

        h_lq_raw = torch.from_numpy(
            np.stack([r.h_student_Lq.astype(np.float32) for r in batch_records], axis=0)
        ).to(self.device)  # (B, d_model) or (B, branches, d_model)
        h_linj = torch.from_numpy(
            np.stack([r.h_student_Linj.astype(np.float32) for r in batch_records], axis=0)
        ).to(self.device)

        h_lq_trunk = h_lq_raw.mean(dim=1) if is_multi_branch else h_lq_raw  # (B, d_model)

        target_deltas = np.zeros(h_linj.shape, dtype=np.float32)
        v_mem = np.zeros((B, k_max, d_c), dtype=np.float32)
        mem_mask = np.zeros((B, k_max), dtype=np.bool_)
        pos_mask = np.zeros((B, k_max), dtype=np.float32)
        is_neg = np.zeros(B, dtype=np.bool_)
        has_pos_attn = np.zeros(B, dtype=np.bool_)

        for i, r in enumerate(batch_records):
            k = r.memory_vectors.shape[0]
            v_mem[i, :k] = r.memory_vectors.astype(np.float32)
            mem_mask[i, :k] = True
            if r.is_negative_control:
                is_neg[i] = True
            else:
                assert r.h_teacher_Linj is not None
                target_deltas[i] = r.h_teacher_Linj.astype(np.float32) - r.h_student_Linj.astype(np.float32)
                if r.positive_count > 0 and k >= r.positive_count:
                    pos_mask[i, : r.positive_count] = 1.0
                    has_pos_attn[i] = True

        target_t = torch.from_numpy(target_deltas).to(self.device)
        v_mem_t = torch.from_numpy(v_mem).to(self.device)          # (B, k_max, d_c)
        mem_mask_t = torch.from_numpy(mem_mask).to(self.device)    # (B, k_max)
        pos_mask_t = torch.from_numpy(pos_mask).to(self.device)    # (B, k_max)
        is_neg_t = torch.from_numpy(is_neg).to(self.device)        # (B,)
        has_pos_attn_t = torch.from_numpy(has_pos_attn).to(self.device)

        q_c = F.normalize(self.adapter.w_q(h_lq_trunk), p=2, dim=-1)  # (B, d_c)
        scale = self.adapter.attn_logit_scale.exp().clamp(min=1.0, max=50.0)
        scores = torch.bmm(v_mem_t, q_c.unsqueeze(-1)).squeeze(-1) * scale  # (B, k_max)
        scores = scores.masked_fill(~mem_mask_t, -1e9)
        null_col = self.adapter.null_memory_logit.expand(B, 1)
        probs_ext = F.softmax(torch.cat([scores, null_col], dim=-1), dim=-1)  # (B, k_max + 1)
        attn_weights = probs_ext[:, :-1]  # (B, k_max)
        null_probs = probs_ext[:, -1]     # (B,)
        m_c = torch.bmm(attn_weights.unsqueeze(1), v_mem_t).squeeze(1)  # (B, d_c)

        assert self.adapter.w_o is not None
        delta_trunk = self.adapter.w_o(m_c)  # (B, d_model)
        if is_multi_branch:
            if self.adapter.branch_gates_raw is not None:
                gate = torch.sigmoid(self.adapter.branch_gates_raw).view(1, -1, 1)
            else:
                assert self.adapter.gate_raw is not None
                gate = torch.sigmoid(self.adapter.gate_raw).view(1, 1, 1)
            delta_pred = gate * delta_trunk.unsqueeze(1)  # (B, branches, d_model)
        else:
            if self.adapter.branch_gates_raw is not None:
                gate = torch.sigmoid(self.adapter.branch_gates_raw).mean()
            else:
                assert self.adapter.gate_raw is not None
                gate = torch.sigmoid(self.adapter.gate_raw)
            delta_pred = gate * delta_trunk  # (B, d_model)

        flat_pred = delta_pred.reshape(B, -1)
        flat_target = target_t.reshape(B, -1)

        mse_per = (flat_pred - flat_target).pow(2).mean(dim=-1)      # (B,)
        reg_per = self.config.lambda_reg * flat_pred.pow(2).mean(dim=-1)
        cos_per = F.cosine_similarity(flat_pred, flat_target, dim=-1, eps=1e-8)
        cos_loss_per = torch.where(
            is_neg_t, torch.zeros_like(cos_per), self.config.lambda_cos * (1.0 - cos_per)
        )

        pos_mass = (attn_weights * pos_mask_t).sum(dim=-1).clamp(min=1e-7, max=1.0)
        null_mass = null_probs.clamp(min=1e-7, max=1.0)
        attn_loss_per = torch.where(
            is_neg_t,
            -self.config.lambda_neg_attn * torch.log(null_mass),
            torch.where(
                has_pos_attn_t,
                -self.config.lambda_attn * torch.log(pos_mass),
                torch.zeros_like(pos_mass),
            ),
        )

        loss_per = mse_per + cos_loss_per + reg_per + attn_loss_per
        total_loss = loss_per.mean()

        if backward:
            self.optimizer.zero_grad()
            total_loss.backward()
            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.adapter.parameters(), self.config.grad_clip)
            self.optimizer.step()
            self.global_step += 1

        norms = flat_pred.detach().norm(dim=-1)
        pos_sel = ~is_neg_t
        return {
            "n_records": B,
            "n_positive": int(pos_sel.sum().item()),
            "n_negative": int(is_neg_t.sum().item()),
            "sum_loss": float(loss_per.detach().sum().item()),
            "sum_mse": float(mse_per.detach().sum().item()),
            "sum_cos": float(cos_per.detach()[pos_sel].sum().item()) if pos_sel.any() else 0.0,
            "sum_attn_pos": float(pos_mass.detach()[has_pos_attn_t].sum().item()) if has_pos_attn_t.any() else 0.0,
            "sum_neg_null": float(null_mass.detach()[is_neg_t].sum().item()) if is_neg_t.any() else 0.0,
            "sum_pos_norm": float(norms[pos_sel].sum().item()) if pos_sel.any() else 0.0,
            "sum_neg_norm": float(norms[is_neg_t].sum().item()) if is_neg_t.any() else 0.0,
        }

    def train_epoch(
        self,
        records: List[DistillationSampleRecord],
        shuffle: bool = True,
    ) -> DistillationEpochMetrics:
        """Runs one full pass over records using vectorized or accumulated mini-batches."""
        t0 = time.perf_counter()
        metrics = DistillationEpochMetrics()
        if not records:
            return metrics

        self.adapter.train()
        order = list(range(len(records)))
        if shuffle and len(order) > 1:
            perm = torch.randperm(len(order)).tolist()
            order = [order[i] for i in perm]

        batch_size = max(1, min(self.config.batch_size, len(order)))
        for start in range(0, len(order), batch_size):
            batch_records = [records[idx] for idx in order[start : start + batch_size]]
            if self._can_vectorize_batch(batch_records):
                st = self._run_vectorized_batch_ts(batch_records, backward=True)
                metrics.n_records += st["n_records"]
                metrics.n_positive += st["n_positive"]
                metrics.n_negative += st["n_negative"]
                metrics.total_loss += st["sum_loss"]
                metrics.total_mse += st["sum_mse"]
                metrics.total_cosine_sim += st["sum_cos"]
                metrics.total_attn_pos_prob += st["sum_attn_pos"]
                metrics.total_neg_null_prob += st["sum_neg_null"]
                metrics.total_pos_delta_norm += st["sum_pos_norm"]
                metrics.total_neg_delta_norm += st["sum_neg_norm"]
                continue

            self.optimizer.zero_grad()
            scale = 1.0 / float(len(batch_records))
            for rec in batch_records:
                loss, stats = self._compute_loss(rec)
                (loss * scale).backward()

                metrics.n_records += 1
                metrics.total_loss += stats["loss"]
                metrics.total_mse += stats["mse"]
                if rec.is_negative_control:
                    metrics.n_negative += 1
                    metrics.total_neg_null_prob += stats["neg_null_prob"]
                    metrics.total_neg_delta_norm += stats["delta_norm"]
                else:
                    metrics.n_positive += 1
                    metrics.total_cosine_sim += stats["cosine_sim"]
                    metrics.total_attn_pos_prob += stats["attn_pos_prob"]
                    metrics.total_pos_delta_norm += stats["delta_norm"]

            if self.config.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.adapter.parameters(), self.config.grad_clip)
            self.optimizer.step()
            self.global_step += 1

        metrics.elapsed_seconds = time.perf_counter() - t0
        self.adapter.eval()
        return metrics

    @torch.no_grad()
    def evaluate(self, records: List[DistillationSampleRecord]) -> DistillationEpochMetrics:
        """Evaluates adapter without weight updates."""
        self.adapter.eval()
        t0 = time.perf_counter()
        metrics = DistillationEpochMetrics()
        if not records:
            return metrics

        if self._can_vectorize_batch(records):
            st = self._run_vectorized_batch_ts(records, backward=False)
            metrics.n_records = st["n_records"]
            metrics.n_positive = st["n_positive"]
            metrics.n_negative = st["n_negative"]
            metrics.total_loss = st["sum_loss"]
            metrics.total_mse = st["sum_mse"]
            metrics.total_cosine_sim = st["sum_cos"]
            metrics.total_attn_pos_prob = st["sum_attn_pos"]
            metrics.total_neg_null_prob = st["sum_neg_null"]
            metrics.total_pos_delta_norm = st["sum_pos_norm"]
            metrics.total_neg_delta_norm = st["sum_neg_norm"]
            metrics.elapsed_seconds = time.perf_counter() - t0
            return metrics

        for rec in records:
            _, stats = self._compute_loss(rec)
            metrics.n_records += 1
            metrics.total_loss += stats["loss"]
            metrics.total_mse += stats["mse"]
            if rec.is_negative_control:
                metrics.n_negative += 1
                metrics.total_neg_null_prob += stats["neg_null_prob"]
                metrics.total_neg_delta_norm += stats["delta_norm"]
            else:
                metrics.n_positive += 1
                metrics.total_cosine_sim += stats["cosine_sim"]
                metrics.total_attn_pos_prob += stats["attn_pos_prob"]
                metrics.total_pos_delta_norm += stats["delta_norm"]
        metrics.elapsed_seconds = time.perf_counter() - t0
        return metrics

    def export_safetensors_and_manifest(
        self,
        output_dir: str | pathlib.Path,
        adapter_id: str,
        eval_metrics: Optional[Dict[str, float]] = None,
    ) -> Tuple[pathlib.Path, pathlib.Path]:
        """
        Exports fp16 adapter weights in safetensors format plus a UNME transfer manifest
        conforming to docs/integration_with_unme/transfer_protocol.md.
        """
        out = pathlib.Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        weights_path = out / "adapter_weights.safetensors"
        manifest_path = out / "manifest.json"

        fp16_tensors: Dict[str, torch.Tensor] = {}
        for name, tensor in self.adapter.state_dict().items():
            # Keep gate logits, attention scale, and null logit in float32; projections in float16
            if "gate" in name or "scale" in name or "null" in name:
                fp16_tensors[name] = tensor.detach().cpu().to(torch.float32).contiguous()
            else:
                fp16_tensors[name] = tensor.detach().cpu().to(torch.float16).contiguous()

        save_safetensors(fp16_tensors, str(weights_path))

        manifest: Dict[str, Any] = {
            "adapter_id": adapter_id,
            "base_model": self.model_spec.to_manifest_base_model(),
            "injection_layer": self.model_spec.injection_layer,
            "query_layer": self.model_spec.query_layer,
            "injection_type": f"residual_add:{self.adapter.injection_variant}",
            "canonical_dim": self.adapter.d_c,
            "hidden_dim": self.adapter.d_model,
            "checkpoint_file": weights_path.name,
            "global_step": self.global_step,
            "effective_alpha": self.adapter.alpha,
            "metrics": eval_metrics or {},
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        return weights_path, manifest_path
