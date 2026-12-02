"""
Tests for multi-architecture specs, adapters, injectors, and topology-aware capture hooks.
Covers:
1. Qwen3.8-27B Dense Hybrid (qwen35)
2. Qwen3.8-Flash-Next / Gyro-Coder MoE with 4 Gated Residual branches (qwen4exp)
3. Inkling 2 Mini Looped Multimodal MoE with 3-pass shared loop core (inkling2_loop)
"""

import pathlib
import tempfile
import unittest
import numpy as np
import torch
import torch.nn as nn

from models import (
    InklingMiniConfig,
    QwenDenseConfig,
    QwenMoEConfig,
    get_model_config,
)
from neural.activation_capture import (
    CapturedActivationRecord,
    TopologyActivationCapture,
    TopologyGradientCapture,
    TopologyRuntimeHookManager,
)
from neural.injection.latent_injector import LatentResidualInjector
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter


class _ToyDenseLayer(nn.Module):
    """Minimal decoder layer returning a Qwen-style tuple (hidden_states, None)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor):
        return (h + 0.1 * torch.tanh(self.proj(h)), None)


class _ToyQwen38DenseModel(nn.Module):
    """Scaled-down reference topology for Qwen3.8-27B (single trunk, tuple outputs)."""

    def __init__(self, vocab_size: int = 32, d_model: int = 32, num_layers: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_ToyDenseLayer(d_model) for _ in range(num_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h, _ = layer(h)
        return self.lm_head(h)


class _ToyGatedResidualLayer(nn.Module):
    """
    Minimal Hyper-Connection / 4-branch Gated Residual layer mirroring qwen4exp.cpp:
    Input/Output shape: (batch, seq, num_branches, d_model).
    """

    def __init__(self, d_model: int, num_branches: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.branch_scatter = nn.Parameter(torch.linspace(0.7, 1.3, num_branches))

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        trunk = residual.mean(dim=2)
        block_out = 0.1 * torch.tanh(self.proj(trunk))
        w = self.branch_scatter.view(1, 1, -1, 1)
        return residual + block_out.unsqueeze(2) * w


class _ToyQwen38MoEModel(nn.Module):
    """Scaled-down reference topology for Qwen3.8-Flash-Next (4 HC residual branches)."""

    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 32,
        num_layers: int = 8,
        num_branches: int = 4,
    ) -> None:
        super().__init__()
        self.num_branches = num_branches
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_ToyGatedResidualLayer(d_model, num_branches) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        h = x.unsqueeze(2).expand(-1, -1, self.num_branches, -1).clone()
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h.mean(dim=2))


class _ToyLoopedLayer(nn.Module):
    """Minimal Inkling 2 decoder layer accepting optional inter-pass message."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.msg_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor, message: torch.Tensor | None = None) -> torch.Tensor:
        delta = 0.1 * torch.tanh(self.proj(h))
        if message is not None:
            delta = delta + 0.05 * torch.tanh(self.msg_proj(message))
        return h + delta


class _ToyInkling2LoopModel(nn.Module):
    """
    Scaled-down reference topology mirroring llamAmpere-Ultra inkling2-loop.cpp:
    - Prelude: layers [0, core_start) run once
    - Loop Core: layers [core_start, core_end) run loop_passes times with shared weights;
      each pass > 0 restarts from prelude output plus inter-pass message from previous pass
    - Coda: layers [core_end, num_layers) run once
    """

    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 24,
        num_layers: int = 8,
        core_start: int = 2,
        core_end: int = 6,
        loop_passes: int = 3,
    ) -> None:
        super().__init__()
        self.core_start = core_start
        self.core_end = core_end
        self.loop_passes = loop_passes
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_ToyLoopedLayer(d_model) for _ in range(num_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        cur = self.embed(input_ids)
        for il in range(0, self.core_start):
            cur = self.layers[il](cur)

        prelude = cur
        prev_pass_out = None
        for loop_pass in range(self.loop_passes):
            if loop_pass > 0:
                prev_pass_out = cur
                cur = prelude
            for ip in range(self.core_start, self.core_end):
                cur = self.layers[ip](cur, message=prev_pass_out)

        for il in range(self.core_end, len(self.layers)):
            cur = self.layers[il](cur)
        return self.lm_head(cur)


def _freeze_model(model: nn.Module) -> None:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


class TestMultiArchitectureSpecsAndCapture(unittest.TestCase):

    def test_model_registry_and_architectural_mappings(self):
        dense = get_model_config("qwen3.8-dense")
        moe = get_model_config("qwen3.8-moe")
        inkling = get_model_config("inkling-2-mini")

        self.assertIsInstance(dense, QwenDenseConfig)
        self.assertIsInstance(moe, QwenMoEConfig)
        self.assertIsInstance(inkling, InklingMiniConfig)

        # Verify llamAmpere-Ultra arch names
        self.assertEqual(dense.llamampere_arch, "qwen35")
        self.assertEqual(moe.llamampere_arch, "qwen4exp")
        self.assertEqual(inkling.llamampere_arch, "inkling2_loop")

        # Verify hybrid full-attention cadence (3x GDN + 1x Attention: layers 3, 7, 11, 15, ...)
        self.assertFalse(dense.is_full_attention_layer(14))
        self.assertTrue(dense.is_full_attention_layer(15))
        self.assertFalse(dense.is_full_attention_layer(16))
        self.assertTrue(moe.is_full_attention_layer(15))

        # Verify Inkling 2 Mini logical slot mapping matches inkling2-loop.cpp
        self.assertEqual(inkling.resolve_logical_layer(5, 0), 5)    # Prelude
        self.assertEqual(inkling.resolve_logical_layer(6, 0), 6)    # Loop pass 0 start
        self.assertEqual(inkling.resolve_logical_layer(17, 0), 17)  # Loop pass 0 end
        self.assertEqual(inkling.resolve_logical_layer(6, 1), 24)   # Loop pass 1 start
        self.assertEqual(inkling.resolve_logical_layer(17, 1), 35)  # Loop pass 1 end
        self.assertEqual(inkling.resolve_logical_layer(6, 2), 36)   # Loop pass 2 start
        self.assertEqual(inkling.resolve_logical_layer(17, 2), 47)  # Loop pass 2 end
        self.assertEqual(inkling.resolve_logical_layer(18, 0), 18)  # Coda

        # Verify fp16 footprint estimates
        self.assertAlmostEqual(dense.estimate_adapter_fp16_mb(), 15.73, places=2)
        self.assertAlmostEqual(moe.estimate_adapter_fp16_mb("shared_pre_branch"), 7.86, places=2)
        self.assertAlmostEqual(inkling.estimate_adapter_fp16_mb(), 7.08, places=2)
        self.assertGreater(
            moe.estimate_adapter_fp16_mb("per_branch_independent"),
            moe.estimate_adapter_fp16_mb("branch_conditioned"),
        )

    def test_multi_branch_adapter_and_autograd_flow(self):
        torch.manual_seed(7)
        for variant in ("branch_conditioned", "per_branch_independent"):
            adapter = LatentMemoryAdapter(
                d_model=32,
                d_c=16,
                num_branches=4,
                injection_variant=variant,
            )
            # Assign distinct gate biases so each branch receives distinct modulation
            with torch.no_grad():
                adapter.branch_gates_raw.copy_(torch.tensor([-3.0, -1.0, 0.5, 2.0]))

            injector = LatentResidualInjector(adapter)
            h_4d = torch.randn(1, 3, 4, 32)
            mem = torch.randn(5, 16)

            h_mod, eff_alpha = injector.inject(h_4d, mem, layer_idx=4)
            self.assertEqual(h_mod.shape, (1, 3, 4, 32))
            self.assertGreater(eff_alpha, 0.0)

            # Different branches must receive different delta norms
            deltas = (h_mod - h_4d).detach().norm(dim=-1).mean(dim=(0, 1))
            self.assertGreater(float(deltas[3]), float(deltas[0]))

            # Verify autograd reaches both projection matrices and branch_gates_raw
            loss = h_mod.pow(2).sum()
            loss.backward()
            self.assertIsNotNone(adapter.w_q.weight.grad)
            self.assertIsNotNone(adapter.branch_gates_raw.grad)
            self.assertGreater(float(adapter.branch_gates_raw.grad.abs().sum()), 0.0)

    def test_looped_adapter_single_pass_and_pass_conditioned(self):
        torch.manual_seed(11)
        h = torch.randn(1, 3, 24)
        mem = torch.randn(4, 16)

        # 1. single_pass injects ONLY on target_loop_pass=1
        adapter_single = LatentMemoryAdapter(
            d_model=24,
            d_c=16,
            num_loop_passes=3,
            injection_variant="single_pass",
            target_loop_pass=1,
        )
        injector_single = LatentResidualInjector(adapter_single)

        h_p0, a0 = injector_single.inject(h, mem, layer_idx=4, loop_pass=0)
        h_p1, a1 = injector_single.inject(h, mem, layer_idx=4, loop_pass=1)
        h_p2, a2 = injector_single.inject(h, mem, layer_idx=4, loop_pass=2)

        self.assertEqual(a0, 0.0)
        self.assertTrue(torch.equal(h, h_p0))
        self.assertGreater(a1, 0.0)
        self.assertFalse(torch.equal(h, h_p1))
        self.assertEqual(a2, 0.0)
        self.assertTrue(torch.equal(h, h_p2))

        # 2. pass_conditioned applies distinct differentiable gates per pass
        adapter_cond = LatentMemoryAdapter(
            d_model=24,
            d_c=16,
            num_loop_passes=3,
            injection_variant="pass_conditioned",
        )
        with torch.no_grad():
            adapter_cond.pass_gates_raw.copy_(torch.tensor([-3.0, 0.0, 2.0]))
        injector_cond = LatentResidualInjector(adapter_cond)

        _, alpha_p0 = injector_cond.inject(h, mem, layer_idx=4, loop_pass=0)
        h_mod_p2, alpha_p2 = injector_cond.inject(h, mem, layer_idx=4, loop_pass=2)
        self.assertGreater(alpha_p2, alpha_p0)

        h_mod_p2.pow(2).sum().backward()
        self.assertIsNotNone(adapter_cond.pass_gates_raw.grad)
        self.assertEqual(float(adapter_cond.pass_gates_raw.grad[0]), 0.0)
        self.assertGreater(float(adapter_cond.pass_gates_raw.grad[2].abs()), 0.0)

    def test_qwen38_dense_gradient_capture_and_npz_roundtrip(self):
        torch.manual_seed(13)
        model = _ToyQwen38DenseModel(vocab_size=32, d_model=32, num_layers=8)
        _freeze_model(model)
        spec = QwenDenseConfig(d_model=32, num_layers=8, effective_layers=8, query_layer=2, injection_layer=3)

        input_ids = torch.tensor([[1, 5, 9, 12]])
        targets = torch.tensor([[5, 9, 12, 3]])

        with TopologyGradientCapture(
            model_layers=model.layers,
            model_spec=spec,
            model=model,
        ) as cap:
            logits = model(input_ids)
            loss = nn.functional.cross_entropy(logits.view(-1, 32), targets.view(-1))
            loss.backward()
            record = cap.get_record(
                token_ids=input_ids[0].numpy(),
                record_index=0,
                loss_val=loss.item(),
            )

        self.assertTrue(record.has_gradient)
        self.assertEqual(record.h_Lq.shape, (4, 32))
        self.assertEqual(record.h_Linj.shape, (4, 32))
        self.assertEqual(record.g_inj.shape, (4, 32))
        self.assertGreater(float(np.abs(record.g_inj.astype(np.float32)).sum()), 0.0)
        self.assertTrue(record.metadata["injection_is_full_attention"])

        # Base LLM parameters remain frozen with no accumulated gradients
        for p in model.parameters():
            self.assertIsNone(p.grad)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = record.save_npz(pathlib.Path(tmpdir) / "dense_rec.npz")
            loaded = CapturedActivationRecord.load_npz(saved_path)
            self.assertTrue(loaded.has_gradient)
            self.assertEqual(loaded.llamampere_arch, "qwen35")
            np.testing.assert_array_equal(loaded.h_Linj, record.h_Linj)
            np.testing.assert_array_equal(loaded.g_inj, record.g_inj)

    def test_qwen38_moe_4branch_gradient_capture_and_live_injection(self):
        torch.manual_seed(17)
        model = _ToyQwen38MoEModel(vocab_size=32, d_model=32, num_layers=8, num_branches=4)
        _freeze_model(model)
        spec = QwenMoEConfig(d_model=32, num_layers=8, effective_layers=8, query_layer=2, injection_layer=3)

        input_ids = torch.tensor([[2, 4, 6]])
        targets = torch.tensor([[4, 6, 8]])

        with TopologyGradientCapture(
            model_layers=model.layers,
            model_spec=spec,
            model=model,
        ) as cap:
            logits = model(input_ids)
            loss = nn.functional.cross_entropy(logits.view(-1, 32), targets.view(-1))
            loss.backward()
            record = cap.get_record(token_ids=input_ids[0].numpy(), loss_val=loss.item())

        self.assertTrue(record.is_multi_branch)
        self.assertEqual(record.branch_count, 4)
        self.assertEqual(record.h_Linj.shape, (3, 4, 32))
        self.assertEqual(record.g_inj.shape, (3, 4, 32))
        self.assertGreater(float(np.abs(record.g_inj.astype(np.float32)).sum()), 0.0)

        # UNME compatibility payload reduces 4 branches -> 2D (seq, d_model)
        unme_payload = record.to_unme_payload(reduce_branches=True)
        self.assertEqual(unme_payload["h_Linj"].shape, (3, 32))
        self.assertEqual(unme_payload["g_inj"].shape, (3, 32))

        # Live runtime injection across 4 branches changes model output vs zero-stall baseline
        adapter = LatentMemoryAdapter(
            d_model=32, d_c=16, num_branches=4, injection_variant="branch_conditioned"
        )
        injector = LatentResidualInjector(adapter)
        with TopologyRuntimeHookManager(
            model_layers=model.layers,
            injector=injector,
            model_spec=spec,
            model=model,
            injection_layer=3,
        ) as mgr:
            with torch.no_grad():
                mgr.clear_memory_buffer()
                out_empty = model(input_ids)
                self.assertEqual(mgr.last_alpha, 0.0)

                mgr.set_memory_buffer(torch.randn(3, 16))
                out_injected = model(input_ids)
                self.assertGreater(mgr.last_alpha, 0.0)
                self.assertFalse(torch.allclose(out_empty, out_injected))

    def test_inkling2_loop_prelude_and_loop_core_capture_and_injection(self):
        torch.manual_seed(23)
        model = _ToyInkling2LoopModel(
            vocab_size=32, d_model=24, num_layers=8, core_start=2, core_end=6, loop_passes=3
        )
        _freeze_model(model)

        # Scaled InklingMiniConfig matching the toy model (prelude 0..1, core 2..5, coda 6..7)
        spec = InklingMiniConfig(
            d_model=24,
            num_layers=8,
            effective_layers=16,
            prelude_range=(0, 2),
            loop_core_range=(2, 6),
            coda_range=(6, 8),
            loop_passes=3,
            query_layer=1,
            injection_layer=1,
            target_loop_pass=1,
        )

        input_ids = torch.tensor([[3, 7, 11]])
        targets = torch.tensor([[7, 11, 15]])

        # Case A: Prelude exit (L_q == L_inj == 1) captures both h_Lq and h_Linj + gradient
        with TopologyGradientCapture(
            model_layers=model.layers,
            model_spec=spec,
            model=model,
            query_layer=1,
            injection_layer=1,
        ) as cap_prelude:
            logits = model(input_ids)
            loss = nn.functional.cross_entropy(logits.view(-1, 32), targets.view(-1))
            loss.backward()
            rec_prelude = cap_prelude.get_record(token_ids=input_ids[0].numpy(), loss_val=loss.item())

        self.assertEqual(rec_prelude.logical_injection_slot, 1)
        self.assertEqual(rec_prelude.h_Lq.shape, (3, 24))
        self.assertEqual(rec_prelude.g_inj.shape, (3, 24))
        self.assertGreater(float(np.abs(rec_prelude.g_inj.astype(np.float32)).sum()), 0.0)

        # Case B: Loop Core (physical_layer=4 executed 3 times) captures EXACTLY pass 1 without overwrite
        with TopologyGradientCapture(
            model_layers=model.layers,
            model_spec=spec,
            model=model,
            query_layer=4,
            injection_layer=4,
            query_loop_pass=1,
            injection_loop_pass=1,
        ) as cap_loop:
            logits = model(input_ids)
            loss = nn.functional.cross_entropy(logits.view(-1, 32), targets.view(-1))
            loss.backward()
            rec_loop = cap_loop.get_record(token_ids=input_ids[0].numpy(), loss_val=loss.item())
            all_passes = cap_loop.get_pass_activations()

        # Verify all 3 passes of layer 4 ran and produced distinct hidden states
        self.assertIn((4, 0), all_passes)
        self.assertIn((4, 1), all_passes)
        self.assertIn((4, 2), all_passes)
        self.assertFalse(np.array_equal(all_passes[(4, 0)], all_passes[(4, 1)]))
        self.assertFalse(np.array_equal(all_passes[(4, 1)], all_passes[(4, 2)]))

        # Captured record MUST match pass 1, NOT pass 2
        np.testing.assert_array_equal(rec_loop.h_Linj, all_passes[(4, 1)])
        self.assertEqual(rec_loop.injection_loop_pass, 1)
        # Logical slot for core_start=2, core_end=6, n_phys=8, pass=1, ip=4 -> 8 + 0*4 + (4-2) = 10
        self.assertEqual(rec_loop.logical_injection_slot, 10)
        self.assertGreater(float(np.abs(rec_loop.g_inj.astype(np.float32)).sum()), 0.0)

        # Case C: Live runtime hook manager in single_pass mode injects ONLY on pass 1
        adapter_loop = LatentMemoryAdapter(
            d_model=24,
            d_c=16,
            num_loop_passes=3,
            injection_variant="single_pass",
            target_loop_pass=1,
        )
        injector_loop = LatentResidualInjector(adapter_loop)
        mem = torch.randn(4, 16)

        with TopologyRuntimeHookManager(
            model_layers=model.layers,
            injector=injector_loop,
            model_spec=spec,
            model=model,
            injection_layer=4,
        ) as mgr:
            mgr.set_memory_buffer(mem)
            with torch.no_grad():
                out1 = model(input_ids)
                pass_alphas_1 = mgr.last_pass_alphas
                # Second forward pass must auto-reset pass counter via root pre-hook
                out2 = model(input_ids)
                pass_alphas_2 = mgr.last_pass_alphas

        self.assertEqual(pass_alphas_1[0], 0.0)
        self.assertGreater(pass_alphas_1[1], 0.0)
        self.assertEqual(pass_alphas_1[2], 0.0)
        self.assertEqual(pass_alphas_1, pass_alphas_2)
        self.assertTrue(torch.allclose(out1, out2))


if __name__ == "__main__":
    unittest.main()
