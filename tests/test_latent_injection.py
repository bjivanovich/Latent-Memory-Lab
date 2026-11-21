"""
Unit tests for Latent Memory Injection and Context Rotation.
Supports Qwen3.8-27B (d_model=5120) and Gyro-Coder / Flash-Next (d_model=2560, 4 Gated Residual branches).
"""

import unittest
import torch
from models.qwen_dense.config import QwenDenseConfig
from models.qwen_moe.config import QwenMoEConfig
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter
from neural.injection.latent_injector import LatentResidualInjector
from memory.store.workflow_event_store import WorkflowEventStore


class TestLatentInjection(unittest.TestCase):

    def test_qwen_dense_adapter_shapes_and_zero_stall(self):
        config = QwenDenseConfig()
        adapter = LatentMemoryAdapter(d_model=config.d_model, d_c=config.canonical_dim)
        injector = LatentResidualInjector(adapter)

        # Batch 1, Sequence 4, Dimension d_model (5120)
        h_inj = torch.randn(1, 4, config.d_model)

        # Test Zero-Stall with empty memory buffer (K=0)
        empty_mem = torch.empty(0, config.canonical_dim)
        h_mod, eff_alpha = injector.inject(h_inj, empty_mem, layer_idx=config.injection_layer)

        self.assertEqual(eff_alpha, 0.0)
        self.assertTrue(torch.equal(h_inj, h_mod))

        # Test with retrieved memories (K=3)
        retrieved_mem = torch.randn(3, config.canonical_dim)
        h_mod_active, eff_alpha_active = injector.inject(h_inj, retrieved_mem, layer_idx=config.injection_layer)

        self.assertGreater(eff_alpha_active, 0.0)
        self.assertEqual(h_mod_active.shape, h_inj.shape)
        # Should be modulated but close to original due to small initial alpha
        self.assertFalse(torch.equal(h_inj, h_mod_active))

    def test_qwen_moe_adapter_shapes_and_branch_conditioning(self):
        config = QwenMoEConfig()
        self.assertEqual(config.d_model, 2560)
        self.assertEqual(config.gated_residual_branches, 4)

        # 1. Test shared pre-branch injection
        adapter_shared = LatentMemoryAdapter(
            d_model=config.d_model,
            d_c=config.canonical_dim,
            num_branches=config.gated_residual_branches,
            injection_variant="shared_pre_branch"
        )
        injector_shared = LatentResidualInjector(adapter_shared)

        h_inj = torch.randn(1, 2, config.d_model)
        mem = torch.randn(5, config.canonical_dim)

        h_mod, eff_alpha = injector_shared.inject(h_inj, mem, layer_idx=config.injection_layer)
        self.assertEqual(h_mod.shape, (1, 2, 2560))
        self.assertGreater(eff_alpha, 0.0)

        # 2. Test branch conditioned adapter
        adapter_branch = LatentMemoryAdapter(
            d_model=config.d_model,
            d_c=config.canonical_dim,
            num_branches=config.gated_residual_branches,
            injection_variant="branch_conditioned"
        )
        self.assertIsNotNone(adapter_branch.branch_alphas)
        self.assertEqual(adapter_branch.branch_alphas.shape[0], 4)
        self.assertGreater(adapter_branch.alpha, 0.0)

    def test_workflow_event_store_and_conversion(self):
        store = WorkflowEventStore(session_id="test_session")
        store.record_event("user_prompt", "Please refactor the memory subsystem.")
        store.record_event("agent_decision", "Decision: inject in residual stream layer 16.")
        store.record_event("tool_result", "Compilation succeeded with 0 errors.")

        self.assertEqual(len(store.events), 3)
        self.assertGreater(store.total_accumulated_tokens(), 0)

        canonical_records = store.to_canonical_memory_records()
        self.assertEqual(len(canonical_records), 2)
        self.assertEqual(canonical_records[0].tags, ["agent_decision"])
        self.assertEqual(canonical_records[1].tags, ["tool_result"])


if __name__ == "__main__":
    unittest.main()
