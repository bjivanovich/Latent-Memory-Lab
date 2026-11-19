"""
Unit tests for Latent Memory Injection and Context Rotation.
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

    def test_qwen_moe_adapter_shapes(self):
        config = QwenMoEConfig()
        self.assertEqual(config.injection_target, "shared_residual_pre_router")
        self.assertEqual(config.d_model, 4096)

        adapter = LatentMemoryAdapter(d_model=config.d_model, d_c=config.canonical_dim)
        injector = LatentResidualInjector(adapter)

        h_inj = torch.randn(1, 2, config.d_model)
        mem = torch.randn(5, config.canonical_dim)

        h_mod, eff_alpha = injector.inject(h_inj, mem, layer_idx=config.injection_layer)
        self.assertEqual(h_mod.shape, (1, 2, 4096))
        self.assertGreater(eff_alpha, 0.0)

    def test_workflow_event_store_and_conversion(self):
        store = WorkflowEventStore(session_id="test_session")
        store.record_event("user_prompt", "Please refactor the memory subsystem.")
        store.record_event("agent_decision", "Decision: inject in residual stream layer 16.")
        store.record_event("tool_result", "Compilation succeeded with 0 errors.")

        self.assertEqual(len(store.events), 3)
        self.assertGreater(store.total_accumulated_tokens(), 0)

        canonical_records = store.to_canonical_memory_records()
        # Only agent_decision and tool_result are converted to canonical memory
        self.assertEqual(len(canonical_records), 2)
        self.assertEqual(canonical_records[0].tags, ["agent_decision"])
        self.assertEqual(canonical_records[1].tags, ["tool_result"])


if __name__ == "__main__":
    unittest.main()
