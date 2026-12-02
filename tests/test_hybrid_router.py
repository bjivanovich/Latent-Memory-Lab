"""
Unit tests for Two-Stage Latent-Triggered Hybrid Memory Router (ADR-001).
"""

import unittest
import torch

from benchmarks.hybrid_memory import LatentMemoryRouter
from models import InklingMiniConfig, QwenMoEConfig
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter


class TestLatentMemoryRouter(unittest.TestCase):

    def test_router_triggers_on_matching_slot_and_abstains_on_negative(self):
        torch.manual_seed(5)
        spec = InklingMiniConfig(d_model=16, canonical_dim=8)
        adapter = LatentMemoryAdapter.from_model_config(
            spec, init_attn_scale=15.0, init_null_logit=4.0
        )
        router = LatentMemoryRouter(adapter, null_threshold=0.5)

        h = torch.randn(1, 1, 16)
        q_c = adapter.project_query(h)[0, 0]  # unit vector (8,)

        # Create 5 memories where slot 2 is aligned with q_c and others are orthogonal/opposite
        mems = torch.randn(5, 8)
        mems = torch.nn.functional.normalize(mems, p=2, dim=-1)
        mems[2] = q_c
        texts = [f"fact_{i}" for i in range(5)]

        dec_pos = router.route(h, mems, candidate_texts=texts)
        self.assertTrue(dec_pos.triggered)
        self.assertEqual(dec_pos.selected_slot, 2)
        self.assertEqual(dec_pos.selected_text, "fact_2")
        self.assertLess(dec_pos.null_prob, 0.5)

        # Negative control: all memories negatively aligned with q_c -> null slot wins
        neg_mems = -q_c.unsqueeze(0).repeat(5, 1)
        dec_neg = router.route(h, neg_mems, candidate_texts=texts)
        self.assertFalse(dec_neg.triggered)
        self.assertIsNone(dec_neg.selected_slot)
        self.assertIsNone(dec_neg.selected_text)
        self.assertGreater(dec_neg.null_prob, 0.9)

    def test_router_supports_4branch_moe_hidden_state(self):
        torch.manual_seed(9)
        spec = QwenMoEConfig(d_model=16, canonical_dim=8)
        adapter = LatentMemoryAdapter.from_model_config(
            spec, injection_variant="branch_conditioned", init_attn_scale=12.0, init_null_logit=0.0
        )
        router = LatentMemoryRouter(adapter, null_threshold=0.5)

        h_4b = torch.randn(4, 16)  # (num_branches, d_model)
        mems = torch.nn.functional.normalize(torch.randn(5, 8), p=2, dim=-1)
        dec = router.route(h_4b, mems)
        self.assertEqual(len(dec.slot_probs), 5)
        self.assertAlmostEqual(sum(dec.slot_probs) + dec.null_prob, 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
