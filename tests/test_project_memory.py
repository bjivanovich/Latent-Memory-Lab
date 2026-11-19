"""
Unit tests for Project-Level Neural Memory Cartridges and Zero-Token Sessions.
"""

import unittest
import os
import shutil
import torch
from memory.store.project_memory import ProjectMemoryCartridge
from neural.injection.session_runner import ProjectSessionRunner


class TestProjectMemory(unittest.TestCase):

    def setUp(self):
        self.test_cartridge_dir = "tests_cartridges_tmp"
        os.makedirs(self.test_cartridge_dir, exist_ok=True)

    def tearDown(self):
        if os.path.exists(self.test_cartridge_dir):
            shutil.rmtree(self.test_cartridge_dir)

    def test_multi_project_isolation(self):
        cart_a = ProjectMemoryCartridge(project_id="proj_A", min_importance_threshold=0.3)
        cart_b = ProjectMemoryCartridge(project_id="proj_B", min_importance_threshold=0.3)

        vec_a = [0.1] * 768
        vec_b = [0.9] * 768

        cart_a.add_record("Project A uses C++20 and CUDA 12", vec_a, importance=0.8)
        cart_b.add_record("Project B uses Python 3.12 and PyTorch", vec_b, importance=0.9)

        self.assertEqual(len(cart_a.records), 1)
        self.assertEqual(len(cart_b.records), 1)
        self.assertIn("proj_A", list(cart_a.records.keys())[0])
        self.assertIn("proj_B", list(cart_b.records.keys())[0])

    def test_anti_bloat_importance_filter(self):
        cart = ProjectMemoryCartridge(project_id="proj_filter", min_importance_threshold=0.5)

        filler_vec = [0.2] * 768
        important_vec = [0.7] * 768

        # Low importance filler (e.g. routine shell command output)
        rec_filler = cart.add_record("ls -la completed successfully", filler_vec, importance=0.2)
        self.assertIsNone(rec_filler)
        self.assertEqual(len(cart.records), 0)

        # High importance architectural decision
        rec_imp = cart.add_record("Selected shared residual injection at layer 16", important_vec, importance=0.85)
        self.assertIsNotNone(rec_imp)
        self.assertEqual(len(cart.records), 1)

    def test_selective_destruction_and_pruning(self):
        cart = ProjectMemoryCartridge(project_id="proj_destruct", min_importance_threshold=0.3)
        vec = [0.5] * 768

        r1 = cart.add_record("Fact 1: obsolete path /opt/old", vec, importance=0.4)
        r2 = cart.add_record("Fact 2: permanent config", vec, importance=0.9)
        self.assertEqual(len(cart.records), 2)

        # Explicit deletion of obsolete fact
        deleted = cart.delete_record(r1.id)
        self.assertTrue(deleted)
        self.assertEqual(len(cart.records), 1)
        self.assertNotIn(r1.id, cart.records)

        # Add temporary scratchpad with TTL = -1.0 (already expired)
        cart.add_record("Scratchpad note", vec, importance=0.6, ttl_seconds=-1.0)
        self.assertEqual(len(cart.records), 2)

        # Prune expired memories
        pruned_count = cart.prune(remove_expired=True)
        self.assertEqual(pruned_count, 1)
        self.assertEqual(len(cart.records), 1)
        self.assertIn(r2.id, cart.records)

    def test_ssd_save_load_and_purge(self):
        cart = ProjectMemoryCartridge(project_id="proj_persist", min_importance_threshold=0.3)
        vec = [0.3] * 768
        cart.add_record("Important decision about allocator", vec, importance=0.95)

        # Save to disk
        filepath = cart.save_cartridge(directory=self.test_cartridge_dir)
        self.assertTrue(os.path.exists(filepath))

        # Reload from disk
        loaded_cart = ProjectMemoryCartridge.load_cartridge(filepath)
        self.assertEqual(loaded_cart.project_id, "proj_persist")
        self.assertEqual(len(loaded_cart.records), 1)

        # Purge project completely from disk
        purged = loaded_cart.purge_storage(directory=self.test_cartridge_dir)
        self.assertTrue(purged)
        self.assertFalse(os.path.exists(filepath))
        self.assertEqual(len(loaded_cart.records), 0)

    def test_cross_project_fusion_into_global_unme(self):
        proj_a = ProjectMemoryCartridge(project_id="cuda_vmm", min_importance_threshold=0.3)
        proj_b = ProjectMemoryCartridge(project_id="opencode", min_importance_threshold=0.3)

        proj_a.add_record("VMM swap uses asynchronous page migration", [0.4] * 768, importance=0.9)
        proj_b.add_record("OpenCode harness integrates with llama.cpp fork", [0.6] * 768, importance=0.85)

        # Create global UNME container
        unme_global = ProjectMemoryCartridge(project_id="unme_global", min_importance_threshold=0.3)

        # Fusion: merge both project memories into UNME
        merged_a = unme_global.merge_from(proj_a)
        merged_b = unme_global.merge_from(proj_b)

        self.assertEqual(merged_a, 1)
        self.assertEqual(merged_b, 1)
        self.assertEqual(len(unme_global.records), 2)

    def test_session_runner_zero_token_growth(self):
        system_prompt = "You are an autonomous engineering assistant. Tools: [compile, test, edit]."
        runner = ProjectSessionRunner(
            project_id="proj_session_test",
            bootstrap_system_prompt=system_prompt,
            d_model=5120,
            canonical_dim=768,
        )

        query_vec = torch.tensor([0.5] * 768, dtype=torch.float32)

        # Pre-seed a memory
        runner.cartridge.add_record("Previous step: built module A", [0.5] * 768, importance=0.9)

        # Turn 1
        t1 = runner.execute_turn(
            current_subtask="Refactor module B to interface with module A",
            synthetic_query_vector=query_vec,
            generated_decision="Module B refactored using zero-copy tensor pass",
            decision_importance=0.8,
            decision_vector=[0.5] * 768,
        )

        # Turn 2
        t2 = runner.execute_turn(
            current_subtask="Verify module B with test suite",
            synthetic_query_vector=query_vec,
            generated_decision="All tests passed successfully",
            decision_importance=0.85,
            decision_vector=[0.5] * 768,
        )

        # The active prompt tokens processed in turn 1 and turn 2 depend ONLY on the immediate subtask,
        # NOT on accumulated turns! (Zero token accumulation in prompt)
        self.assertLess(t1["active_prompt_tokens"], 100)
        self.assertLess(t2["active_prompt_tokens"], 100)
        self.assertEqual(t2["total_project_memories"], 3)
        self.assertGreater(t2["effective_alpha"], 0.0)


if __name__ == "__main__":
    unittest.main()
