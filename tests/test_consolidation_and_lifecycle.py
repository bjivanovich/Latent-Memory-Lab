"""
Unit tests for Memory Consolidation, Lifecycle States, and Crash-Resilient Persistence.
"""

import unittest
import os
import shutil
import time
from memory.core.project_state import (
    MemoryLifecycleState,
    MemoryCategory,
    ConsolidationAction,
    MemoryRecordAttributes,
)
from memory.store.project_memory import ProjectMemoryCartridge
from memory.store.memory_consolidator import MemoryConsolidator


class TestConsolidationAndLifecycle(unittest.TestCase):

    def setUp(self):
        self.test_dir = "tests_lifecycle_tmp"
        os.makedirs(self.test_dir, exist_ok=True)

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_lifecycle_states_and_query_filtering(self):
        cart = ProjectMemoryCartridge(project_id="proj_states", canonical_dim=768)
        vec = [0.5] * 768
        cart.add_record("Permanent identity: Project uses C++20", vec, category=MemoryCategory.PROJECT_IDENTITY)

        import torch
        q = torch.tensor([0.5] * 768)

        # 1. Active: can query
        buf, recs = cart.get_vram_buffer(q, top_k=1, min_score=0.1)
        self.assertEqual(len(recs), 1)

        # 2. Archived: queries return empty
        cart.set_lifecycle_state(MemoryLifecycleState.ARCHIVED)
        buf_arch, recs_arch = cart.get_vram_buffer(q, top_k=1, min_score=0.1)
        self.assertEqual(len(recs_arch), 0)
        self.assertEqual(buf_arch.shape[0], 0)

        # 3. Restored to active
        cart.set_lifecycle_state(MemoryLifecycleState.ACTIVE)
        buf_act, recs_act = cart.get_vram_buffer(q, top_k=1, min_score=0.1)
        self.assertEqual(len(recs_act), 1)

    def test_memory_categories_and_protection(self):
        cart = ProjectMemoryCartridge(project_id="proj_cats", canonical_dim=768, min_importance_threshold=0.5)
        vec = [0.1] * 768

        # Project Identity is added regardless of low importance threshold
        r_id = cart.add_record("System constraints", vec, category=MemoryCategory.PROJECT_IDENTITY, importance=0.2)
        self.assertIsNotNone(r_id)
        self.assertTrue(r_id.attributes.is_critical_protected)

        # Normal knowledge with low importance is rejected
        r_low = cart.add_record("Unimportant chat snippet", vec, category=MemoryCategory.KNOWLEDGE, importance=0.2)
        self.assertIsNone(r_low)

    def test_consolidator_evaluations(self):
        consolidator = MemoryConsolidator()
        cart = ProjectMemoryCartridge(project_id="proj_eval", canonical_dim=768)
        vec = [0.2] * 768

        # Critical record -> PRESERVE
        r1 = cart.add_record("Core decision", vec, category=MemoryCategory.KNOWLEDGE, is_critical_protected=True)
        act1 = consolidator.evaluate_record(r1, r1.category, r1.attributes)
        self.assertEqual(act1, ConsolidationAction.PRESERVE)

        # Expired scratchpad -> DELETE
        r2 = cart.add_record("Scratchpad note", vec, category=MemoryCategory.TEMPORAL_SCRATCH, ttl_seconds=-10.0)
        act2 = consolidator.evaluate_record(r2, r2.category, r2.attributes)
        self.assertEqual(act2, ConsolidationAction.DELETE)

        # Highly redundant record -> MERGE
        r3 = cart.add_record("Repeated finding", vec, category=MemoryCategory.EPISODE)
        r3.attributes.redundancy_score = 0.95
        act3 = consolidator.evaluate_record(r3, r3.category, r3.attributes)
        self.assertEqual(act3, ConsolidationAction.MERGE)

    def test_episode_consolidation(self):
        consolidator = MemoryConsolidator()
        cart = ProjectMemoryCartridge(project_id="proj_episodes", canonical_dim=768)
        vec = [0.3] * 768

        # 3 iterative debugging attempts on the same task
        r1 = cart.add_record("Attempt 1: Tried mutex, still race condition", vec, tags=["task:fix_race_condition"], category=MemoryCategory.EPISODE)
        r2 = cart.add_record("Attempt 2: Tried atomic bool, deadlocked", vec, tags=["task:fix_race_condition"], category=MemoryCategory.EPISODE)
        r3 = cart.add_record("Attempt 3: Used lockless ring buffer, passed all tests", vec, tags=["task:fix_race_condition"], category=MemoryCategory.EPISODE)

        all_records = list(cart.records.values())
        new_merged, to_remove = consolidator.consolidate_episodes(all_records)

        self.assertEqual(len(new_merged), 1)
        self.assertEqual(len(to_remove), 3)
        self.assertIn("lockless ring buffer", new_merged[0].content)

    def test_crash_resilient_atomic_persistence_and_compaction(self):
        cart = ProjectMemoryCartridge(project_id="proj_atomic", canonical_dim=768)
        vec = [0.4] * 768

        cart.add_record("Memory record 1", vec)
        cart.add_record("Memory record 2", vec)
        r3 = cart.add_record("Temporary memory 3", vec, ttl_seconds=-5.0)

        filepath = cart.save_cartridge(directory=self.test_dir)
        self.assertTrue(os.path.exists(filepath))
        # Ensure temporary swap file is cleaned up after atomic replace
        self.assertFalse(os.path.exists(f"{filepath}.tmp"))

        # Physical compaction: removes expired record 3 and physically rewrites the file
        before, after = cart.compact_storage(directory=self.test_dir)
        self.assertEqual(before, 3)
        self.assertEqual(after, 2)

        # Reload verified
        reloaded = ProjectMemoryCartridge.load_cartridge(filepath)
        self.assertEqual(len(reloaded.records), 2)


if __name__ == "__main__":
    unittest.main()
