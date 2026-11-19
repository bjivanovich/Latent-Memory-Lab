"""
Unit tests for foundational memory store, indexing, and retrieval.
Compatible with standard unittest and pytest.
"""

import unittest
from memory.interfaces import MemoryRecord, MemoryQuery
from memory.store.in_memory import InMemoryMemoryStore
from memory.indexing.cosine_index import CosineVectorIndex
from memory.retrieval.dense_retriever import DenseRetriever


class TestMemoryBaseline(unittest.TestCase):

    def test_in_memory_store_operations(self):
        store = InMemoryMemoryStore()
        record = MemoryRecord(
            id="rec-001",
            content="Test content for memory lab",
            embedding=[0.1, 0.2, 0.3],
            metadata={"category": "test"}
        )

        store.put(record)
        self.assertEqual(store.count(), 1)

        fetched = store.get("rec-001")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.content, "Test content for memory lab")
        self.assertEqual(fetched.metadata["category"], "test")

        self.assertTrue(store.delete("rec-001"))
        self.assertEqual(store.count(), 0)
        self.assertIsNone(store.get("rec-001"))

    def test_cosine_index_and_retriever(self):
        store = InMemoryMemoryStore()
        index = CosineVectorIndex()
        retriever = DenseRetriever(store=store, index=index)

        rec1 = MemoryRecord(
            id="rec-1",
            content="Artificial intelligence and transformers",
            embedding=[1.0, 0.0, 0.0]
        )
        rec2 = MemoryRecord(
            id="rec-2",
            content="Quantum computing and superposition",
            embedding=[0.0, 1.0, 0.0]
        )

        store.put(rec1)
        store.put(rec2)
        retriever.sync_index()

        query = MemoryQuery(query_vector=[0.9, 0.1, 0.0], top_k=1)
        result = retriever.retrieve(query)

        self.assertEqual(len(result.results), 1)
        self.assertEqual(result.results[0].record.id, "rec-1")
        self.assertGreater(result.results[0].score, 0.9)
        self.assertGreaterEqual(result.latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
