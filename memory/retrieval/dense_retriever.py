"""
Dense retriever orchestrating BaseMemoryStore and BaseMemoryIndex.
"""

import time
from typing import List, Optional
from memory.interfaces import (
    BaseMemoryRetriever,
    BaseMemoryStore,
    BaseMemoryIndex,
    MemoryQuery,
    RetrievalResult,
)


class DenseRetriever(BaseMemoryRetriever):
    """
    Standard dense vector retriever for baseline evaluations.
    """

    def __init__(self, store: BaseMemoryStore, index: BaseMemoryIndex) -> None:
        self.store = store
        self.index = index

    def sync_index(self) -> None:
        records = self.store.list(limit=100000)
        self.index.build_index(records)

    def retrieve(self, query: MemoryQuery) -> RetrievalResult:
        start_time = time.perf_counter()
        results = self.index.search(query)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return RetrievalResult(
            query=query,
            results=results,
            latency_ms=latency_ms,
            retrieval_strategy="dense_exact_cosine"
        )
