"""
Cosine similarity vector index using pure Python/NumPy for baseline experiments.
"""

from typing import List
import numpy as np
from memory.interfaces import BaseMemoryIndex, MemoryQuery, MemoryRecord, ScoredRecord


class CosineVectorIndex(BaseMemoryIndex):
    """
    Exact nearest neighbor index using cosine similarity.
    """

    def __init__(self) -> None:
        self.records: List[MemoryRecord] = []
        self.vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)

    def build_index(self, records: List[MemoryRecord]) -> None:
        valid_records = [r for r in records if r.embedding is not None and len(r.embedding) > 0]
        self.records = valid_records

        if not valid_records:
            self.vectors = np.empty((0, 0), dtype=np.float32)
            return

        mat = np.array([r.embedding for r in valid_records], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self.vectors = mat / norms

    def add(self, record: MemoryRecord) -> None:
        if record.embedding is None or len(record.embedding) == 0:
            return

        vec = np.array(record.embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0.0:
            vec = vec / norm
        vec = vec.reshape(1, -1)

        if self.vectors.size == 0:
            self.vectors = vec
        else:
            self.vectors = np.vstack([self.vectors, vec])
        self.records.append(record)

    def search(self, query: MemoryQuery) -> List[ScoredRecord]:
        if query.query_vector is None or len(query.query_vector) == 0 or len(self.records) == 0:
            return []

        q_vec = np.array(query.query_vector, dtype=np.float32)
        norm = np.linalg.norm(q_vec)
        if norm > 0.0:
            q_vec = q_vec / norm

        scores = np.dot(self.vectors, q_vec)
        ranked_indices = np.argsort(scores)[::-1]

        results: List[ScoredRecord] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if query.score_threshold is not None and score < query.score_threshold:
                continue

            rec = self.records[idx]
            # Optional metadata filter check
            if query.filters:
                match = all(rec.metadata.get(k) == v for k, v in query.filters.items())
                if not match:
                    continue

            results.append(ScoredRecord(record=rec, score=score))
            if len(results) >= query.top_k:
                break

        return results
