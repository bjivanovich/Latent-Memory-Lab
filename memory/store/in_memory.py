"""
In-memory implementation of BaseMemoryStore.
"""

from typing import Dict, List, Optional
from memory.interfaces import BaseMemoryStore, MemoryRecord


class InMemoryMemoryStore(BaseMemoryStore):
    """
    Simple in-memory dictionary-backed store for testing and benchmarking.
    """

    def __init__(self) -> None:
        self._records: Dict[str, MemoryRecord] = {}

    def put(self, record: MemoryRecord) -> None:
        self._records[record.id] = record

    def get(self, record_id: str) -> Optional[MemoryRecord]:
        return self._records.get(record_id)

    def delete(self, record_id: str) -> bool:
        if record_id in self._records:
            del self._records[record_id]
            return True
        return False

    def list(self, limit: int = 100, offset: int = 0) -> List[MemoryRecord]:
        all_records = list(self._records.values())
        return all_records[offset: offset + limit]

    def count(self) -> int:
        return len(self._records)
