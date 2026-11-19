"""
Foundational interfaces for memory storage, indexing, and retrieval.
Designed for forward-compatibility with UNME (Universal Neural Memory Engine).
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
import time


class MemoryRecord(BaseModel):
    """
    Atomic memory unit compatible with future UNME UMR (Universal Memory Representation).
    """
    id: str = Field(description="Unique identifier for the memory record")
    content: str = Field(description="Textual payload or raw representation")
    embedding: Optional[List[float]] = Field(default=None, description="Vector representation")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Metadata key-value pairs")
    created_at: float = Field(default_factory=time.time, description="Creation timestamp")
    updated_at: float = Field(default_factory=time.time, description="Last update timestamp")
    tags: List[str] = Field(default_factory=list, description="Categorical or semantic tags")
    provenance: Dict[str, Any] = Field(
        default_factory=dict,
        description="Source tracking (model_id, context_window, source_doc, etc.)"
    )


class MemoryQuery(BaseModel):
    """
    Standard query specification for retrieval.
    """
    query_text: Optional[str] = None
    query_vector: Optional[List[float]] = None
    top_k: int = 5
    score_threshold: Optional[float] = None
    filters: Dict[str, Any] = Field(default_factory=dict)


class ScoredRecord(BaseModel):
    record: MemoryRecord
    score: float


class RetrievalResult(BaseModel):
    query: MemoryQuery
    results: List[ScoredRecord]
    latency_ms: float
    retrieval_strategy: str


class BaseMemoryStore(ABC):
    """
    Abstract interface for physical memory persistence.
    """

    @abstractmethod
    def put(self, record: MemoryRecord) -> None:
        """Store or update a memory record."""
        pass

    @abstractmethod
    def get(self, record_id: str) -> Optional[MemoryRecord]:
        """Retrieve a record by its identifier."""
        pass

    @abstractmethod
    def delete(self, record_id: str) -> bool:
        """Delete a record by identifier."""
        pass

    @abstractmethod
    def list(self, limit: int = 100, offset: int = 0) -> List[MemoryRecord]:
        """List records with pagination."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Total number of records in store."""
        pass


class BaseMemoryIndex(ABC):
    """
    Abstract vector or lexical index interface.
    """

    @abstractmethod
    def build_index(self, records: List[MemoryRecord]) -> None:
        """Build or rebuild search index."""
        pass

    @abstractmethod
    def add(self, record: MemoryRecord) -> None:
        """Add a single record to the index."""
        pass

    @abstractmethod
    def search(self, query: MemoryQuery) -> List[ScoredRecord]:
        """Execute vector or lexical search."""
        pass


class BaseMemoryRetriever(ABC):
    """
    High-level orchestrator interface for retrieval.
    """

    @abstractmethod
    def retrieve(self, query: MemoryQuery) -> RetrievalResult:
        """Execute end-to-end retrieval with metrics."""
        pass
