"""
Autonomous long-document and conversation memory ingestion package.
"""

from memory.ingestion.auto_ingestor import (
    AutoMemoryIngestor,
    DecisionRecord,
    IngestionReport,
    LivingDecisionLedger,
    RawChunk,
    TopicMemoryPackage,
    split_document_into_chunks,
    pack_chunks_into_windows,
)

__all__ = [
    "AutoMemoryIngestor",
    "DecisionRecord",
    "IngestionReport",
    "LivingDecisionLedger",
    "RawChunk",
    "TopicMemoryPackage",
    "split_document_into_chunks",
    "pack_chunks_into_windows",
]
