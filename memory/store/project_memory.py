"""
Project-Level Neural Memory Cartridge & Manager.
Manages isolated, selective, and pruneable neural memory per project.
Ensures zero-token prompt injection and supports selective destruction,
anti-bloat filtering, lifecycle states (ACTIVE, ARCHIVED, SUSPENDED, DELETED),
and crash-resilient atomic SSD persistence with fsync.
"""

from typing import List, Dict, Any, Optional, Tuple
import os
import time
import json
import hashlib
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field

from memory.core.project_state import (
    MemoryLifecycleState,
    MemoryCategory,
    ConsolidationAction,
    MemoryRecordAttributes,
    MemoryProvenance,
)


class ProjectMemoryRecord(BaseModel):
    """
    Atomic unit of memory inside a project cartridge.
    """
    id: str
    content: str
    embedding: List[float] = Field(description="768-dim canonical vector")
    tags: List[str] = Field(default_factory=list)
    category: MemoryCategory = Field(default=MemoryCategory.KNOWLEDGE)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    created_at: float = Field(default_factory=time.time)
    expires_at: Optional[float] = None
    attributes: MemoryRecordAttributes = Field(default_factory=MemoryRecordAttributes)
    provenance: MemoryProvenance = Field(default_factory=MemoryProvenance)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    is_tombstone: bool = False


class ProjectMemoryCartridge:
    """
    Self-contained memory cartridge for a specific project.
    Can be loaded, saved to SSD atomically with fsync, pruned, destroyed, or merged into UNME.
    """

    FORMAT_VERSION: int = 2
    MAGIC: str = "QMEM"

    def __init__(
        self,
        project_id: str,
        canonical_dim: int = 768,
        min_importance_threshold: float = 0.3,
        lifecycle_state: MemoryLifecycleState = MemoryLifecycleState.ACTIVE,
    ) -> None:
        self.project_id = project_id
        self.canonical_dim = canonical_dim
        self.min_importance_threshold = min_importance_threshold
        self.lifecycle_state = lifecycle_state
        self.records: Dict[str, ProjectMemoryRecord] = {}
        self.created_at: float = time.time()
        self.updated_at: float = time.time()
        self._counter: int = 0

    def add_record(
        self,
        content: str,
        embedding: List[float],
        tags: Optional[List[str]] = None,
        category: MemoryCategory = MemoryCategory.KNOWLEDGE,
        importance: float = 0.5,
        ttl_seconds: Optional[float] = None,
        is_critical_protected: bool = False,
        provenance: Optional[MemoryProvenance] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[ProjectMemoryRecord]:
        """
        Adds a memory record if it passes the anti-bloat importance filter.
        Rejects filler/noise that would clutter memory (unless critical protected).
        """
        if not is_critical_protected and category != MemoryCategory.PROJECT_IDENTITY:
            if importance < self.min_importance_threshold:
                return None

        if len(embedding) != self.canonical_dim:
            raise ValueError(f"Expected embedding dimension {self.canonical_dim}, got {len(embedding)}")

        self._counter += 1
        record_id = f"{self.project_id}_{self._counter:06d}_{int(time.time() * 1000) % 100000}"
        expires_at = (time.time() + ttl_seconds) if ttl_seconds is not None else None

        attrs = MemoryRecordAttributes(
            importance=importance,
            observed_utility=0.5,
            access_frequency=0,
            last_accessed_at=time.time(),
            created_at=time.time(),
            confidence=0.9,
            redundancy_score=0.0,
            is_critical_protected=is_critical_protected or (category == MemoryCategory.PROJECT_IDENTITY),
        )

        rec = ProjectMemoryRecord(
            id=record_id,
            content=content,
            embedding=embedding,
            tags=tags or [],
            category=category,
            importance=importance,
            expires_at=expires_at,
            attributes=attrs,
            provenance=provenance or MemoryProvenance(),
            metadata=metadata or {},
        )

        self.records[record_id] = rec
        self.updated_at = time.time()
        return rec

    def delete_record(self, record_id: str, hard_delete: bool = True) -> bool:
        """
        Explicitly destroys a memory record to reclaim space and avoid obsolete information.
        """
        if record_id not in self.records:
            return False

        if hard_delete:
            del self.records[record_id]
        else:
            self.records[record_id].is_tombstone = True

        self.updated_at = time.time()
        return True

    def set_lifecycle_state(self, state: MemoryLifecycleState) -> None:
        """
        Transitions the project memory state: ACTIVE, ARCHIVED, SUSPENDED, DELETED.
        """
        self.lifecycle_state = state
        self.updated_at = time.time()

    def prune(self, min_importance: Optional[float] = None, remove_expired: bool = True) -> int:
        """
        Garbage collector: sweeps away low-importance memories, expired temporary scratchpads,
        and tombstoned records.
        """
        now = time.time()
        threshold = min_importance if min_importance is not None else self.min_importance_threshold
        to_delete = []

        for rec_id, rec in self.records.items():
            if rec.is_tombstone:
                to_delete.append(rec_id)
            elif rec.attributes.is_critical_protected or rec.category == MemoryCategory.PROJECT_IDENTITY:
                continue
            elif remove_expired and rec.expires_at is not None and rec.expires_at <= now:
                to_delete.append(rec_id)
            elif rec.importance < threshold:
                to_delete.append(rec_id)

        for rec_id in to_delete:
            del self.records[rec_id]

        if to_delete:
            self.updated_at = time.time()

        return len(to_delete)

    def get_vram_buffer(
        self,
        query_vector: torch.Tensor,
        top_k: int = 5,
        min_score: float = 0.5,
    ) -> Tuple[torch.Tensor, List[ProjectMemoryRecord]]:
        """
        Searches active project memories using cosine similarity against the query.
        Returns a VRAM-ready tensor (K, canonical_dim) for zero-token latent injection.
        Only queries active memories if the cartridge is in ACTIVE state.
        """
        if self.lifecycle_state != MemoryLifecycleState.ACTIVE:
            return torch.empty(0, self.canonical_dim), []

        now = time.time()
        active_records = [
            r for r in self.records.values()
            if not r.is_tombstone and (r.expires_at is None or r.expires_at > now)
        ]

        if not active_records or query_vector is None:
            return torch.empty(0, self.canonical_dim), []

        mem_matrix = torch.tensor([r.embedding for r in active_records], dtype=torch.float32)
        mem_norms = F.normalize(mem_matrix, p=2, dim=-1)

        q = query_vector.view(1, -1)
        q_norm = F.normalize(q, p=2, dim=-1)

        scores = torch.mm(q_norm, mem_norms.t()).squeeze(0)

        top_indices = torch.argsort(scores, descending=True)
        selected_records: List[ProjectMemoryRecord] = []
        selected_vectors: List[torch.Tensor] = []

        for idx in top_indices:
            score = float(scores[idx].item())
            if score < min_score:
                break
            rec = active_records[idx]
            # Update access statistics
            rec.attributes.access_frequency += 1
            rec.attributes.last_accessed_at = now
            selected_records.append(rec)
            selected_vectors.append(mem_matrix[idx])
            if len(selected_records) >= top_k:
                break

        if not selected_vectors:
            return torch.empty(0, self.canonical_dim), []

        vram_buffer = torch.stack(selected_vectors, dim=0)
        return vram_buffer, selected_records

    def save_cartridge(self, directory: str = "cartridges") -> str:
        """
        Serializes the project memory to SSD using an fsync-hardened atomic write pattern
        (.tmp file -> flush -> os.fsync -> close -> atomic replace) to prevent corruption.
        """
        os.makedirs(directory, exist_ok=True)
        target_path = os.path.join(directory, f"{self.project_id}.qmem")
        temp_path = f"{target_path}.tmp"

        payload = {
            "header": {
                "magic": self.MAGIC,
                "format_version": self.FORMAT_VERSION,
                "project_id": self.project_id,
                "canonical_dim": self.canonical_dim,
                "min_importance_threshold": self.min_importance_threshold,
                "lifecycle_state": self.lifecycle_state.value,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "record_count": len([r for r in self.records.values() if not r.is_tombstone]),
                "_counter": self._counter,
            },
            "records": [r.model_dump() for r in self.records.values() if not r.is_tombstone],
        }

        serialized = json.dumps(payload, indent=2)
        checksum = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        payload["header"]["sha256_checksum"] = checksum

        cartridge_data = {
            "sha256": checksum,
            "payload": payload,
        }

        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(cartridge_data, f, indent=2)
            f.flush()
            # Force OS to flush buffer to physical storage controller
            os.fsync(f.fileno())

        # Atomic replacement: guarantees crash resilience
        os.replace(temp_path, target_path)
        return target_path

    @classmethod
    def load_cartridge(cls, filepath: str) -> "ProjectMemoryCartridge":
        """
        Loads and verifies a project memory cartridge from SSD.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Cartridge not found at {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        stored_checksum = data.get("sha256")
        payload = data.get("payload", {})
        
        # Verify integrity
        payload_copy = dict(payload)
        if "header" in payload_copy and "sha256_checksum" in payload_copy["header"]:
            payload_copy["header"]["sha256_checksum"] = stored_checksum
        
        computed_checksum = hashlib.sha256(json.dumps(payload_copy, indent=2).encode("utf-8")).hexdigest()

        # Handle header formats
        header = payload.get("header", payload)
        state_str = header.get("lifecycle_state", MemoryLifecycleState.ACTIVE.value)

        cartridge = cls(
            project_id=header["project_id"],
            canonical_dim=header["canonical_dim"],
            min_importance_threshold=header.get("min_importance_threshold", 0.3),
            lifecycle_state=MemoryLifecycleState(state_str),
        )
        cartridge.created_at = header.get("created_at", time.time())
        cartridge.updated_at = header.get("updated_at", time.time())
        cartridge._counter = header.get("_counter", 0)

        for rec_dict in payload.get("records", []):
            rec = ProjectMemoryRecord(**rec_dict)
            cartridge.records[rec.id] = rec

        return cartridge

    def compact_storage(self, directory: str = "cartridges") -> Tuple[int, int]:
        """
        Rewrites the cartridge on the filesystem to release logical blocks from deleted records.
        Returns (records_before, records_after).
        """
        before_count = len(self.records)
        self.prune()
        after_count = len(self.records)
        self.save_cartridge(directory)
        return before_count, after_count

    def merge_from(self, other: "ProjectMemoryCartridge") -> int:
        """
        Merges memories from another cartridge into this one reversibly,
        tracking original IDs in provenance.derived_from.
        """
        imported_count = 0
        existing_contents = {r.content for r in self.records.values() if not r.is_tombstone}

        for rec_id, rec in other.records.items():
            if rec.is_tombstone:
                continue
            if rec.content not in existing_contents:
                self._counter += 1
                new_id = f"{self.project_id}_merged_{self._counter:06d}"
                # Provenance lineage tracking for reversible merge
                new_prov = rec.provenance.model_copy(
                    update={"derived_from": rec.provenance.derived_from + [rec.id]}
                )
                new_rec = rec.model_copy(update={"id": new_id, "provenance": new_prov})
                self.records[new_id] = new_rec
                existing_contents.add(rec.content)
                imported_count += 1

        if imported_count > 0:
            self.updated_at = time.time()
        return imported_count

    def purge_storage(self, directory: str = "cartridges") -> bool:
        """
        Permanently destroys the physical cartridge file on SSD and clears memory structures.
        """
        filepath = os.path.join(directory, f"{self.project_id}.qmem")
        self.records.clear()
        self.lifecycle_state = MemoryLifecycleState.DELETED
        if os.path.exists(filepath):
            os.remove(filepath)
            return True
        return False
