"""
Project-Level Neural Memory Cartridge & Manager.
Manages isolated, selective, and pruneable neural memory per project.
Ensures zero-token prompt injection and supports selective destruction,
anti-bloat filtering, and cross-project fusion into UNME.
"""

from typing import List, Dict, Any, Optional, Tuple
import os
import time
import json
import hashlib
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field


class ProjectMemoryRecord(BaseModel):
    """
    Atomic unit of memory inside a project cartridge.
    """
    id: str
    content: str
    embedding: List[float] = Field(description="768-dim canonical vector")
    tags: List[str] = Field(default_factory=list)
    importance: float = Field(default=0.5, ge=0.0, le=1.0, description="Significance score to prevent noise accumulation")
    created_at: float = Field(default_factory=time.time)
    expires_at: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    is_tombstone: bool = False


class ProjectMemoryCartridge:
    """
    Self-contained memory cartridge for a specific project.
    Can be loaded, saved to SSD, pruned, destroyed, or merged into UNME.
    """

    def __init__(
        self,
        project_id: str,
        canonical_dim: int = 768,
        min_importance_threshold: float = 0.3,
    ) -> None:
        self.project_id = project_id
        self.canonical_dim = canonical_dim
        self.min_importance_threshold = min_importance_threshold
        self.records: Dict[str, ProjectMemoryRecord] = {}
        self.created_at: float = time.time()
        self.updated_at: float = time.time()
        self._counter: int = 0

    def add_record(
        self,
        content: str,
        embedding: List[float],
        tags: Optional[List[str]] = None,
        importance: float = 0.5,
        ttl_seconds: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[ProjectMemoryRecord]:
        """
        Adds a memory record if it passes the anti-bloat importance filter.
        Rejects filler/noise that would clutter memory.
        """
        if importance < self.min_importance_threshold:
            # Filter out filler/noise to prevent memory bloating
            return None

        if len(embedding) != self.canonical_dim:
            raise ValueError(f"Expected embedding dimension {self.canonical_dim}, got {len(embedding)}")

        self._counter += 1
        record_id = f"{self.project_id}_{self._counter:06d}_{int(time.time() * 1000) % 100000}"
        expires_at = (time.time() + ttl_seconds) if ttl_seconds is not None else None

        rec = ProjectMemoryRecord(
            id=record_id,
            content=content,
            embedding=embedding,
            tags=tags or [],
            importance=importance,
            expires_at=expires_at,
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

    def prune(self, min_importance: Optional[float] = None, remove_expired: bool = True) -> int:
        """
        Garbage collector: sweeps away low-importance memories and expired temporary scratchpads.
        Returns the number of pruned records.
        """
        now = time.time()
        threshold = min_importance if min_importance is not None else self.min_importance_threshold
        to_delete = []

        for rec_id, rec in self.records.items():
            if rec.is_tombstone:
                to_delete.append(rec_id)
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
        """
        active_records = [
            r for r in self.records.values()
            if not r.is_tombstone and (r.expires_at is None or r.expires_at > time.time())
        ]

        if not active_records or query_vector is None:
            return torch.empty(0, self.canonical_dim), []

        # Build tensor matrix on the fly
        mem_matrix = torch.tensor([r.embedding for r in active_records], dtype=torch.float32)
        mem_norms = F.normalize(mem_matrix, p=2, dim=-1)

        q = query_vector.view(1, -1)
        q_norm = F.normalize(q, p=2, dim=-1)

        # Cosine similarity scores: (1, num_active)
        scores = torch.mm(q_norm, mem_norms.t()).squeeze(0)

        top_indices = torch.argsort(scores, descending=True)
        selected_records: List[ProjectMemoryRecord] = []
        selected_vectors: List[torch.Tensor] = []

        for idx in top_indices:
            score = float(scores[idx].item())
            if score < min_score:
                break
            selected_records.append(active_records[idx])
            selected_vectors.append(mem_matrix[idx])
            if len(selected_records) >= top_k:
                break

        if not selected_vectors:
            return torch.empty(0, self.canonical_dim), []

        vram_buffer = torch.stack(selected_vectors, dim=0)
        return vram_buffer, selected_records

    def save_cartridge(self, directory: str = "cartridges") -> str:
        """
        Serializes the project memory to an SSD cartridge file with SHA-256 seal.
        """
        os.makedirs(directory, exist_ok=True)
        filepath = os.path.join(directory, f"{self.project_id}.qmem")

        payload = {
            "project_id": self.project_id,
            "canonical_dim": self.canonical_dim,
            "min_importance_threshold": self.min_importance_threshold,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "records": [r.model_dump() for r in self.records.values() if not r.is_tombstone],
        }

        serialized = json.dumps(payload, indent=2)
        checksum = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

        cartridge_data = {
            "sha256": checksum,
            "payload": payload,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(cartridge_data, f, indent=2)

        return filepath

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
        computed_checksum = hashlib.sha256(json.dumps(payload, indent=2).encode("utf-8")).hexdigest()

        if stored_checksum != computed_checksum:
            raise ValueError(f"Integrity check failed for cartridge {filepath}")

        cartridge = cls(
            project_id=payload["project_id"],
            canonical_dim=payload["canonical_dim"],
            min_importance_threshold=payload.get("min_importance_threshold", 0.3),
        )
        cartridge.created_at = payload.get("created_at", time.time())
        cartridge.updated_at = payload.get("updated_at", time.time())

        for rec_dict in payload.get("records", []):
            rec = ProjectMemoryRecord(**rec_dict)
            cartridge.records[rec.id] = rec

        return cartridge

    def merge_from(self, other: "ProjectMemoryCartridge") -> int:
        """
        Merges memories from another cartridge into this one (e.g. preparing for UNME fusion).
        Returns number of newly imported records.
        """
        imported_count = 0
        for rec_id, rec in other.records.items():
            if rec.is_tombstone:
                continue
            # Avoid duplicate content if already present
            existing_contents = {r.content for r in self.records.values()}
            if rec.content not in existing_contents:
                new_id = f"{self.project_id}_merged_{rec.id}"
                new_rec = rec.model_copy(update={"id": new_id})
                self.records[new_id] = new_rec
                imported_count += 1

        if imported_count > 0:
            self.updated_at = time.time()
        return imported_count

    def purge_storage(self, directory: str = "cartridges") -> bool:
        """
        Permanently destroys the physical cartridge file on SSD and clears memory.
        """
        filepath = os.path.join(directory, f"{self.project_id}.qmem")
        self.records.clear()
        if os.path.exists(filepath):
            os.remove(filepath)
            return True
        return False
