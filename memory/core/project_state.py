"""
Lifecycle states and memory taxonomy for Qwen-Memory-Lab project neural memory.
"""

from enum import Enum
from typing import Dict, Any, Optional, List
import time
from pydantic import BaseModel, Field


class MemoryLifecycleState(str, Enum):
    ACTIVE = "active"          # Available for retrieval and latent injection
    ARCHIVED = "archived"      # Preserved on SSD, excluded from normal forward queries
    SUSPENDED = "suspended"    # Temporarily paused, in-memory structures unloaded
    DELETED = "deleted"        # Physically destroyed, storage reclaimed


class MemoryCategory(str, Enum):
    PROJECT_IDENTITY = "project_identity"  # Objectives, architecture, constraints (Permanent)
    KNOWLEDGE = "knowledge"                # Facts, solutions, discovered patterns (Durable)
    EPISODE = "episode"                    # Tasks, error traces, experiments (Selective)
    OPERATIONAL_STATE = "operational_state"# Active subtask, pending items (Frequent update)
    TEMPORAL_SCRATCH = "temporal_scratch"  # Ephemeral, intermediate tool outputs (Auto-expire)


class ConsolidationAction(str, Enum):
    PRESERVE = "preserve"  # Keep in active storage with protected status
    UPDATE = "update"      # Mutate existing record with updated information
    MERGE = "merge"        # Consolidate multiple related records into one
    DEMOTE = "demote"      # Move to archive or lower priority layer
    DELETE = "delete"      # Purge permanently to reclaim space


class MemoryRecordAttributes(BaseModel):
    """
    Evaluation metrics guiding memory consolidation and forgetting.
    """
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    observed_utility: float = Field(default=0.5, ge=0.0, le=1.0)
    access_frequency: int = Field(default=0)
    last_accessed_at: float = Field(default_factory=time.time)
    created_at: float = Field(default_factory=time.time)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    redundancy_score: float = Field(default=0.0, ge=0.0, le=1.0)
    is_critical_protected: bool = Field(default=False)
