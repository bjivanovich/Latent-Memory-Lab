"""
Memory Consolidation Engine for Qwen-Memory-Lab.
Evaluates memories across 5 functional categories to decide:
PRESERVE, UPDATE, MERGE, DEMOTE, or DELETE.
Prevents unbounded storage growth and filters out redundant noise.
"""

from typing import List, Dict, Any, Tuple
import time
from memory.core.project_state import MemoryCategory, ConsolidationAction, MemoryRecordAttributes
from memory.store.project_memory import ProjectMemoryRecord


class MemoryConsolidator:
    """
    Periodic background engine that optimizes project memory:
    - Protects permanent project identity and architectural constraints.
    - Merges related episodes into consolidated takeaways.
    - Replaces outdated operational states with latest checkpoints.
    - Sweeps away expired temporary scratchpads and dead references.
    """

    def __init__(
        self,
        retention_decay_half_life_days: float = 7.0,
        min_retention_score: float = 0.35,
    ) -> None:
        self.retention_decay_half_life = retention_decay_half_life_days * 86400.0
        self.min_retention_score = min_retention_score

    def evaluate_record(
        self,
        record: ProjectMemoryRecord,
        category: MemoryCategory,
        attrs: MemoryRecordAttributes,
    ) -> ConsolidationAction:
        """
        Determines the appropriate consolidation action for a single memory record.
        """
        now = time.time()

        # 1. Critical protection or Project Identity is always preserved
        if attrs.is_critical_protected or category == MemoryCategory.PROJECT_IDENTITY:
            return ConsolidationAction.PRESERVE

        # 2. Check explicit expiration for temporal scratchpads
        if record.expires_at is not None and record.expires_at <= now:
            return ConsolidationAction.DELETE

        if category == MemoryCategory.TEMPORAL_SCRATCH:
            # Scratchpads older than 2 hours are pruned
            if now - record.created_at > 7200.0:
                return ConsolidationAction.DELETE

        # 3. High redundancy indicates candidate for merge or deletion
        if attrs.redundancy_score > 0.85:
            return ConsolidationAction.MERGE

        # 4. Compute composite retention score
        # Combines importance, observed utility, frequency, and time decay
        age_seconds = max(0.0, now - attrs.last_accessed_at)
        time_decay = 0.5 ** (age_seconds / self.retention_decay_half_life)

        composite_score = (
            (attrs.importance * 0.40) +
            (attrs.observed_utility * 0.30) +
            (min(1.0, attrs.access_frequency / 10.0) * 0.15) +
            (time_decay * 0.15)
        )

        if composite_score < self.min_retention_score:
            return ConsolidationAction.DELETE
        elif composite_score < (self.min_retention_score + 0.15):
            return ConsolidationAction.DEMOTE
        else:
            return ConsolidationAction.PRESERVE

    def consolidate_episodes(
        self,
        records: List[ProjectMemoryRecord],
    ) -> Tuple[List[ProjectMemoryRecord], List[str]]:
        """
        Merges redundant debugging/task episodes into consolidated takeaways.
        Returns (new_consolidated_records, record_ids_to_remove).
        """
        # Find groups of records sharing the same episodic task tag
        grouped: Dict[str, List[ProjectMemoryRecord]] = {}
        for r in records:
            task_tag = next((t for t in r.tags if t.startswith("task:")), None)
            if task_tag:
                grouped.setdefault(task_tag, []).append(r)

        consolidated: List[ProjectMemoryRecord] = []
        to_delete_ids: List[str] = []

        for task_tag, group in grouped.items():
            if len(group) >= 3:
                # Merge 3+ iterative attempts into a single root conclusion
                # Keep the vector of the latest successful record
                latest = group[-1]
                summary_content = (
                    f"Consolidated ({task_tag}): {len(group)} iterative attempts resolved. "
                    f"Final resolution: {latest.content}"
                )
                merged_record = ProjectMemoryRecord(
                    id=f"merged_{task_tag.replace(':', '_')}_{int(time.time())}",
                    content=summary_content,
                    embedding=latest.embedding,
                    tags=[task_tag, "consolidated_episode"],
                    importance=max(r.importance for r in group),
                    metadata={"merged_count": len(group), "original_ids": [r.id for r in group]},
                )
                consolidated.append(merged_record)
                to_delete_ids.extend([r.id for r in group])

        return consolidated, to_delete_ids
