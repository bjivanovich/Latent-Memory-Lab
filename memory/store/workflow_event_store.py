"""
Continuous Workflow Event Store.
Records live session events (user inputs, agent decisions, tool invocations, results, verifications)
outside the 32K context window.
"""

from typing import List, Dict, Any, Optional
import time
from pydantic import BaseModel, Field
from memory.interfaces import MemoryRecord


class WorkflowEvent(BaseModel):
    event_id: str
    session_id: str
    event_type: str  # "user_prompt", "agent_decision", "tool_call", "tool_result", "verification"
    content: str
    token_count_estimate: int
    timestamp: float = Field(default_factory=time.time)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    linked_memory_id: Optional[str] = None


class WorkflowEventStore:
    """
    Append-only repository recording full execution events out-of-band.
    Ensures that when 32K context rotates, zero history is lost.
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.events: List[WorkflowEvent] = []
        self._total_accumulated_tokens: int = 0

    def record_event(
        self,
        event_type: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> WorkflowEvent:
        token_estimate = max(1, len(content) // 4)
        evt_id = f"evt_{len(self.events) + 1:06d}"

        evt = WorkflowEvent(
            event_id=evt_id,
            session_id=self.session_id,
            event_type=event_type,
            content=content,
            token_count_estimate=token_estimate,
            metadata=metadata or {},
        )
        self.events.append(evt)
        self._total_accumulated_tokens += token_estimate
        return evt

    def get_events_since(self, timestamp: float) -> List[WorkflowEvent]:
        return [e for e in self.events if e.timestamp >= timestamp]

    def total_accumulated_tokens(self) -> int:
        return self._total_accumulated_tokens

    def to_canonical_memory_records(self) -> List[MemoryRecord]:
        """
        Converts key workflow decisions and results into memory records for UNME indexing.
        """
        records: List[MemoryRecord] = []
        for e in self.events:
            if e.event_type in ("agent_decision", "tool_result", "verification"):
                records.append(
                    MemoryRecord(
                        id=f"mem_{e.event_id}",
                        content=e.content,
                        tags=[e.event_type],
                        metadata={
                            "session_id": e.session_id,
                            "original_event_id": e.event_id,
                            **e.metadata,
                        },
                        provenance={
                            "source": "workflow_event_store",
                            "timestamp": e.timestamp,
                        },
                    )
                )
        return records
