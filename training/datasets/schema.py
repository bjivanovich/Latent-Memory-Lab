"""
Canonical calibration sample schema for Qwen-Memory-Lab.
Unifies downloaded conversational memory benchmarks (e.g., LongMemEval)
and programmatic zero-leakage project/counterfactual memory samples.
"""

from dataclasses import dataclass, field
import json
import pathlib
from typing import Any, Dict, List


@dataclass
class CalibrationSample:
    """
    Single Teacher-Student calibration example for latent memory distillation.
    - Teacher forward pass sees memory_facts + query.
    - Student forward pass sees ONLY query (no memory facts in prompt).
    - Top-K VRAM buffer during adapter training contains memory_facts + distractor_facts,
      forcing W_q cross-attention to select the relevant memory slot(s).
    - Negative controls have is_negative_control=True and target residual delta = 0.
    """
    sample_id: str
    source: str                 # "longmemeval", "project_memory", "counterfactual", "negative_control"
    split: str                  # "train", "val", "test"
    language: str               # "en", "es"
    project_id: str
    memory_facts: List[str]
    distractor_facts: List[str]
    query: str
    expected_answer: str
    is_negative_control: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def candidate_memory_texts(self, max_k: int = 5) -> List[str]:
        """
        Returns the ordered top-K candidate memory texts placed into the VRAM buffer.
        Positive memory_facts occupy the leading positions [0..num_pos-1], followed by distractors.
        """
        combined = list(self.memory_facts) + list(self.distractor_facts)
        return combined[:max_k]

    def positive_memory_count(self, max_k: int = 5) -> int:
        """Number of ground-truth relevant memories present in candidate_memory_texts(max_k)."""
        if self.is_negative_control:
            return 0
        return min(len(self.memory_facts), max_k)

    def teacher_prompt(self) -> str:
        """Prompt with ground-truth memory facts injected as text (Teacher reference pass)."""
        if self.is_negative_control or not self.memory_facts:
            return self.student_prompt()
        facts_block = "\n".join(f"- {fact}" for fact in self.memory_facts)
        return (
            "Context Memory:\n"
            f"{facts_block}\n\n"
            f"Question: {self.query}\n"
            "Answer:"
        )

    def student_prompt(self) -> str:
        """Prompt without memory facts (Student pass where latent adapter must supply memory)."""
        return (
            f"Question: {self.query}\n"
            "Answer:"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source": self.source,
            "split": self.split,
            "language": self.language,
            "project_id": self.project_id,
            "memory_facts": self.memory_facts,
            "distractor_facts": self.distractor_facts,
            "query": self.query,
            "expected_answer": self.expected_answer,
            "is_negative_control": self.is_negative_control,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CalibrationSample":
        return cls(
            sample_id=str(payload["sample_id"]),
            source=str(payload["source"]),
            split=str(payload["split"]),
            language=str(payload.get("language", "en")),
            project_id=str(payload.get("project_id", "default")),
            memory_facts=list(payload.get("memory_facts", [])),
            distractor_facts=list(payload.get("distractor_facts", [])),
            query=str(payload["query"]),
            expected_answer=str(payload.get("expected_answer", "")),
            is_negative_control=bool(payload.get("is_negative_control", False)),
            metadata=dict(payload.get("metadata", {})),
        )


def save_samples_jsonl(samples: List[CalibrationSample], path: str | pathlib.Path) -> pathlib.Path:
    """Saves a list of CalibrationSample records as UTF-8 JSONL."""
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=True) + "\n")
    return target


def load_samples_jsonl(path: str | pathlib.Path) -> List[CalibrationSample]:
    """Loads CalibrationSample records from a JSONL file."""
    target = pathlib.Path(path)
    samples: List[CalibrationSample] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                samples.append(CalibrationSample.from_dict(json.loads(line)))
    return samples
