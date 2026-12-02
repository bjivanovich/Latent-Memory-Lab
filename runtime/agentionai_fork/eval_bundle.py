"""
Exports held-out test calibration samples paired with their encoded top-K canonical
memory vectors (768-dim fp16) into a flat bundle readable directly by llama-qml-eval (C++).
"""

from __future__ import annotations

import json
import pathlib
import struct
from typing import Dict, List, Tuple

import numpy as np

from training.datasets.schema import CalibrationSample, load_samples_jsonl

QMLM_MAGIC = b"QMLM"
QMLM_VERSION = 1
# Header: magic(4s), version(I), num_vectors(I), d_c(I)
QMLM_HEADER_FMT = "<4sIII"


def export_eval_bundle(
    samples_jsonl: str | pathlib.Path,
    memory_bank_npz: str | pathlib.Path,
    memory_index_json: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    max_k: int = 5,
    max_samples: int | None = None,
) -> Tuple[pathlib.Path, pathlib.Path]:
    """
    Writes:
    - eval_samples.jsonl: student_prompt, teacher_prompt, expected_answer,
      is_negative_control, source, memory_offset, memory_count, positive_count
    - eval_memories.qmlm: compact binary fp16 array of all referenced canonical memory vectors
    """
    out = pathlib.Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    samples: List[CalibrationSample] = load_samples_jsonl(samples_jsonl)
    if max_samples is not None:
        samples = samples[:max_samples]

    with np.load(memory_bank_npz, allow_pickle=False) as bank:
        vectors = bank["vectors"].astype(np.float16)
    d_c = int(vectors.shape[1])

    text_to_idx: Dict[str, int] = json.loads(
        pathlib.Path(memory_index_json).read_text(encoding="utf-8")
    )

    packed_vecs: List[np.ndarray] = []
    rows_jsonl: List[str] = []
    offset = 0

    for idx, sample in enumerate(samples):
        cand_texts = sample.candidate_memory_texts(max_k=max_k)
        kept_texts: List[str] = []
        mem_indices: List[int] = []
        for t in cand_texts:
            if t in text_to_idx:
                kept_texts.append(t)
                mem_indices.append(text_to_idx[t])
        count = len(mem_indices)
        if count > 0:
            packed_vecs.append(vectors[mem_indices])

        row = {
            "eval_index": idx,
            "sample_id": sample.sample_id,
            "source": sample.source,
            "language": sample.language,
            "is_negative_control": sample.is_negative_control,
            "student_prompt": sample.student_prompt(),
            "teacher_prompt": sample.teacher_prompt(),
            "expected_answer": sample.expected_answer,
            "candidate_facts": kept_texts,
            "memory_offset": offset,
            "memory_count": count,
            "positive_count": sample.positive_memory_count(max_k=max_k),
        }
        rows_jsonl.append(json.dumps(row, ensure_ascii=True))
        offset += count

    samples_out = out / "eval_samples.jsonl"
    samples_out.write_text("\n".join(rows_jsonl) + "\n", encoding="utf-8")

    mems_out = out / "eval_memories.qmlm"
    all_vecs = (
        np.concatenate(packed_vecs, axis=0).astype(np.float16)
        if packed_vecs
        else np.zeros((0, d_c), dtype=np.float16)
    )
    with mems_out.open("wb") as fh:
        fh.write(struct.pack(QMLM_HEADER_FMT, QMLM_MAGIC, QMLM_VERSION, all_vecs.shape[0], d_c))
        fh.write(np.ascontiguousarray(all_vecs).tobytes())

    return samples_out, mems_out
