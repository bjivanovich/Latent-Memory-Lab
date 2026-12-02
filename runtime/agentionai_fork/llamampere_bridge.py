"""
Binary and JSONL exchange bridge between Qwen-Memory-Lab and llamAmpere-Ultra (build-sm86).

Provides:
1. Prompt batch export (`prompts_teacher_student.jsonl`) for llamAmpere-Ultra calibration runs.
2. Compact binary activation dump reader/writer (`QMLA` v1) to load hidden states (h_Lq, h_Linj)
   captured during GGUF forward passes on Qwen3.8-27B (qwen35), Gyro-Coder (qwen4exp),
   and Inkling 2 Mini (inkling2_loop).
3. Compact binary adapter weight exporter/loader (`QMLW` v1) so C++ / ggml in llamAmpere-Ultra
   can directly load trained fp16 W_q, W_o, and fp32 gate vectors with zero Python dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import pathlib
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from models.base import ModelMemorySpec
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter
from training.adapter_training.distillation_trainer import DistillationSampleRecord
from training.datasets.schema import CalibrationSample

QMLA_MAGIC = b"QMLA"
QMLA_VERSION = 1
# Header: magic(4s), version(I), num_records(I), d_model(I), num_branches(I),
#         query_layer(i), injection_layer(i), logical_query_slot(i), logical_injection_slot(i), loop_pass(i)
QMLA_HEADER_FMT = "<4sIIIIiiiii"
QMLA_RECORD_HDR_FMT = "<II"  # sample_index(uint32), role_flag(uint32: 0=student, 1=teacher)

QMLW_MAGIC = b"QMLW"
QMLW_VERSION = 1
# Header: magic(4s), version(I), d_model(I), d_c(I), num_branches(I), num_loop_passes(I),
#         query_layer(i), injection_layer(i), logical_injection_slot(i), variant_code(I),
#         target_loop_pass(i), attn_scale(f), null_logit(f)
QMLW_HEADER_FMT = "<4sIIIIIiiiIiff"

VARIANT_TO_CODE: Dict[str, int] = {
    "shared": 0,
    "shared_pre_branch": 1,
    "branch_conditioned": 2,
    "per_branch_independent": 3,
    "prelude_exit": 4,
    "single_pass": 5,
    "pass_conditioned": 6,
}
CODE_TO_VARIANT: Dict[int, str] = {v: k for k, v in VARIANT_TO_CODE.items()}


@dataclass
class ActivationDumpRecord:
    """Single activation record read from or written to a QMLA binary dump."""
    sample_index: int
    role: str              # "student" or "teacher"
    h_Lq: np.ndarray       # float16 (d_model,) or (num_branches, d_model)
    h_Linj: np.ndarray     # float16 (d_model,) or (num_branches, d_model)


@dataclass
class ActivationDumpHeader:
    num_records: int
    d_model: int
    num_branches: int
    query_layer: int
    injection_layer: int
    logical_query_slot: int
    logical_injection_slot: int
    loop_pass: Optional[int]


def export_calibration_prompts(
    samples: List[CalibrationSample],
    output_path: str | pathlib.Path,
) -> pathlib.Path:
    """
    Exports Teacher and Student prompt pairs as JSONL for batch prefill in llamAmpere-Ultra.
    Negative controls only emit a Student prompt (target delta = 0).
    """
    target = pathlib.Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for idx, sample in enumerate(samples):
            fh.write(
                json.dumps(
                    {
                        "sample_index": idx,
                        "sample_id": sample.sample_id,
                        "role": "student",
                        "is_negative_control": sample.is_negative_control,
                        "prompt": sample.student_prompt(),
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            if not sample.is_negative_control:
                fh.write(
                    json.dumps(
                        {
                            "sample_index": idx,
                            "sample_id": sample.sample_id,
                            "role": "teacher",
                            "is_negative_control": False,
                            "prompt": sample.teacher_prompt(),
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
    return target


def write_activation_dump(
    records: List[ActivationDumpRecord],
    model_spec: ModelMemorySpec,
    output_path: str | pathlib.Path,
    query_layer: Optional[int] = None,
    injection_layer: Optional[int] = None,
    loop_pass: Optional[int] = None,
    num_branches: Optional[int] = None,
) -> pathlib.Path:
    """Writes activation records in QMLA v1 binary format."""
    target = pathlib.Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    lq = model_spec.query_layer if query_layer is None else query_layer
    linj = model_spec.injection_layer if injection_layer is None else injection_layer
    resolved_pass = 0 if loop_pass is None else loop_pass
    branches = model_spec.num_branches if num_branches is None else num_branches
    logical_q = model_spec.resolve_logical_layer(lq, resolved_pass)
    logical_inj = model_spec.resolve_logical_layer(linj, resolved_pass)

    header = struct.pack(
        QMLA_HEADER_FMT,
        QMLA_MAGIC,
        QMLA_VERSION,
        len(records),
        model_spec.d_model,
        branches,
        lq,
        linj,
        logical_q,
        logical_inj,
        -1 if loop_pass is None else loop_pass,
    )

    expected_elems = model_spec.d_model * branches
    with target.open("wb") as fh:
        fh.write(header)
        for rec in records:
            role_flag = 1 if rec.role == "teacher" else 0
            h_lq = np.ascontiguousarray(rec.h_Lq, dtype=np.float16).reshape(-1)
            h_linj = np.ascontiguousarray(rec.h_Linj, dtype=np.float16).reshape(-1)
            if h_lq.size != expected_elems or h_linj.size != expected_elems:
                raise ValueError(
                    f"Record {rec.sample_index} element mismatch: expected {expected_elems}, "
                    f"got h_Lq={h_lq.size}, h_Linj={h_linj.size}"
                )
            fh.write(struct.pack(QMLA_RECORD_HDR_FMT, rec.sample_index, role_flag))
            fh.write(h_lq.tobytes())
            fh.write(h_linj.tobytes())
    return target


def read_activation_dump(
    path: str | pathlib.Path,
) -> Tuple[ActivationDumpHeader, List[ActivationDumpRecord]]:
    """Reads a QMLA v1 binary activation dump produced by llamAmpere-Ultra."""
    target = pathlib.Path(path)
    raw = target.read_bytes()
    hdr_size = struct.calcsize(QMLA_HEADER_FMT)
    if len(raw) < hdr_size:
        raise ValueError(f"Truncated QMLA file: {target}")

    (
        magic,
        version,
        num_records,
        d_model,
        num_branches,
        lq,
        linj,
        logical_q,
        logical_inj,
        loop_pass_raw,
    ) = struct.unpack_from(QMLA_HEADER_FMT, raw, 0)

    if magic != QMLA_MAGIC or version != QMLA_VERSION:
        raise ValueError(f"Unsupported QMLA header: magic={magic!r}, version={version}")

    header = ActivationDumpHeader(
        num_records=num_records,
        d_model=d_model,
        num_branches=num_branches,
        query_layer=lq,
        injection_layer=linj,
        logical_query_slot=logical_q,
        logical_injection_slot=logical_inj,
        loop_pass=None if loop_pass_raw < 0 else loop_pass_raw,
    )

    rec_hdr_size = struct.calcsize(QMLA_RECORD_HDR_FMT)
    tensor_shape = (num_branches, d_model) if num_branches > 1 else (d_model,)
    tensor_nbytes = num_branches * d_model * 2  # float16

    offset = hdr_size
    records: List[ActivationDumpRecord] = []
    for _ in range(num_records):
        sample_idx, role_flag = struct.unpack_from(QMLA_RECORD_HDR_FMT, raw, offset)
        offset += rec_hdr_size
        h_lq = np.frombuffer(raw, dtype=np.float16, count=num_branches * d_model, offset=offset).reshape(tensor_shape).copy()
        offset += tensor_nbytes
        h_linj = np.frombuffer(raw, dtype=np.float16, count=num_branches * d_model, offset=offset).reshape(tensor_shape).copy()
        offset += tensor_nbytes
        records.append(
            ActivationDumpRecord(
                sample_index=sample_idx,
                role="teacher" if role_flag == 1 else "student",
                h_Lq=h_lq,
                h_Linj=h_linj,
            )
        )
    return header, records


def assemble_distillation_records(
    samples: List[CalibrationSample],
    activation_dump_path: str | pathlib.Path,
    memory_bank_path: str | pathlib.Path,
    memory_index_path: str | pathlib.Path,
    max_k: int = 5,
) -> List[DistillationSampleRecord]:
    """
    Joins CalibrationSamples, a QMLA activation dump from llamAmpere-Ultra,
    and the encoded canonical memory bank into ready-to-train DistillationSampleRecords.
    """
    header, dump_records = read_activation_dump(activation_dump_path)
    with np.load(memory_bank_path, allow_pickle=False) as bank_data:
        vectors = bank_data["vectors"].astype(np.float16)
    text_to_idx: Dict[str, int] = json.loads(
        pathlib.Path(memory_index_path).read_text(encoding="utf-8")
    )

    by_sample: Dict[int, Dict[str, ActivationDumpRecord]] = {}
    for rec in dump_records:
        by_sample.setdefault(rec.sample_index, {})[rec.role] = rec

    assembled: List[DistillationSampleRecord] = []
    for idx, sample in enumerate(samples):
        pair = by_sample.get(idx)
        if not pair or "student" not in pair:
            continue
        if not sample.is_negative_control and "teacher" not in pair:
            continue

        candidate_texts = sample.candidate_memory_texts(max_k=max_k)
        mem_indices = [text_to_idx[t] for t in candidate_texts if t in text_to_idx]
        if mem_indices:
            mem_vecs = vectors[mem_indices]
        else:
            mem_vecs = np.zeros((0, vectors.shape[1]), dtype=np.float16)

        student = pair["student"]
        teacher = pair.get("teacher")
        assembled.append(
            DistillationSampleRecord(
                sample_id=sample.sample_id,
                h_student_Lq=student.h_Lq,
                h_student_Linj=student.h_Linj,
                h_teacher_Linj=teacher.h_Linj if teacher is not None else None,
                memory_vectors=mem_vecs,
                positive_count=sample.positive_memory_count(max_k=max_k),
                is_negative_control=sample.is_negative_control,
                loop_pass=header.loop_pass,
            )
        )
    return assembled


def export_adapter_binary(
    adapter: LatentMemoryAdapter,
    model_spec: ModelMemorySpec,
    output_path: str | pathlib.Path,
    loop_pass: Optional[int] = None,
) -> pathlib.Path:
    """
    Exports LatentMemoryAdapter weights in flat QMLW v1 binary format for direct
    loading in llamAmpere-Ultra (C++ / ggml):
    - W_q: fp16 (d_c, d_model)
    - W_o: fp16 (d_model, d_c) or stacked (num_branches, d_model, d_c) for per_branch_independent
    - gate logits: fp32 vector (1, num_branches, or num_loop_passes)
    """
    target = pathlib.Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    variant_code = VARIANT_TO_CODE.get(adapter.injection_variant, 0)
    resolved_pass = 0 if loop_pass is None else loop_pass
    logical_inj = model_spec.resolve_logical_layer(model_spec.injection_layer, resolved_pass)
    target_pass = -1 if adapter.target_loop_pass is None else adapter.target_loop_pass

    header = struct.pack(
        QMLW_HEADER_FMT,
        QMLW_MAGIC,
        QMLW_VERSION,
        adapter.d_model,
        adapter.d_c,
        adapter.num_branches,
        adapter.num_loop_passes,
        model_spec.query_layer,
        model_spec.injection_layer,
        logical_inj,
        variant_code,
        target_pass,
        adapter.effective_attn_scale,
        adapter.effective_null_logit,
    )

    w_q_fp16 = adapter.w_q.weight.detach().cpu().to(torch.float16).numpy()
    if adapter.w_o_branches is not None:
        w_o_fp16 = np.stack(
            [b.weight.detach().cpu().to(torch.float16).numpy() for b in adapter.w_o_branches],
            axis=0,
        )
    else:
        assert adapter.w_o is not None
        w_o_fp16 = adapter.w_o.weight.detach().cpu().to(torch.float16).numpy()

    if adapter.branch_gates_raw is not None:
        gate_fp32 = adapter.branch_gates_raw.detach().cpu().to(torch.float32).numpy()
    elif adapter.pass_gates_raw is not None:
        gate_fp32 = adapter.pass_gates_raw.detach().cpu().to(torch.float32).numpy()
    else:
        assert adapter.gate_raw is not None
        gate_fp32 = adapter.gate_raw.detach().cpu().to(torch.float32).numpy()

    with target.open("wb") as fh:
        fh.write(header)
        fh.write(np.ascontiguousarray(w_q_fp16).tobytes())
        fh.write(np.ascontiguousarray(w_o_fp16).tobytes())
        fh.write(struct.pack("<I", gate_fp32.size))
        fh.write(np.ascontiguousarray(gate_fp32).tobytes())
    return target


def load_adapter_binary(path: str | pathlib.Path) -> Tuple[Dict[str, object], LatentMemoryAdapter]:
    """Loads a QMLW v1 binary weight file back into a LatentMemoryAdapter."""
    raw = pathlib.Path(path).read_bytes()
    hdr_size = struct.calcsize(QMLW_HEADER_FMT)
    (
        magic,
        version,
        d_model,
        d_c,
        num_branches,
        num_loop_passes,
        query_layer,
        injection_layer,
        logical_inj,
        variant_code,
        target_pass,
        attn_scale,
        null_logit,
    ) = struct.unpack_from(QMLW_HEADER_FMT, raw, 0)

    if magic != QMLW_MAGIC or version != QMLW_VERSION:
        raise ValueError(f"Unsupported QMLW header: magic={magic!r}, version={version}")

    variant = CODE_TO_VARIANT.get(variant_code, "shared")
    adapter = LatentMemoryAdapter(
        d_model=d_model,
        d_c=d_c,
        num_branches=num_branches,
        num_loop_passes=num_loop_passes,
        injection_variant=variant,
        target_loop_pass=None if target_pass < 0 else target_pass,
        init_attn_scale=max(float(attn_scale), 1.0),
        init_null_logit=float(null_logit),
    )

    offset = hdr_size
    wq_count = d_c * d_model
    wq_arr = np.frombuffer(raw, dtype=np.float16, count=wq_count, offset=offset).reshape(d_c, d_model)
    offset += wq_count * 2

    with torch.no_grad():
        adapter.w_q.weight.copy_(torch.from_numpy(wq_arr.astype(np.float32)))
        if adapter.w_o_branches is not None:
            wo_count = num_branches * d_model * d_c
            wo_arr = np.frombuffer(raw, dtype=np.float16, count=wo_count, offset=offset).reshape(
                num_branches, d_model, d_c
            )
            offset += wo_count * 2
            for b_idx, branch in enumerate(adapter.w_o_branches):
                branch.weight.copy_(torch.from_numpy(wo_arr[b_idx].astype(np.float32)))
        else:
            assert adapter.w_o is not None
            wo_count = d_model * d_c
            wo_arr = np.frombuffer(raw, dtype=np.float16, count=wo_count, offset=offset).reshape(d_model, d_c)
            offset += wo_count * 2
            adapter.w_o.weight.copy_(torch.from_numpy(wo_arr.astype(np.float32)))

        (gate_len,) = struct.unpack_from("<I", raw, offset)
        offset += 4
        gate_arr = np.frombuffer(raw, dtype=np.float32, count=gate_len, offset=offset)
        gate_tensor = torch.from_numpy(gate_arr.copy())
        if adapter.branch_gates_raw is not None:
            adapter.branch_gates_raw.copy_(gate_tensor)
        elif adapter.pass_gates_raw is not None:
            adapter.pass_gates_raw.copy_(gate_tensor)
        elif adapter.gate_raw is not None:
            adapter.gate_raw.copy_(gate_tensor)

    meta: Dict[str, object] = {
        "d_model": d_model,
        "d_c": d_c,
        "num_branches": num_branches,
        "num_loop_passes": num_loop_passes,
        "query_layer": query_layer,
        "injection_layer": injection_layer,
        "logical_injection_slot": logical_inj,
        "injection_variant": variant,
        "target_loop_pass": None if target_pass < 0 else target_pass,
    }
    return meta, adapter
