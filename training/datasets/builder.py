"""
Hybrid calibration dataset builder and canonical 768-dim memory bank encoder.
Combines:
1. Real conversational memory benchmark (LongMemEval oracle split)
2. Programmatic zero-leakage project memory, counterfactuals, and negative controls
Encodes deduplicated canonical memory vectors via local intfloat/multilingual-e5-base (CPU, 0 VRAM)
or a deterministic hash encoder for fast unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import pathlib
from typing import Dict, List, Optional, Tuple
import numpy as np

from training.datasets.schema import CalibrationSample, save_samples_jsonl

DEFAULT_E5_LOCAL_CACHE = (
    pathlib.Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--intfloat--multilingual-e5-base"
    / "snapshots"
)


def _l2_normalize_fp16(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-8, norms, 1.0)
    normalized = np.where(norms > 1e-8, arr / safe_norms, 0.0)
    return normalized.astype(np.float16)


class CanonicalTextEncoder:
    """
    Encodes memory passages and queries into L2-normalized 768-dim float16 vectors.
    Supports:
    - mode="e5_local": loads intfloat/multilingual-e5-base from local HF cache (CPU, 0 VRAM).
    - mode="hash": fast deterministic 768-dim pseudo-embeddings for unit tests only.
    """

    def __init__(
        self,
        mode: str = "e5_local",
        dim: int = 768,
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 256,
        model_path: Optional[str | pathlib.Path] = None,
    ) -> None:
        self.mode = mode
        self.dim = dim
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._model_path = pathlib.Path(model_path) if model_path else None
        self._tokenizer = None
        self._model = None

    @property
    def signature(self) -> str:
        if self.mode == "e5_local":
            return f"unme-mE5b:1.0.0:{self.dim}:fp16:cosine"
        return f"unme-hash-test:1.0.0:{self.dim}:fp16:cosine"

    def _resolve_e5_snapshot(self) -> pathlib.Path:
        if self._model_path is not None and self._model_path.exists():
            return self._model_path
        if DEFAULT_E5_LOCAL_CACHE.exists():
            snapshots = sorted(
                [p for p in DEFAULT_E5_LOCAL_CACHE.iterdir() if p.is_dir()]
            )
            if snapshots:
                return snapshots[0]
        raise FileNotFoundError(
            f"Local multilingual-e5-base snapshot not found under {DEFAULT_E5_LOCAL_CACHE}"
        )

    def _ensure_e5_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        snapshot = self._resolve_e5_snapshot()
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot), local_files_only=True
        )
        self._model = AutoModel.from_pretrained(
            str(snapshot), local_files_only=True
        )
        self._model.eval()
        self._model.to(self.device)
        self._torch = torch

    def _encode_hash(self, texts: List[str]) -> np.ndarray:
        rows = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            reps = (self.dim // len(digest)) + 1
            raw = bytearray(digest * reps)[: self.dim]
            rows[i] = np.frombuffer(bytes(raw), dtype=np.uint8).astype(np.float32) - 127.5
        return _l2_normalize_fp16(rows)

    def encode_passages(self, texts: List[str]) -> np.ndarray:
        """Encodes passage strings into (N, dim) float16 L2-normalized vectors."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float16)

        prefixed = [f"passage: {t}" for t in texts]
        if self.mode == "hash":
            return self._encode_hash(prefixed)

        self._ensure_e5_loaded()
        torch = self._torch
        chunks: List[np.ndarray] = []
        for start in range(0, len(prefixed), self.batch_size):
            batch = prefixed[start : start + self.batch_size]
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = self._model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-8)
            chunks.append(pooled.cpu().float().numpy())
        return _l2_normalize_fp16(np.concatenate(chunks, axis=0))


@dataclass
class BuiltHybridDataset:
    output_dir: pathlib.Path
    split_counts: Dict[str, int]
    source_counts: Dict[str, int]
    unique_memories_encoded: int
    encoder_signature: str
    manifest_path: pathlib.Path
    memory_bank_path: pathlib.Path


class HybridDatasetBuilder:
    """
    Assembles, deduplicates, encodes, and persists the hybrid calibration dataset.
    """

    def __init__(
        self,
        output_dir: str | pathlib.Path = "training/datasets/built",
        cache_dir: str | pathlib.Path = "training/datasets/cache",
        encoder: Optional[CanonicalTextEncoder] = None,
    ) -> None:
        self.output_dir = pathlib.Path(output_dir)
        self.cache_dir = pathlib.Path(cache_dir)
        self.encoder = encoder or CanonicalTextEncoder(mode="e5_local")

    def build(
        self,
        num_projects: int = 150,
        include_longmemeval: bool = True,
        longmemeval_max_samples: Optional[int] = None,
        allow_download: bool = True,
        encode_bank: bool = True,
        seed: int = 42,
    ) -> BuiltHybridDataset:
        """Builds train/val/test JSONL splits and optionally encodes the canonical memory bank."""
        from training.datasets.longmemeval_loader import load_longmemeval_samples
        from training.datasets.project_memory_generator import generate_project_memory_dataset

        self.output_dir.mkdir(parents=True, exist_ok=True)
        samples: List[CalibrationSample] = generate_project_memory_dataset(
            num_projects=num_projects,
            seed=seed,
        )

        longmemeval_loaded = 0
        if include_longmemeval:
            lme_samples = load_longmemeval_samples(
                cache_dir=self.cache_dir,
                seed=seed,
                max_samples=longmemeval_max_samples,
                allow_download=allow_download,
            )
            samples.extend(lme_samples)
            longmemeval_loaded = len(lme_samples)

        splits: Dict[str, List[CalibrationSample]] = {"train": [], "val": [], "test": []}
        source_counts: Dict[str, int] = {}
        unique_texts: List[str] = []
        text_to_idx: Dict[str, int] = {}

        for sample in samples:
            splits.setdefault(sample.split, []).append(sample)
            source_counts[sample.source] = source_counts.get(sample.source, 0) + 1
            for fact in sample.candidate_memory_texts(max_k=8):
                if fact not in text_to_idx:
                    text_to_idx[fact] = len(unique_texts)
                    unique_texts.append(fact)

        for split_name, split_samples in splits.items():
            save_samples_jsonl(
                split_samples, self.output_dir / f"hybrid_calibration_{split_name}.jsonl"
            )

        memory_bank_path = self.output_dir / "hybrid_memory_bank.npz"
        if encode_bank:
            vectors = self.encoder.encode_passages(unique_texts)
            np.savez_compressed(
                memory_bank_path,
                vectors=vectors,
                encoder_signature=np.array(self.encoder.signature),
            )
            (self.output_dir / "hybrid_memory_index.json").write_text(
                json.dumps(text_to_idx, ensure_ascii=True),
                encoding="utf-8",
            )

        manifest = {
            "total_samples": len(samples),
            "split_counts": {k: len(v) for k, v in splits.items()},
            "source_counts": source_counts,
            "longmemeval_loaded": longmemeval_loaded,
            "unique_memories": len(unique_texts),
            "encoder_signature": self.encoder.signature if encode_bank else "unencoded",
            "seed": seed,
        }
        manifest_path = self.output_dir / "hybrid_calibration_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )

        return BuiltHybridDataset(
            output_dir=self.output_dir,
            split_counts=manifest["split_counts"],
            source_counts=source_counts,
            unique_memories_encoded=len(unique_texts) if encode_bank else 0,
            encoder_signature=manifest["encoder_signature"],
            manifest_path=manifest_path,
            memory_bank_path=memory_bank_path,
        )
