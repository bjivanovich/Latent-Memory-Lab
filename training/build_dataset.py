"""
CLI entry point to build and encode the hybrid calibration dataset for Qwen-Memory-Lab.
Combines LongMemEval oracle samples with zero-leakage project/counterfactual memory samples,
encodes unique memory passages with intfloat/multilingual-e5-base (768-dim, CPU),
and exports Teacher/Student prompt batches ready for llamAmpere-Ultra.
"""

import argparse
from runtime.agentionai_fork import export_calibration_prompts
from training.datasets import (
    CanonicalTextEncoder,
    HybridDatasetBuilder,
    load_samples_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and encode the Qwen-Memory-Lab hybrid calibration dataset."
    )
    parser.add_argument("--num-projects", type=int, default=150)
    parser.add_argument("--output-dir", type=str, default="training/datasets/built")
    parser.add_argument("--cache-dir", type=str, default="training/datasets/cache")
    parser.add_argument("--encoder", type=str, choices=["e5_local", "hash"], default="e5_local")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-longmemeval", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    encoder = CanonicalTextEncoder(mode=args.encoder, batch_size=args.batch_size)
    builder = HybridDatasetBuilder(
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        encoder=encoder,
    )
    built = builder.build(
        num_projects=args.num_projects,
        include_longmemeval=not args.no_longmemeval,
        allow_download=not args.no_download,
        encode_bank=True,
        seed=args.seed,
    )

    for split in ("train", "val", "test"):
        samples = load_samples_jsonl(f"{args.output_dir}/hybrid_calibration_{split}.jsonl")
        export_calibration_prompts(samples, f"{args.output_dir}/prompts_{split}.jsonl")

    print("Hybrid calibration dataset built successfully:")
    print(f"  Output directory: {built.output_dir}")
    print(f"  Splits:           {built.split_counts}")
    print(f"  Sources:          {built.source_counts}")
    print(f"  Unique memories:  {built.unique_memories_encoded}")
    print(f"  Encoder:          {built.encoder_signature}")


if __name__ == "__main__":
    main()
