"""
CLI entry point for offline LatentMemoryAdapter training from llamAmpere-Ultra QMLA dumps.
Produces:
- safetensors fp16 checkpoint + UNME transfer manifest.json
- QMLW v1 binary weight file ready for direct loading in llamAmpere-Ultra (C++ / ggml)
"""

import argparse
import pathlib

from models import get_model_config
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter
from runtime.agentionai_fork import assemble_distillation_records, export_adapter_binary
from training.adapter_training import DistillationTrainerConfig, ResidualDistillationTrainer
from training.datasets import load_samples_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a LatentMemoryAdapter offline from QMLA activation dumps."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model alias (qwen3.8-dense, qwen3.8-moe, inkling-2-mini).",
    )
    parser.add_argument("--variant", type=str, default=None, help="Injection variant override.")
    parser.add_argument("--train-jsonl", type=str, default="training/datasets/built/hybrid_calibration_train.jsonl")
    parser.add_argument("--val-jsonl", type=str, default="training/datasets/built/hybrid_calibration_val.jsonl")
    parser.add_argument("--train-qmla", type=str, required=True, help="Path to train .qmla activation dump.")
    parser.add_argument("--val-qmla", type=str, default=None, help="Optional path to val .qmla activation dump.")
    parser.add_argument("--memory-bank", type=str, default="training/datasets/built/hybrid_memory_bank.npz")
    parser.add_argument("--memory-index", type=str, default="training/datasets/built/hybrid_memory_index.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="experiments/results/adapter_out")
    parser.add_argument("--adapter-id", type=str, default=None)
    args = parser.parse_args()

    spec = get_model_config(args.model)
    adapter = LatentMemoryAdapter.from_model_config(spec, injection_variant=args.variant)

    train_samples = load_samples_jsonl(args.train_jsonl)
    train_records = assemble_distillation_records(
        samples=train_samples,
        activation_dump_path=args.train_qmla,
        memory_bank_path=args.memory_bank,
        memory_index_path=args.memory_index,
        max_k=args.top_k,
    )
    if not train_records:
        raise RuntimeError("No training records assembled from the provided QMLA dump.")

    val_records = []
    if args.val_qmla:
        val_samples = load_samples_jsonl(args.val_jsonl)
        val_records = assemble_distillation_records(
            samples=val_samples,
            activation_dump_path=args.val_qmla,
            memory_bank_path=args.memory_bank,
            memory_index_path=args.memory_index,
            max_k=args.top_k,
        )

    trainer = ResidualDistillationTrainer(
        model_spec=spec,
        adapter=adapter,
        config=DistillationTrainerConfig(
            lr=args.lr,
            batch_size=args.batch_size,
            checkpoint_dir=args.output_dir,
        ),
    )

    last_metrics = None
    for epoch in range(1, args.epochs + 1):
        tr = trainer.train_epoch(train_records)
        last_metrics = tr
        msg = (
            f"epoch={epoch:02d}/{args.epochs:02d} "
            f"loss={tr.mean_loss:.5f} mse={tr.mean_mse:.5f} "
            f"cos={tr.mean_cosine_sim:.4f} attn_pos={tr.mean_attn_pos_prob:.3f} "
            f"alpha={adapter.alpha:.4f} ({tr.elapsed_seconds:.1f}s)"
        )
        if val_records:
            va = trainer.evaluate(val_records)
            last_metrics = va
            msg += (
                f" | val_loss={va.mean_loss:.5f} val_cos={va.mean_cosine_sim:.4f} "
                f"val_attn={va.mean_attn_pos_prob:.3f} val_neg_null={va.mean_neg_null_prob:.3f} "
                f"neg/pos={va.mean_neg_delta_norm / max(va.mean_pos_delta_norm, 1e-6):.2f}"
            )
        print(msg, flush=True)

    out_dir = pathlib.Path(args.output_dir)
    adapter_id = args.adapter_id or f"{spec.llamampere_arch}-{adapter.injection_variant}-L{spec.injection_layer}"
    st_path, mf_path = trainer.export_safetensors_and_manifest(
        output_dir=out_dir,
        adapter_id=adapter_id,
        eval_metrics=last_metrics.to_dict() if last_metrics else {},
    )
    qmlw_path = export_adapter_binary(
        adapter=adapter,
        model_spec=spec,
        output_path=out_dir / f"{adapter_id}.qmlw",
    )
    print(f"Exported safetensors: {st_path}")
    print(f"Exported manifest:    {mf_path}")
    print(f"Exported QMLW binary: {qmlw_path}")


if __name__ == "__main__":
    main()
