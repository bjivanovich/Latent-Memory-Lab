"""
Tests for Step 3A:
- Hybrid calibration dataset builder (project memory + counterfactuals + LongMemEval parser + negative controls)
- Offline ResidualDistillationTrainer (Teacher-Student & Surrogate objectives across Dense, 4-branch MoE, and Looped Inkling)
- llamAmpere-Ultra binary bridge (QMLA activation dumps, QMLW adapter weights, prompt export, safetensors manifest)
"""

import json
import pathlib
import tempfile
import unittest
import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors

from models import InklingMiniConfig, QwenDenseConfig, QwenMoEConfig
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter
from runtime.agentionai_fork import (
    ActivationDumpRecord,
    assemble_distillation_records,
    export_adapter_binary,
    export_calibration_prompts,
    export_eval_bundle,
    load_adapter_binary,
    read_activation_dump,
    write_activation_dump,
)
from training.adapter_training import (
    DistillationSampleRecord,
    DistillationTrainerConfig,
    ResidualDistillationTrainer,
)
from training.datasets import (
    CanonicalTextEncoder,
    HybridDatasetBuilder,
    generate_project_memory_dataset,
    load_samples_jsonl,
    parse_longmemeval_records,
)


class TestTrainingAndLlamAmpereBridge(unittest.TestCase):

    def test_project_generator_split_hygiene_and_bilingual_coverage(self):
        samples = generate_project_memory_dataset(num_projects=30, seed=42)
        self.assertGreater(len(samples), 200)

        # Verify strict project_id isolation across train/val/test
        split_projects = {"train": set(), "val": set(), "test": set()}
        sources = set()
        langs = set()
        for s in samples:
            split_projects[s.split].add(s.project_id)
            sources.add(s.source)
            langs.add(s.language)
            if s.is_negative_control:
                self.assertEqual(s.memory_facts, [])
                self.assertGreater(len(s.distractor_facts), 0)
            else:
                self.assertGreater(len(s.memory_facts), 0)
                self.assertIn("Context Memory:", s.teacher_prompt())
                self.assertNotIn("Context Memory:", s.student_prompt())

        self.assertTrue(split_projects["train"].isdisjoint(split_projects["val"]))
        self.assertTrue(split_projects["train"].isdisjoint(split_projects["test"]))
        self.assertTrue(split_projects["val"].isdisjoint(split_projects["test"]))
        self.assertIn("project_memory", sources)
        self.assertIn("counterfactual", sources)
        self.assertIn("negative_control", sources)
        self.assertEqual(langs, {"en", "es"})

    def test_longmemeval_parser_extracts_evidence_distractors_and_abstention(self):
        mock_raw = [
            {
                "question_id": "abc123",
                "question_type": "single-session-user",
                "question": "Which database did I choose for my home server?",
                "answer": "DuckDB",
                "question_date": "2026/05/10",
                "haystack_dates": ["2026/04/01"],
                "haystack_sessions": [
                    [
                        {"role": "user", "content": "I am setting up a new Linux home server in the garage.", "has_answer": False},
                        {"role": "user", "content": "After testing SQLite and Postgres, I chose DuckDB for my home server analytics.", "has_answer": True},
                    ]
                ],
            },
            {
                "question_id": "xyz999_abs",
                "question_type": "single-session-user",
                "question": "What is my cat's veterinarian phone number?",
                "answer": "I do not have that information.",
                "question_date": "2026/05/10",
                "haystack_dates": ["2026/04/02"],
                "haystack_sessions": [
                    [
                        {"role": "user", "content": "I took my dog to the park near downtown this afternoon.", "has_answer": False},
                    ]
                ],
            },
        ]
        parsed = parse_longmemeval_records(mock_raw, seed=1)
        self.assertEqual(len(parsed), 2)
        by_id = {s.sample_id: s for s in parsed}
        self.assertFalse(by_id["lme_abc123"].is_negative_control)
        self.assertEqual(len(by_id["lme_abc123"].memory_facts), 1)
        self.assertIn("DuckDB", by_id["lme_abc123"].memory_facts[0])
        self.assertTrue(by_id["lme_xyz999_abs"].is_negative_control)
        self.assertEqual(by_id["lme_xyz999_abs"].memory_facts, [])

    def test_teacher_student_distillation_convergence_all_topologies(self):
        torch.manual_seed(123)
        rng = np.random.default_rng(123)
        d_c = 16

        # Test 1: Dense single-trunk (Qwen3.8-27B scaled)
        d_dense = 32
        spec_dense = QwenDenseConfig(d_model=d_dense, canonical_dim=d_c)
        adapter_dense = LatentMemoryAdapter.from_model_config(spec_dense, init_gate_bias=-1.0)
        trainer_dense = ResidualDistillationTrainer(
            model_spec=spec_dense,
            adapter=adapter_dense,
            config=DistillationTrainerConfig(lr=5e-3, lambda_reg=1e-4, lambda_cos=0.3, lambda_attn=0.2),
        )

        # Synthetic learnable mapping: target delta = linear projection of the positive memory slot 0
        true_proj = rng.standard_normal((d_c, d_dense)).astype(np.float32) * 0.2
        records = []
        for i in range(16):
            h_lq = rng.standard_normal(d_dense).astype(np.float16)
            h_linj = rng.standard_normal(d_dense).astype(np.float16)
            mem = rng.standard_normal((5, d_c)).astype(np.float32)
            mem /= np.linalg.norm(mem, axis=-1, keepdims=True) + 1e-8
            is_neg = i >= 12
            if is_neg:
                h_teacher = None
                pos_count = 0
            else:
                delta_true = mem[0] @ true_proj
                h_teacher = (h_linj.astype(np.float32) + delta_true).astype(np.float16)
                pos_count = 1
            records.append(
                DistillationSampleRecord(
                    sample_id=f"rec_{i}",
                    h_student_Lq=h_lq,
                    h_student_Linj=h_linj,
                    h_teacher_Linj=h_teacher,
                    memory_vectors=mem.astype(np.float16),
                    positive_count=pos_count,
                    is_negative_control=is_neg,
                )
            )

        m_start = trainer_dense.evaluate(records)
        for _ in range(25):
            trainer_dense.train_epoch(records)
        m_end = trainer_dense.evaluate(records)

        self.assertLess(m_end.mean_loss, m_start.mean_loss * 0.5)
        self.assertGreater(m_end.mean_cosine_sim, m_start.mean_cosine_sim)

        # Test 2: 4-branch MoE (Qwen3.8-Flash-Next scaled)
        d_moe = 24
        spec_moe = QwenMoEConfig(d_model=d_moe, canonical_dim=d_c)
        adapter_moe = LatentMemoryAdapter.from_model_config(
            spec_moe, injection_variant="branch_conditioned", init_gate_bias=-1.0
        )
        trainer_moe = ResidualDistillationTrainer(
            model_spec=spec_moe,
            adapter=adapter_moe,
            config=DistillationTrainerConfig(lr=5e-3),
        )
        moe_records = [
            DistillationSampleRecord(
                sample_id="moe_0",
                h_student_Lq=rng.standard_normal((4, d_moe)).astype(np.float16),
                h_student_Linj=rng.standard_normal((4, d_moe)).astype(np.float16),
                h_teacher_Linj=rng.standard_normal((4, d_moe)).astype(np.float16),
                memory_vectors=rng.standard_normal((5, d_c)).astype(np.float16),
                positive_count=1,
            )
        ]
        moe_before = trainer_moe.evaluate(moe_records).mean_loss
        for _ in range(15):
            trainer_moe.train_epoch(moe_records)
        moe_after = trainer_moe.evaluate(moe_records).mean_loss
        self.assertLess(moe_after, moe_before)

        # Test 3: Looped Inkling 2 Mini (pass_conditioned) + Surrogate objective
        d_ink = 24
        spec_ink = InklingMiniConfig(d_model=d_ink, canonical_dim=d_c)
        adapter_ink = LatentMemoryAdapter.from_model_config(
            spec_ink, injection_variant="pass_conditioned", init_gate_bias=-1.0
        )
        trainer_ink = ResidualDistillationTrainer(
            model_spec=spec_ink,
            adapter=adapter_ink,
            config=DistillationTrainerConfig(objective="surrogate", lr=5e-3),
        )
        ink_records = [
            DistillationSampleRecord(
                sample_id=f"ink_p{p}",
                h_student_Lq=rng.standard_normal(d_ink).astype(np.float16),
                h_student_Linj=rng.standard_normal(d_ink).astype(np.float16),
                g_inj=rng.standard_normal(d_ink).astype(np.float16),
                memory_vectors=rng.standard_normal((4, d_c)).astype(np.float16),
                positive_count=1,
                loop_pass=p,
            )
            for p in range(3)
        ]
        ink_before = trainer_ink.evaluate(ink_records).mean_loss
        for _ in range(10):
            trainer_ink.train_epoch(ink_records)
        ink_after = trainer_ink.evaluate(ink_records).mean_loss
        self.assertLess(ink_after, ink_before)

    def test_end_to_end_dataset_builder_and_llamampere_binary_bridge(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            encoder = CanonicalTextEncoder(mode="hash", dim=32)
            builder = HybridDatasetBuilder(output_dir=tmp / "built", encoder=encoder)
            built = builder.build(
                num_projects=10,
                include_longmemeval=False,
                encode_bank=True,
                seed=7,
            )

            self.assertTrue(built.manifest_path.exists())
            self.assertTrue(built.memory_bank_path.exists())
            train_samples = load_samples_jsonl(tmp / "built" / "hybrid_calibration_train.jsonl")
            self.assertGreater(len(train_samples), 10)

            # Export prompts for llamAmpere-Ultra
            prompts_path = export_calibration_prompts(train_samples[:6], tmp / "prompts.jsonl")
            prompt_lines = [json.loads(line) for line in prompts_path.read_text(encoding="utf-8").splitlines()]
            self.assertGreaterEqual(len(prompt_lines), 6)

            # Simulate QMLA activation dump from llamAmpere-Ultra (Inkling 2 Mini loop pass 1)
            spec = InklingMiniConfig(d_model=24, canonical_dim=32, query_layer=10, injection_layer=10)
            rng = np.random.default_rng(9)
            dump_records = []
            for idx, sample in enumerate(train_samples[:6]):
                dump_records.append(
                    ActivationDumpRecord(
                        sample_index=idx,
                        role="student",
                        h_Lq=rng.standard_normal(24).astype(np.float16),
                        h_Linj=rng.standard_normal(24).astype(np.float16),
                    )
                )
                if not sample.is_negative_control:
                    dump_records.append(
                        ActivationDumpRecord(
                            sample_index=idx,
                            role="teacher",
                            h_Lq=rng.standard_normal(24).astype(np.float16),
                            h_Linj=rng.standard_normal(24).astype(np.float16),
                        )
                    )

            dump_path = write_activation_dump(
                records=dump_records,
                model_spec=spec,
                output_path=tmp / "inkling_acts.qmla",
                query_layer=10,
                injection_layer=10,
                loop_pass=1,
            )
            header, read_back = read_activation_dump(dump_path)
            self.assertEqual(header.num_records, len(dump_records))
            self.assertEqual(header.logical_injection_slot, 28)  # 24 + 0*12 + (10-6) = 28
            self.assertEqual(header.loop_pass, 1)
            self.assertEqual(len(read_back), len(dump_records))

            # Assemble ready-to-train DistillationSampleRecords
            assembled = assemble_distillation_records(
                samples=train_samples[:6],
                activation_dump_path=dump_path,
                memory_bank_path=built.memory_bank_path,
                memory_index_path=tmp / "built" / "hybrid_memory_index.json",
                max_k=5,
            )
            self.assertEqual(len(assembled), 6)
            self.assertEqual(assembled[0].memory_vectors.shape[1], 32)

            # Train + export safetensors/manifest + export/reload QMLW binary for C++
            adapter = LatentMemoryAdapter.from_model_config(spec, injection_variant="pass_conditioned")
            trainer = ResidualDistillationTrainer(model_spec=spec, adapter=adapter)
            metrics = trainer.train_epoch(assembled)

            st_path, mf_path = trainer.export_safetensors_and_manifest(
                output_dir=tmp / "export",
                adapter_id="inkling-2-mini-l10-p1-v1",
                eval_metrics=metrics.to_dict(),
            )
            self.assertTrue(st_path.exists())
            self.assertTrue(mf_path.exists())
            st_tensors = load_safetensors(str(st_path))
            self.assertEqual(st_tensors["w_q.weight"].dtype, torch.float16)

            qmlw_path = export_adapter_binary(adapter, spec, tmp / "adapter.qmlw", loop_pass=1)
            meta, reloaded = load_adapter_binary(qmlw_path)
            self.assertEqual(meta["logical_injection_slot"], 28)
            self.assertEqual(meta["injection_variant"], "pass_conditioned")
            self.assertTrue(
                torch.allclose(
                    adapter.w_q.weight.half().float(),
                    reloaded.w_q.weight,
                    atol=1e-3,
                )
            )
            self.assertTrue(
                torch.allclose(adapter.pass_gates_raw, reloaded.pass_gates_raw, atol=1e-6)
            )
            self.assertAlmostEqual(
                adapter.effective_null_logit, reloaded.effective_null_logit, places=5
            )

            # Verify eval bundle export for llama-qml-eval
            eval_s, eval_m = export_eval_bundle(
                samples_jsonl=tmp / "built" / "hybrid_calibration_train.jsonl",
                memory_bank_npz=built.memory_bank_path,
                memory_index_json=tmp / "built" / "hybrid_memory_index.json",
                output_dir=tmp / "eval_bundle",
                max_k=5,
                max_samples=6,
            )
            self.assertTrue(eval_s.exists())
            self.assertTrue(eval_m.exists())
            self.assertGreater(eval_m.stat().st_size, 16)


if __name__ == "__main__":
    unittest.main()
