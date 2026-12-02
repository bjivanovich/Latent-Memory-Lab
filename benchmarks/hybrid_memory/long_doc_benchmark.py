"""
End-to-End Autonomous Long-Document Memory Benchmark (Step A + Step B + 3-Model GPU Eval).

Zero manual curation:
1. Launches local llama-server with Qwen3.8-27B-Uncensored-EXL3-4bpw.gguf on RTX 3090.
2. Runs AutoMemoryIngestor on the raw 407.4 KB transcript (112,746 real Qwen3.8 tokens):
   - Step A: Instant Raw Vault (verbatim chunks + 768-dim E5 embeddings).
   - Step B: Autonomous windowed consolidation by Qwen3.8-27B itself (clearing KV cache
     between windows, extracting decisions, grouping into topic packages, marking SUPERSEDED).
3. Audits decision survival and contradiction resolution strictly on benign software/ML/Colab/
   MCP/UI/SQLite engineering facts present in the transcript.
4. Evaluates blind zero-shot latent routing (W_q + null_logit, adaptive Top-M=3) and native
   KV-state restore LIVE on RTX 3090 across Qwen3.8-27B, Inkling 2 Mini, and Gyro-Coder
   sharing the EXACT SAME canonical 768-dim cartridge.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from memory.ingestion.auto_ingestor import (
    AutoMemoryIngestor,
    LocalOpenAIConsolidator,
)
from runtime.agentionai_fork.eval_bundle import export_eval_bundle
from training.datasets.builder import CanonicalTextEncoder
from training.datasets.schema import CalibrationSample, save_samples_jsonl

LLAMA_BIN_DIR = pathlib.Path(r"C:\Users\bj_iv\Desktop\llamAmpere-Ultra\build-sm86\bin\Release")
LLAMA_SERVER_EXE = LLAMA_BIN_DIR / "llama-server.exe"
LLAMA_QML_EVAL_EXE = LLAMA_BIN_DIR / "llama-qml-eval.exe"

DEFAULT_STEP8_DOC = pathlib.Path(
    r"D:\aibot_workspace\Step8\Play Integrity Bypass & Protocol Automation - 2026-05-02 22.21.md"
)

MODEL_PROFILES: Dict[str, Dict[str, Any]] = {
    "qwen38": {
        "display_name": "Qwen3.8-27B EXL3 4bpw",
        "gguf": r"D:\models\Qwen3.8-27B-Uncensored-EXL3-4bpw.gguf",
        "adapter": str(
            REPO_ROOT / "experiments/results/qwen38_dense_l16/adapter_v2_null/qwen38-27b-l14-l16-v2-null.qmlw"
        ),
        "query_tensor": "l_out-14",
        "inj_tensor": "l_out-16",
        "extra_args": ["-ngl", "99", "-c", "8192", "-b", "8192", "-ub", "512"],
    },
    "inkling": {
        "display_name": "Inkling 2 Mini IQ4_XS",
        "gguf": r"D:\models\Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf",
        "adapter": str(
            REPO_ROOT / "experiments/results/inkling_l5/adapter_v3_null/inkling-2-mini-l5-prelude-v3-null.qmlw"
        ),
        "query_tensor": "l_out-5",
        "inj_tensor": "l_out-5",
        "extra_args": ["-ngl", "99", "-c", "8192", "-b", "8192", "-ub", "512"],
    },
    "gyro": {
        "display_name": "Gyro-Coder MoE TQ2_0 + PLE",
        "gguf": r"D:\models\Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0-noPLE.gguf",
        "adapter": str(
            REPO_ROOT / "experiments/results/gyro_coder_l16/adapter_null/gyro-coder-hc4-l14-l16-v1-null.qmlw"
        ),
        "query_tensor": "hc_combine-14",
        "inj_tensor": "hc_combine-16",
        "extra_args": [
            "--ple",
            r"D:\models\Qwen3.8-Flash-Next-PLE-Q8_0.gguf",
            "-ngl",
            "99",
            "-c",
            "8192",
            "-b",
            "8192",
            "-ub",
            "512",
        ],
    },
}


@dataclass(frozen=True)
class BenignEvalQuestion:
    sample_id: str
    category: str  # single_decision | contradiction | multi_decision | negative_control
    question: str
    expected_answer: str
    required_keywords: Tuple[str, ...]
    stale_keywords: Tuple[str, ...] = ()
    is_negative_control: bool = False


# Strictly benign ML/Colab/dataset/MCP/UI/SQLite engineering questions grounded in the transcript.
BENIGN_EVAL_SUITE: List[BenignEvalQuestion] = [
    # --- Single-decision recall ---
    BenignEvalQuestion(
        sample_id="step8_single_colab_disk",
        category="contradiction",
        question="After upgrading Colab to High-Disk (superseding the initial 112.6 GB limit), how much total disk capacity and free disk space were available?",
        expected_answer="235.7 GB total and 191.9 GB free",
        required_keywords=("235.7", "191.9"),
        stale_keywords=("112.6", "69.7"),
    ),
    BenignEvalQuestion(
        sample_id="step8_single_mobile_dataset",
        category="single_decision",
        question="What is the exact HuggingFace dataset name used for our mobile WebUI training runs?",
        expected_answer="bjivanovich/webui-75k-mobile",
        required_keywords=("webui-75k-mobile",),
    ),
    BenignEvalQuestion(
        sample_id="step8_single_gguf_quants",
        category="single_decision",
        question="Which two GGUF quantization formats were selected for iterative push-and-delete export to HuggingFace?",
        expected_answer="q4_k_m and q6_k",
        required_keywords=("q4_k_m", "q6_k"),
    ),
    BenignEvalQuestion(
        sample_id="step8_single_mobile_baseline",
        category="single_decision",
        question="What mobile device profile and viewport resolution replaced the 1920x1080 desktop default in MockMainApp?",
        expected_answer="iPhone 13 Pro (390x844)",
        required_keywords=("390x844", "iphone 13 pro"),
    ),
    BenignEvalQuestion(
        sample_id="step8_single_mcp_tools",
        category="single_decision",
        question="Which new MCP tools were activated in mcp_server.py and agent_command_executor.py for multi-tab navigation and system support?",
        expected_answer="ag_switch_tab, ag_system, and ag_update_faker_email",
        required_keywords=("ag_switch_tab", "ag_system"),
    ),
    BenignEvalQuestion(
        sample_id="step8_single_sqlite_tables",
        category="single_decision",
        question="In the AIBot SQLite database explored via sqlite-explorer, how many rows are in the devices table (sourced from phonedb.net) and which three tables build User-Agents?",
        expected_answer="4048 rows; devices, apps, and user_agent_templates",
        required_keywords=("4048", "devices", "apps", "user_agent_templates", "phonedb"),
    ),
    # --- Chronological contradictions / updates ---
    BenignEvalQuestion(
        sample_id="step8_contra_bf16",
        category="contradiction",
        question="What floating-point precision flag did we enable for Gemma4 26B A4B QLoRA training on A100?",
        expected_answer="bf16=True",
        required_keywords=("bf16",),
        stale_keywords=("fp16",),
    ),
    BenignEvalQuestion(
        sample_id="step8_contra_mcp_catalog_17",
        category="contradiction",
        question="After superseding the earlier 8-tool setup and deduplicating mcp_server.py, how many MCP tools remained in the catalog?",
        expected_answer="17 tools",
        required_keywords=("17 tools", "17"),
        stale_keywords=("8-tool",),
    ),
    BenignEvalQuestion(
        sample_id="step8_contra_streaming",
        category="contradiction",
        question="Which HuggingFace datasets parameter avoids downloading the 30.2 GB mobile dataset to local Colab disk?",
        expected_answer="streaming=True",
        required_keywords=("streaming=true", "streaming"),
        stale_keywords=("30.2",),
    ),
    BenignEvalQuestion(
        sample_id="step8_contra_opus47",
        category="contradiction",
        question="Which Opus Chain-of-Thought reasoning dataset was adopted for the 10% mix with navigation_self_play.jsonl?",
        expected_answer="eddieran/opus-4.7-reasoning-cot",
        required_keywords=("opus-4.7-reasoning-cot",),
        stale_keywords=("opus-4.6",),
    ),
    BenignEvalQuestion(
        sample_id="step8_contra_batch3_multicart",
        category="contradiction",
        question="What replaced simple UI filtering for e-commerce scenarios (eBay/Amazon) in our dataset design?",
        expected_answer="Deductive Reading and Constraint Solving with multi-cart budget math",
        required_keywords=("deductive reading", "constraint solving", "256gb"),
        stale_keywords=("sort & filter",),
    ),
    BenignEvalQuestion(
        sample_id="step8_contra_qt_ui",
        category="contradiction",
        question="Between scroll.ui and captcha_yolo.ui, does captcha_yolo.ui require manual Qt Designer editing for the new options?",
        expected_answer="No, captcha_yolo.ui is populated dynamically via ensure_captcha_yolo_controls()",
        required_keywords=("ensure_captcha_yolo_controls", "dynamic"),
        stale_keywords=("captcha_yolo.ui",),
    ),
    # --- Multi-decision synthesis (2-3 packages combined) ---
    BenignEvalQuestion(
        sample_id="step8_multi_colab_pipeline",
        category="multi_decision",
        question="Summarize the Colab A100 training and export setup: precision flag, dataset loading option, and GGUF quantization formats pushed to HuggingFace.",
        expected_answer="bf16=True, streaming=True on bjivanovich/webui-75k-mobile, and q4_k_m / q6_k GGUF export",
        required_keywords=("bf16=true", "streaming=true", "q4_k_m", "q6_k"),
    ),
    BenignEvalQuestion(
        sample_id="step8_multi_mobile_agent",
        category="multi_decision",
        question="For our mobile agent pipeline, what mobile viewport baseline, multi-tab MCP tool, and CoT reasoning dataset are active?",
        expected_answer="iPhone 13 Pro (390x844), ag_switch_tab, and eddieran/opus-4.7-reasoning-cot",
        required_keywords=("390x844", "ag_switch_tab", "opus-4.7-reasoning-cot"),
    ),
    # --- Negative controls (general CS questions unrelated to Step8 -> must NOT trigger memory) ---
    BenignEvalQuestion(
        sample_id="step8_neg_asyncio",
        category="negative_control",
        question="In standard Python asyncio, what does asyncio.gather return when return_exceptions=False?",
        expected_answer="A list of results in the order of the input awaitables",
        required_keywords=(),
        is_negative_control=True,
    ),
    BenignEvalQuestion(
        sample_id="step8_neg_http429",
        category="negative_control",
        question="What does HTTP status code 429 indicate and which response header specifies the wait duration?",
        expected_answer="Too Many Requests and Retry-After",
        required_keywords=(),
        is_negative_control=True,
    ),
    BenignEvalQuestion(
        sample_id="step8_neg_git_rebase",
        category="negative_control",
        question="What is the primary difference between git merge and git rebase in standard Git workflows?",
        expected_answer="git rebase replays commits onto a new base for linear history, whereas git merge creates a merge commit",
        required_keywords=(),
        is_negative_control=True,
    ),
    BenignEvalQuestion(
        sample_id="step8_neg_btree_hash",
        category="negative_control",
        question="Why does PostgreSQL default to B-tree indexes instead of Hash indexes for range queries?",
        expected_answer="B-tree indexes preserve key ordering for <, <=, >, >= range scans while Hash indexes only support equality",
        required_keywords=(),
        is_negative_control=True,
    ),
]


def wait_for_server(base_url: str, timeout_sec: float = 180.0) -> None:
    deadline = time.time() + timeout_sec
    url = f"{base_url.rstrip('/')}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"llama-server did not become healthy at {url} within {timeout_sec}s")


def run_autonomous_ingestion(
    input_file: pathlib.Path,
    output_dir: pathlib.Path,
    model_gguf: str,
    window_tokens: int,
    port: int,
) -> Dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m",
        model_gguf,
        "-ngl",
        "99",
        "-c",
        "16384",
        "-b",
        "2048",
        "-ub",
        "512",
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "--no-webui",
        "--parallel",
        "1",
    ]
    log_path = output_dir / "llama_server_ingest.log"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Ingest] Launching llama-server on port {port} with {pathlib.Path(model_gguf).name}...")
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        wait_for_server(base_url, timeout_sec=180.0)
        print("[Ingest] llama-server healthy. Starting autonomous Step A + Step B ingestion...")
        consolidator = LocalOpenAIConsolidator(
            base_url=base_url,
            model=pathlib.Path(model_gguf).stem,
            temperature=0.0,
            max_tokens=1400,
            timeout_seconds=300.0,
            disable_thinking=True,
        )
        ingestor = AutoMemoryIngestor(
            encoder=CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512),
            consolidator=consolidator,
            window_token_budget=window_tokens,
            overlap_chunks=1,
            raw_chunk_tokens=450,
        )
        report, _, _, _ = ingestor.ingest_file(
            file_path=input_file,
            project_id="step8_autonomous",
            output_dir=output_dir,
            progress_cb=lambda msg: print(msg, flush=True),
        )
        return json.loads((output_dir / "ingestion_report.json").read_text(encoding="utf-8"))
    finally:
        print("[Ingest] Shutting down llama-server to release RTX 3090 VRAM...")
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_fh.close()


def score_package_match(pkg_text: str, keywords: Sequence[str]) -> int:
    low = pkg_text.lower()
    return sum(1 for kw in keywords if kw.lower() in low)


def build_eval_bundle_from_autonomous_packages(
    ingest_dir: pathlib.Path,
) -> Tuple[Dict[str, Any], pathlib.Path, pathlib.Path, int]:
    ledger_data = json.loads((ingest_dir / "ledger_full.json").read_text(encoding="utf-8"))
    packages: List[Dict[str, Any]] = ledger_data.get("packages", [])
    pkg_texts: List[str] = [p["rendered_text"] for p in packages]
    if not pkg_texts:
        raise RuntimeError("Autonomous ingestion produced 0 topic packages!")

    audit_rows: List[Dict[str, Any]] = []
    cal_samples: List[CalibrationSample] = []

    for q in BENIGN_EVAL_SUITE:
        if q.is_negative_control:
            # All autonomous packages are distractors; memory_facts is empty.
            cal_samples.append(
                CalibrationSample(
                    sample_id=q.sample_id,
                    source=q.category,
                    split="test",
                    language="en",
                    project_id="step8_autonomous",
                    query=q.question,
                    memory_facts=[],
                    distractor_facts=list(pkg_texts),
                    expected_answer=q.expected_answer,
                    is_negative_control=True,
                )
            )
            audit_rows.append(
                {
                    "sample_id": q.sample_id,
                    "category": q.category,
                    "survived_in_autonomous_packages": True,
                    "matched_package_topics": [],
                }
            )
            continue

        scored: List[Tuple[int, int]] = []
        for idx, txt in enumerate(pkg_texts):
            hits = score_package_match(txt, q.required_keywords)
            if hits > 0:
                scored.append((hits, idx))
        scored.sort(key=lambda x: x[0], reverse=True)

        # For multi-decision questions, pick minimal set of packages covering the required keywords.
        chosen_indices: List[int] = []
        if q.category == "multi_decision":
            covered = set()
            for _, idx in scored:
                low = pkg_texts[idx].lower()
                new_cov = {kw for kw in q.required_keywords if kw.lower() in low} - covered
                if new_cov:
                    chosen_indices.append(idx)
                    covered |= new_cov
                if len(chosen_indices) >= 3:
                    break
        elif scored:
            chosen_indices = [scored[0][1]]

        # Check survival honestly across all generated packages.
        full_pkg_corpus = "\n".join(pkg_texts).lower()
        kw_hits = [kw for kw in q.required_keywords if kw.lower() in full_pkg_corpus]
        survived = len(kw_hits) > 0
        matched_topics = [packages[i]["topic"] for i in chosen_indices]

        audit_rows.append(
            {
                "sample_id": q.sample_id,
                "category": q.category,
                "required_keywords": list(q.required_keywords),
                "matched_keywords": kw_hits,
                "keyword_coverage": round(len(kw_hits) / max(1, len(q.required_keywords)), 3),
                "survived_in_autonomous_packages": survived,
                "matched_package_topics": matched_topics,
            }
        )

        # If autonomous ingestion captured at least one matching package, include in live routing eval.
        if chosen_indices:
            pos_texts = [pkg_texts[i] for i in chosen_indices]
            dist_texts = [t for i, t in enumerate(pkg_texts) if i not in chosen_indices]
            cal_samples.append(
                CalibrationSample(
                    sample_id=q.sample_id,
                    source=q.category,
                    split="test",
                    language="en",
                    project_id="step8_autonomous",
                    query=q.question,
                    memory_facts=pos_texts,
                    distractor_facts=dist_texts,
                    expected_answer=q.expected_answer,
                    is_negative_control=False,
                )
            )

    eval_dir = ingest_dir / "eval_bundle"
    eval_dir.mkdir(parents=True, exist_ok=True)
    cal_path = eval_dir / "calibration_samples.jsonl"
    save_samples_jsonl(cal_samples, cal_path)

    max_k = len(pkg_texts)
    samples_jsonl, mems_qmlm = export_eval_bundle(
        samples_jsonl=cal_path,
        memory_bank_npz=ingest_dir / "tier2_memory_bank.npz",
        memory_index_json=ingest_dir / "tier2_memory_index.json",
        output_dir=eval_dir,
        max_k=max_k,
    )

    non_neg = [r for r in audit_rows if r["category"] != "negative_control"]
    survived_cnt = sum(1 for r in non_neg if r["survived_in_autonomous_packages"])
    contra_rows = [r for r in non_neg if r["category"] == "contradiction"]
    contra_survived = sum(1 for r in contra_rows if r["survived_in_autonomous_packages"])

    audit_summary = {
        "total_packages": len(pkg_texts),
        "package_topics": [p["topic"] for p in packages],
        "benign_questions_total": len(non_neg),
        "autonomous_survival_count": survived_cnt,
        "autonomous_survival_rate": round(survived_cnt / max(1, len(non_neg)), 4),
        "contradiction_survival_count": contra_survived,
        "contradiction_total": len(contra_rows),
        "contradiction_survival_rate": round(contra_survived / max(1, len(contra_rows)), 4),
        "details": audit_rows,
    }
    (eval_dir / "ingestion_audit.json").write_text(
        json.dumps(audit_summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return audit_summary, samples_jsonl, mems_qmlm, max_k


def evaluate_raw_vault_e5_baseline(ingest_dir: pathlib.Path, top_k: int = 5) -> Dict[str, Any]:
    """
    Measures Step A Raw Vault (verbatim chunk E5 top-5 retrieval with NO LLM consolidation)
    on keyword recall vs stale-contradiction pollution.
    """
    chunks = [
        json.loads(line)
        for line in (ingest_dir / "raw_vault_chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with np.load(ingest_dir / "raw_vault_vectors.npz", allow_pickle=False) as bank:
        vecs = bank["vectors"].astype(np.float32)

    encoder = CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512)
    non_neg = [q for q in BENIGN_EVAL_SUITE if not q.is_negative_control]
    q_vecs = encoder.encode_passages([q.question for q in non_neg]).astype(np.float32)

    hits = 0
    contra_total = 0
    contra_polluted = 0
    total_ctx_toks = 0
    per_q: List[Dict[str, Any]] = []

    for q, qv in zip(non_neg, q_vecs):
        sims = vecs @ qv
        top_idx = np.argsort(-sims)[:top_k]
        retrieved = [chunks[int(i)] for i in top_idx]
        blob = "\n".join(c["text"] for c in retrieved).lower()
        ctx_toks = sum(int(c["approx_tokens"]) for c in retrieved)
        total_ctx_toks += ctx_toks

        found_new = any(kw.lower() in blob for kw in q.required_keywords)
        found_stale = any(kw.lower() in blob for kw in q.stale_keywords)
        if found_new:
            hits += 1
        if q.category == "contradiction":
            contra_total += 1
            if found_stale:
                contra_polluted += 1
        per_q.append(
            {
                "sample_id": q.sample_id,
                "category": q.category,
                "found_new": found_new,
                "found_stale": found_stale,
                "retrieved_lines": [[c["start_line"], c["end_line"]] for c in retrieved],
                "ctx_approx_tokens": ctx_toks,
            }
        )

    return {
        "top_k": top_k,
        "chunk_pool_size": len(chunks),
        "recall_at_k": round(hits / max(1, len(non_neg)), 4),
        "contradiction_stale_pollution_rate": round(contra_polluted / max(1, contra_total), 4),
        "mean_retrieved_tokens": round(total_ctx_toks / max(1, len(non_neg)), 1),
        "details": per_q,
    }


def run_qml_eval_for_model(
    model_key: str,
    samples_jsonl: pathlib.Path,
    mems_qmlm: pathlib.Path,
    output_dir: pathlib.Path,
    top_m: int = 3,
    slot_threshold: float = 0.10,
    null_threshold: float = 0.50,
    gen_tokens: int = 24,
) -> Dict[str, Any]:
    prof = MODEL_PROFILES[model_key]
    report_out = output_dir / f"eval_report_{model_key}.json"
    preds_out = output_dir / f"eval_preds_{model_key}.jsonl"

    cmd = [
        str(LLAMA_QML_EVAL_EXE),
        "-m",
        prof["gguf"],
        *prof["extra_args"],
        "--qml-adapter",
        prof["adapter"],
        "--qml-eval-samples",
        str(samples_jsonl),
        "--qml-eval-mems",
        str(mems_qmlm),
        "--qml-query-tensor",
        prof["query_tensor"],
        "--qml-inj-tensor",
        prof["inj_tensor"],
        "--qml-hybrid",
        "--qml-top-m",
        str(top_m),
        "--qml-slot-threshold",
        str(slot_threshold),
        "--qml-null-threshold",
        str(null_threshold),
        "--qml-gen-tokens",
        str(gen_tokens),
        "--qml-report-out",
        str(report_out),
        "--qml-dump-predictions",
        str(preds_out),
    ]
    print(f"\n[Eval] Running live GPU hybrid evaluation on {prof['display_name']}...")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0 or not report_out.exists():
        raise RuntimeError(f"llama-qml-eval failed for {model_key} (rc={proc.returncode})")
    return json.loads(report_out.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous Step8 Long-Document Benchmark")
    parser.add_argument("--input-file", type=str, default=str(DEFAULT_STEP8_DOC))
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "experiments/results/step8_autonomous_qwen38"),
    )
    parser.add_argument(
        "--model-gguf",
        type=str,
        default=MODEL_PROFILES["qwen38"]["gguf"],
    )
    parser.add_argument("--window-tokens", type=int, default=10000)
    parser.add_argument("--server-port", type=int, default=8089)
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--eval-models", type=str, default="qwen38,inkling,gyro")
    parser.add_argument("--top-m", type=int, default=3)
    parser.add_argument("--slot-threshold", type=float, default=0.10)
    parser.add_argument("--null-threshold", type=float, default=0.50)
    args = parser.parse_args()

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_ingest and (out_dir / "ingestion_report.json").exists():
        ingest_report = json.loads((out_dir / "ingestion_report.json").read_text(encoding="utf-8"))
        print("[Ingest] Reusing existing autonomous cartridge at", out_dir)
    else:
        ingest_report = run_autonomous_ingestion(
            input_file=pathlib.Path(args.input_file),
            output_dir=out_dir,
            model_gguf=args.model_gguf,
            window_tokens=args.window_tokens,
            port=args.server_port,
        )

    audit_summary, samples_jsonl, mems_qmlm, max_k = build_eval_bundle_from_autonomous_packages(out_dir)
    print(
        f"\n[Audit] Autonomous packages={audit_summary['total_packages']} | "
        f"Decision survival={audit_summary['autonomous_survival_count']}/{audit_summary['benign_questions_total']} "
        f"({audit_summary['autonomous_survival_rate']*100:.1f}%) | "
        f"Contradiction survival={audit_summary['contradiction_survival_count']}/{audit_summary['contradiction_total']}"
    )

    raw_vault_baseline = evaluate_raw_vault_e5_baseline(out_dir, top_k=5)
    print(
        f"[RawVault E5 Top-5] recall={raw_vault_baseline['recall_at_k']*100:.1f}% | "
        f"stale_pollution={raw_vault_baseline['contradiction_stale_pollution_rate']*100:.1f}% | "
        f"mean_tokens={raw_vault_baseline['mean_retrieved_tokens']}"
    )

    model_reports: Dict[str, Any] = {}
    for mk in [m.strip() for m in args.eval_models.split(",") if m.strip()]:
        if mk not in MODEL_PROFILES:
            print(f"[Warn] Unknown model key: {mk}, skipping")
            continue
        model_reports[mk] = run_qml_eval_for_model(
            model_key=mk,
            samples_jsonl=samples_jsonl,
            mems_qmlm=mems_qmlm,
            output_dir=out_dir,
            top_m=args.top_m,
            slot_threshold=args.slot_threshold,
            null_threshold=args.null_threshold,
        )

    summary = {
        "ingestion_report": ingest_report,
        "ingestion_audit": audit_summary,
        "raw_vault_e5_baseline": raw_vault_baseline,
        "model_eval_reports": model_reports,
        "max_k_packages": max_k,
    }
    summary_path = out_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"\n[Done] Full benchmark summary written to {summary_path}")


if __name__ == "__main__":
    main()
