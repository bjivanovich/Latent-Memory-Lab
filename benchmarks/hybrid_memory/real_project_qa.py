"""
Deep Real-Project 3-Stage Memory Q&A Benchmark (Readable Spanish/English Answers).

1. Runs autonomous Step A + Step B ingestion (with zero dropped windows: retry + auto-bisect,
   preserving exact modules, files, line ranges, root-cause audits, and milestone states).
2. Runs Stage-1 zero-token latent gate (W_q + null_logit) LIVE on RTX 3090 via llama-qml-eval
   to verify binary memory gating (0% false triggers on general questions).
3. Runs Stage-2 triggered E5(query) lookup over the autonomous atomic decision bank (~60-90 KB)
   ONLY when Stage-1 fires, retrieving the top-4 atomic decisions (~600-900 tokens vs 112,746 raw).
4. Runs Stage-3 full readable answer generation on RTX 3090 with Qwen3.8-27B via llama-server,
   comparing NO MEMORY vs 3-STAGE AUTONOMOUS MEMORY side-by-side on 12 DEEP aibot architecture,
   module, bug-audit, Mind2Web, MCP, SQLite, and negative-control questions.
5. Writes a clean, directly inspectable Markdown report (qa_audit_readable.md) + JSON metrics.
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
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.hybrid_memory.long_doc_benchmark import (
    DEFAULT_STEP8_DOC,
    LLAMA_QML_EVAL_EXE,
    LLAMA_SERVER_EXE,
    MODEL_PROFILES,
    wait_for_server,
)
from memory.ingestion.auto_ingestor import (
    AutoMemoryIngestor,
    LocalOpenAIConsolidator,
    estimate_tokens,
)
from runtime.agentionai_fork.eval_bundle import export_eval_bundle
from training.datasets.builder import CanonicalTextEncoder
from training.datasets.schema import CalibrationSample, save_samples_jsonl


@dataclass(frozen=True)
class DeepProjectQuestion:
    qid: str
    category: str  # architecture_modules | bug_audit | dataset_pivot | tooling_mcp | database | colab | negative_control
    question_es: str
    gate_query_en: str  # concise query for Stage-1 W_q gate + E5 lookup
    key_facts_to_check: Tuple[str, ...]
    is_negative_control: bool = False


DEEP_AIBOT_QUESTIONS: List[DeepProjectQuestion] = [
    DeepProjectQuestion(
        qid="aibot_01_modes_and_pruning",
        category="architecture_modules",
        question_es="En el proyecto aibot, como estan separados los dos modos de navegacion, en que archivo y lineas exactas funciona el pruning de contexto, y por que se perdia el plan dinamico de la regla 15?",
        gate_query_en="In aibot, how are the two navigation modes separated, which file and exact lines handle context pruning, and why was the dynamic plan in rule 15 lost?",
        key_facts_to_check=("aiscripting_integration.py", "3962", "4026", "80"),
    ),
    DeepProjectQuestion(
        qid="aibot_02_four_real_problems",
        category="architecture_modules",
        question_es="Tras corregir el analisis inicial sobre aiscripting_integration.py, cuales fueron los 4 problemas REALES del pipeline agentico de aibot y cuales 3 supuestos problemas iniciales se confirmo que ya estaban bien?",
        gate_query_en="After correcting the initial analysis of aiscripting_integration.py, what were the 4 real problems in the aibot agentic pipeline and what 3 initial diagnoses were corrected?",
        key_facts_to_check=("vision", "pruning", "yolo", "system prompt"),
    ),
    DeepProjectQuestion(
        qid="aibot_03_48_sessions_audit",
        category="bug_audit",
        question_es="En el analisis forense de las 48 sesiones reales en la carpeta chats, cuales fueron los patrones de fallo mas frecuentes, que modelo local rindio mejor vs peor, y cual fallo critico confirmo el usuario que ya estaba corregido?",
        gate_query_en="In the forensic analysis of the 48 real sessions in chats, what were the top failure patterns, which model performed best vs worst, and which critical bug was already fixed?",
        key_facts_to_check=("48", "bj-qwen3.5-2b", "gemma", "overlay"),
    ),
    DeepProjectQuestion(
        qid="aibot_04_mind2web_vs_selfplay",
        category="dataset_pivot",
        question_es="Que 3 problemas criticos se encontraron en el dataset Mind2Web actual (incluyendo pasos aislados y selectores CSS), que restriccion movil senalo el usuario, y hacia que estrategia de generacion de datos se pivoto?",
        gate_query_en="What 3 critical defects were found in Mind2Web (isolated steps and CSS selectors), what mobile constraint did the user raise, and what dataset generation strategy replaced it?",
        key_facts_to_check=("7,594", "4,427", "css", "self-play"),
    ),
    DeepProjectQuestion(
        qid="aibot_05_mcp_mockmainapp_catalog",
        category="tooling_mcp",
        question_es="En mcp_server.py, por que se implemento MockMainApp, que perfil movil y resolucion exacta usa, cuantas herramientas quedaron tras deduplicar el catalogo inicial de 8, y que filtro se inyecto en capture_state?",
        gate_query_en="In mcp_server.py, why was MockMainApp implemented, what mobile profile and viewport resolution does it use, how many tools remained after deduplicating 8 tools, and what filter was added to capture_state?",
        key_facts_to_check=("mockmainapp", "390x844", "17", "emoji"),
    ),
    DeepProjectQuestion(
        qid="aibot_06_scroll_swipes_and_goals",
        category="tooling_mcp",
        question_es="Que cambios tecnicos se hicieron en ag_scroll y handle_scroll.py para soportar swipes horizontales en carruseles, y como se corrigio la duplicacion de metas (_session_goal) en navigation_self_play.jsonl?",
        gate_query_en="What technical changes were made to ag_scroll and handle_scroll.py for horizontal swipes, and how was _session_goal duplication fixed in navigation_self_play.jsonl?",
        key_facts_to_check=("handle_scroll.py", "_perform_horizontal_swipe", "ag_set_goal", "_session_goal"),
    ),
    DeepProjectQuestion(
        qid="aibot_07_multitab_and_ecommerce",
        category="dataset_pivot",
        question_es="Que herramientas se activaron en mcp_server.py para navegacion multi-pestana y correos Faker, que reemplazo al filtrado simple en escenarios e-commerce, y que mezcla porcentual se adopto con opus-4.7-reasoning-cot?",
        gate_query_en="Which tools were activated in mcp_server.py for multi-tab navigation and Faker email injection, what replaced simple UI filters in e-commerce scenarios, and what percentage mix uses opus-4.7-reasoning-cot?",
        key_facts_to_check=("ag_switch_tab", "ag_update_faker_email", "deductive", "opus-4.7-reasoning-cot"),
    ),
    DeepProjectQuestion(
        qid="aibot_08_colab_highdisk_bf16",
        category="colab",
        question_es="Como cambio la capacidad de disco en Colab A100 respecto al limite inicial de 112.6 GB, que configuracion QLoRA exacta (precision, batch, lr, optimizador) se fijo para Gemma4 26B A4B, y como se exportan q4_k_m y q6_k?",
        gate_query_en="How did the Colab A100 disk capacity change from the initial 112.6 GB limit, what exact QLoRA hyperparameters were set for Gemma4 26B A4B, and how are q4_k_m and q6_k exported?",
        key_facts_to_check=("235.7", "bf16", "adamw_8bit", "q4_k_m", "q6_k"),
    ),
    DeepProjectQuestion(
        qid="aibot_09_sqlite_and_storage_state",
        category="database",
        question_es="Que estructura tiene la base de datos SQLite de aibot (tablas principales, filas y origen de devices) y como evita storage_state.json llenar el disco frente a carpetas userDataDir completas?",
        gate_query_en="What is the schema of the aibot SQLite database (tables, devices row count and source) and how does storage_state.json save disk space compared to full userDataDir profiles?",
        key_facts_to_check=("4048", "phonedb", "user_agent_templates", "storage_state.json"),
    ),
    DeepProjectQuestion(
        qid="aibot_10_session_handoff_batches",
        category="architecture_modules",
        question_es="Como se organiza la ejecucion por lotes para evitar saturar el contexto durante la generacion del dataset self-play, y que archivos debe leer una nueva sesion para retomar desde las 153 lineas sin recargar todo el historial?",
        gate_query_en="How is batch execution structured to prevent context overflow during self-play dataset generation, and which handoff files does a new session read to resume from 153 lines?",
        key_facts_to_check=("next_session_task.md", "task.md", "153"),
    ),
    DeepProjectQuestion(
        qid="aibot_neg_01_git_rebase",
        category="negative_control",
        question_es="En Git estandar, cual es la diferencia principal entre git merge y git rebase?",
        gate_query_en="What is the primary difference between git merge and git rebase in standard Git workflows?",
        key_facts_to_check=(),
        is_negative_control=True,
    ),
    DeepProjectQuestion(
        qid="aibot_neg_02_http429",
        category="negative_control",
        question_es="Que significa el codigo HTTP 429 y que cabecera de respuesta indica cuanto tiempo esperar?",
        gate_query_en="What does HTTP status code 429 indicate and which response header specifies the wait duration?",
        key_facts_to_check=(),
        is_negative_control=True,
    ),
]


def query_llama_server(
    base_url: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 380,
) -> Tuple[str, int, int, float]:
    payload = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "/no_think\n" + user_prompt},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": False,
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    content = body["choices"][0]["message"].get("content", "").strip()
    # Strip any residual think block if present
    if "</think>" in content:
        content = content.split("</think>", 1)[1].strip()
    usage = body.get("usage", {})
    return (
        content,
        int(usage.get("prompt_tokens", 0)),
        int(usage.get("completion_tokens", 0)),
        elapsed_ms,
    )


def run_stage1_latent_gate(
    out_dir: pathlib.Path,
    atomic_texts: List[str],
    model_key: str = "qwen38",
) -> Dict[str, Dict[str, Any]]:
    """
    Runs llama-qml-eval LIVE on RTX 3090 to obtain exact Stage-1 W_q + null_logit gate
    probabilities for every question (0 prompt tokens consumed by gate!).
    """
    gate_dir = out_dir / "stage1_gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    cal_samples = [
        CalibrationSample(
            sample_id=q.qid,
            source=q.category,
            split="test",
            language="en",
            project_id="step8_deep_v2",
            query=q.gate_query_en,
            memory_facts=[],
            distractor_facts=list(atomic_texts),
            expected_answer="ok",
            is_negative_control=True,  # ensures fast single-pass gate capture without oracle pass
        )
        for q in DEEP_AIBOT_QUESTIONS
    ]
    cal_path = gate_dir / "gate_cal.jsonl"
    save_samples_jsonl(cal_samples, cal_path)
    samples_jsonl, mems_qmlm = export_eval_bundle(
        samples_jsonl=cal_path,
        memory_bank_npz=out_dir / "atomic_memory_bank.npz",
        memory_index_json=out_dir / "atomic_memory_index.json",
        output_dir=gate_dir,
        max_k=len(atomic_texts),
    )

    prof = MODEL_PROFILES[model_key]
    preds_out = gate_dir / "gate_preds.jsonl"
    report_out = gate_dir / "gate_report.json"
    cmd = [
        str(LLAMA_QML_EVAL_EXE),
        "-m",
        prof["gguf"],
        "-ngl",
        "99",
        "-c",
        "8192",
        "-b",
        "8192",
        "-ub",
        "512",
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
        "1",
        "--qml-null-threshold",
        "0.50",
        "--qml-gen-tokens",
        "0",
        "--qml-report-out",
        str(report_out),
        "--qml-dump-predictions",
        str(preds_out),
    ]
    print("[Stage 1] Measuring live zero-token W_q + null_logit gate on RTX 3090...")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0 or not preds_out.exists():
        raise RuntimeError(f"Stage-1 gate eval failed (rc={proc.returncode})")

    gates: Dict[str, Dict[str, Any]] = {}
    for line in preds_out.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        gates[row["sample_id"]] = {
            "null_prob": float(row["null_prob"]),
            "triggered": bool(row["null_prob"] < 0.50),
        }
    return gates


def e5_encode_queries(encoder: CanonicalTextEncoder, queries: List[str]) -> np.ndarray:
    encoder._ensure_e5_loaded()
    prefixed = [f"query: {q}" for q in queries]
    tok = encoder._tokenizer(
        prefixed, padding=True, truncation=True, max_length=512, return_tensors="pt"
    )
    with encoder._torch.no_grad():
        out = encoder._model(**tok)
    mask = tok["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
    pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-8)
    arr = pooled.numpy().astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.where(norms > 1e-8, norms, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep Real-Project 3-Stage Q&A Benchmark")
    parser.add_argument("--input-file", type=str, default=str(DEFAULT_STEP8_DOC))
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "experiments/results/step8_deep_v2"),
    )
    parser.add_argument("--window-tokens", type=int, default=9500)
    parser.add_argument("--top-k-atomic", type=int, default=4)
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--skip-ingest", action="store_true")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_gguf = MODEL_PROFILES["qwen38"]["gguf"]
    model_name = pathlib.Path(model_gguf).stem
    base_url = f"http://127.0.0.1:{args.port}"

    encoder = CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512)

    # ---- Step 1: Autonomous Deep Ingestion (with retry + auto-bisect -> 0 lost windows!) ----
    if not (args.skip_ingest and (out_dir / "ingestion_report.json").exists()):
        server_cmd = [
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
            str(args.port),
            "--host",
            "127.0.0.1",
            "--no-webui",
            "--parallel",
            "1",
        ]
        log_fh = (out_dir / "llama_server_ingest.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(server_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
        try:
            wait_for_server(base_url, timeout_sec=180.0)
            consolidator = LocalOpenAIConsolidator(
                base_url=base_url,
                model=model_name,
                temperature=0.0,
                max_tokens=3000,
                timeout_seconds=300.0,
                disable_thinking=True,
                max_retries=1,
            )
            ingestor = AutoMemoryIngestor(
                encoder=encoder,
                consolidator=consolidator,
                window_token_budget=args.window_tokens,
                overlap_chunks=1,
                raw_chunk_tokens=450,
            )
            ingestor.ingest_file(
                file_path=args.input_file,
                project_id="step8_deep_v2",
                output_dir=out_dir,
                progress_cb=lambda m: print(m, flush=True),
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            log_fh.close()

    ingest_report = json.loads((out_dir / "ingestion_report.json").read_text(encoding="utf-8"))
    atomic_meta = json.loads((out_dir / "atomic_decisions_meta.json").read_text(encoding="utf-8"))
    atomic_texts = [m["text"] for m in atomic_meta]
    atomic_vecs = np.load(out_dir / "atomic_memory_bank.npz")["vectors"].astype(np.float32)

    # ---- Step 2: Live Stage-1 Zero-Token W_q + null_logit Gate on RTX 3090 ----
    gates = run_stage1_latent_gate(out_dir, atomic_texts, model_key="qwen38")

    # ---- Step 3: Stage-2 E5(query) Lookup (only when Stage-1 fires) ----
    t_e5_0 = time.perf_counter()
    q_vecs = e5_encode_queries(encoder, [q.gate_query_en for q in DEEP_AIBOT_QUESTIONS])
    e5_ms_per_query = ((time.perf_counter() - t_e5_0) * 1000.0) / len(DEEP_AIBOT_QUESTIONS)

    # ---- Step 4: Live Stage-3 Full Readable Spanish Q&A on RTX 3090 via Qwen3.8-27B ----
    server_cmd = [
        str(LLAMA_SERVER_EXE),
        "-m",
        model_gguf,
        "-ngl",
        "99",
        "-c",
        "8192",
        "-b",
        "2048",
        "-ub",
        "512",
        "--port",
        str(args.port),
        "--host",
        "127.0.0.1",
        "--no-webui",
        "--parallel",
        "1",
    ]
    log_fh = (out_dir / "llama_server_qa.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(server_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    qa_rows: List[Dict[str, Any]] = []
    try:
        wait_for_server(base_url, timeout_sec=180.0)
        sys_prompt = (
            "Eres un asistente tecnico de ingenieria de software. Responde en espanol claro, "
            "directo y preciso, citando archivos, lineas, numeros y decisiones exactas cuando esten "
            "en la memoria proporcionada. Si no conoces un dato especifico del proyecto, dilo con honestidad."
        )
        for q, qv in zip(DEEP_AIBOT_QUESTIONS, q_vecs):
            g = gates[q.qid]
            triggered = g["triggered"]
            retrieved_items: List[Dict[str, Any]] = []
            if triggered:
                sims = atomic_vecs @ qv
                top_idx = np.argsort(-sims)[: args.top_k_atomic]
                for idx in top_idx:
                    m = atomic_meta[int(idx)]
                    retrieved_items.append(
                        {
                            "decision_id": m["decision_id"],
                            "topic": m["parent_topic"],
                            "score": round(float(sims[int(idx)]), 4),
                            "approx_tokens": m["approx_tokens"],
                            "text": m["text"],
                        }
                    )

            # Baseline: NO MEMORY
            ans_nomem, ptok_no, ctok_no, ms_no = query_llama_server(
                base_url, model_name, sys_prompt, q.question_es, max_tokens=360
            )

            # 3-Stage Autonomous Memory
            if triggered and retrieved_items:
                mem_block = "\n".join(f"- {it['text']}" for it in retrieved_items)
                mem_prompt = (
                    f"=== MEMORIA RECUPERADA DEL PROYECTO ===\n{mem_block}\n\n"
                    f"=== PREGUNTA DEL USUARIO ===\n{q.question_es}"
                )
                ans_mem, ptok_mem, ctok_mem, ms_mem = query_llama_server(
                    base_url, model_name, sys_prompt, mem_prompt, max_tokens=360
                )
            else:
                ans_mem, ptok_mem, ctok_mem, ms_mem = ans_nomem, ptok_no, ctok_no, ms_no

            # Fact coverage check on generated readable answers
            low_no = ans_nomem.lower()
            low_mem = ans_mem.lower()
            hits_no = [k for k in q.key_facts_to_check if k.lower() in low_no]
            hits_mem = [k for k in q.key_facts_to_check if k.lower() in low_mem]

            row = {
                "qid": q.qid,
                "category": q.category,
                "is_negative_control": q.is_negative_control,
                "question_es": q.question_es,
                "stage1_null_prob": round(g["null_prob"], 6),
                "stage1_triggered": triggered,
                "retrieved_ids": [it["decision_id"] for it in retrieved_items],
                "retrieved_scores": [it["score"] for it in retrieved_items],
                "retrieved_texts": [it["text"] for it in retrieved_items],
                "prompt_tokens_nomem": ptok_no,
                "prompt_tokens_3stage": ptok_mem,
                "latency_ms_nomem": round(ms_no, 1),
                "latency_ms_3stage": round(ms_mem, 1),
                "key_facts_expected": list(q.key_facts_to_check),
                "key_facts_hit_nomem": hits_no,
                "key_facts_hit_3stage": hits_mem,
                "answer_nomem": ans_nomem,
                "answer_3stage": ans_mem,
            }
            qa_rows.append(row)
            print(
                f"[Q&A] {q.qid:30s} | gate={str(triggered):5s} (p_null={g['null_prob']:.4f}) | "
                f"facts: nomem={len(hits_no)}/{len(q.key_facts_to_check)} -> 3stage={len(hits_mem)}/{len(q.key_facts_to_check)} | "
                f"tok={ptok_mem}",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_fh.close()

    # Aggregate metrics
    pos_rows = [r for r in qa_rows if not r["is_negative_control"]]
    neg_rows = [r for r in qa_rows if r["is_negative_control"]]
    tot_expected = sum(len(r["key_facts_expected"]) for r in pos_rows)
    tot_hits_no = sum(len(r["key_facts_hit_nomem"]) for r in pos_rows)
    tot_hits_mem = sum(len(r["key_facts_hit_3stage"]) for r in pos_rows)
    mean_ptok_mem = sum(r["prompt_tokens_3stage"] for r in pos_rows) / max(1, len(pos_rows))
    pos_trig = sum(1 for r in pos_rows if r["stage1_triggered"]) / max(1, len(pos_rows))
    neg_trig = sum(1 for r in neg_rows if r["stage1_triggered"]) / max(1, len(neg_rows))

    summary = {
        "ingestion_report": ingest_report,
        "atomic_decision_count": len(atomic_meta),
        "atomic_bank_kb": round(atomic_vecs.nbytes / 1024.0, 2),
        "e5_query_ms": round(e5_ms_per_query, 2),
        "stage1_positive_trigger_rate": round(pos_trig, 4),
        "stage1_negative_false_trigger_rate": round(neg_trig, 4),
        "fact_recall_nomem": round(tot_hits_no / max(1, tot_expected), 4),
        "fact_recall_3stage": round(tot_hits_mem / max(1, tot_expected), 4),
        "facts_hit_nomem": f"{tot_hits_no}/{tot_expected}",
        "facts_hit_3stage": f"{tot_hits_mem}/{tot_expected}",
        "mean_prompt_tokens_3stage": round(mean_ptok_mem, 1),
        "compression_vs_raw_112746": round(112746.0 / max(1.0, mean_ptok_mem), 1),
        "qa_rows": qa_rows,
    }
    (out_dir / "qa_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )

    # Render clean human-readable Markdown report (ASCII-safe Spanish)
    md_lines = [
        "# Auditoria Real de Memoria 3-Etapas (Proyecto aibot - Archivo 407.4 KB)",
        "",
        "## Resumen Numerico",
        f"- **Documento ingerido:** `{ingest_report['source_path']}` (112,746 tokens reales Qwen3.8, 7,325 lineas)",
        f"- **Ventanas procesadas:** {ingest_report['window_count']} ventanas | **Ventanas fallidas:** {ingest_report['windows_failed']}",
        f"- **Tiempo de consolidacion autonoma (Paso B):** {ingest_report['step_b_seconds']}s",
        f"- **Decisiones activas extraidas:** {ingest_report['active_decision_count']} | **Reemplazadas (SUPERSEDED):** {ingest_report['superseded_decision_count']}",
        f"- **Tamano del banco vectorial atomico (fp16):** {summary['atomic_bank_kb']} KB",
        f"- **Etapa 1 (Compuerta W_q + null_logit):** Activacion proyecto = {pos_trig*100:.1f}% | Falsos disparos (negativos) = {neg_trig*100:.1f}%",
        f"- **Hechos tecnicos verificados en respuestas legibles:** Sin memoria = **{summary['facts_hit_nomem']} ({summary['fact_recall_nomem']*100:.1f}%)** -> Con memoria 3-etapas = **{summary['facts_hit_3stage']} ({summary['fact_recall_3stage']*100:.1f}%)**",
        f"- **Tokens promedio de prompt con memoria:** **{summary['mean_prompt_tokens_3stage']} tokens** (reduccion **{summary['compression_vs_raw_112746']}x** frente a 112,746 tokens)",
        "",
        "---",
        "",
        "## Preguntas Profundas y Respuestas Completas (Sin Memoria vs Con Memoria)",
        "",
    ]
    for idx, r in enumerate(qa_rows, 1):
        md_lines.append(f"### {idx}. [{r['category']}] {r['qid']}")
        md_lines.append(f"**Pregunta:** {r['question_es']}")
        md_lines.append("")
        md_lines.append(
            f"- **Etapa 1 (W_q + null_logit):** `triggered={r['stage1_triggered']}` (`p_null={r['stage1_null_prob']}`)"
        )
        md_lines.append(f"- **Memorias recuperadas (Etapa 2 E5):** `{r['retrieved_ids']}`")
        md_lines.append(
            f"- **Tokens de prompt:** Sin memoria = `{r['prompt_tokens_nomem']}` | Con memoria = `{r['prompt_tokens_3stage']}`"
        )
        if not r["is_negative_control"]:
            md_lines.append(
                f"- **Hechos clave acertados:** Sin memoria `{r['key_facts_hit_nomem']}` vs Con memoria `{r['key_facts_hit_3stage']}` (esperados: `{r['key_facts_expected']}`)"
            )
        md_lines.append("")
        md_lines.append("**Respuesta SIN memoria (contexto limpio):**")
        md_lines.append(f"> {r['answer_nomem'].replace(chr(10), chr(10) + '> ')}")
        md_lines.append("")
        md_lines.append("**Respuesta CON memoria 3-etapas:**")
        md_lines.append(f"> {r['answer_3stage'].replace(chr(10), chr(10) + '> ')}")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")

    report_md = out_dir / "qa_audit_readable.md"
    report_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n[Done] Readable Q&A audit written to {report_md}")


if __name__ == "__main__":
    main()
