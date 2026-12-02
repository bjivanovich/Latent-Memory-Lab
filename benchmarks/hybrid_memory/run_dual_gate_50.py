"""
Evaluates the upgraded ThreeStageMemoryRetriever (Dual Gate: W_q + Cartridge Entity + E5,
IDF-Hybrid Tier-2 Atomic Decisions + Tier-3 Verbatim Raw-Vault Fallback) on the exact same
50-question deep audit suite (step8_deep_50), producing a side-by-side comparison against
both NO MEMORY and the earlier W_q-only 3-stage run.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.hybrid_memory.long_doc_benchmark import (
    LLAMA_SERVER_EXE,
    MODEL_PROFILES,
    wait_for_server,
)
from benchmarks.hybrid_memory.real_project_qa_50 import (
    AUDIT_50_QUESTIONS,
    query_llama_server,
)
from memory.retrieval.three_stage_retriever import ThreeStageMemoryRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="50-Question Dual-Gate + Tier-3 Precision Audit")
    parser.add_argument(
        "--cartridge-dir",
        type=str,
        default=str(REPO_ROOT / "experiments/results/step8_deep_50"),
    )
    parser.add_argument("--top-k-atomic", type=int, default=5)
    parser.add_argument("--top-k-raw", type=int, default=2)
    parser.add_argument("--port", type=int, default=8089)
    args = parser.parse_args()

    out_dir = pathlib.Path(args.cartridge_dir)
    prev = json.loads((out_dir / "qa_audit_50_summary.json").read_text(encoding="utf-8"))
    prev_map: Dict[str, Dict[str, Any]] = {r["qid"]: r for r in prev["qa_rows"]}

    retriever = ThreeStageMemoryRetriever(
        cartridge_dir=out_dir,
        null_threshold=0.50,
        e5_gate_threshold=0.830,
    )
    q_vecs = retriever.encode_queries([q.question_es for q in AUDIT_50_QUESTIONS])

    model_gguf = MODEL_PROFILES["qwen38"]["gguf"]
    model_name = pathlib.Path(model_gguf).stem
    base_url = f"http://127.0.0.1:{args.port}"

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
    log_fh = (out_dir / "llama_server_dual_qa50.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(server_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    qa_rows: List[Dict[str, Any]] = []
    try:
        wait_for_server(base_url, timeout_sec=180.0)
        sys_prompt = (
            "Eres un asistente tecnico experto en ingenieria de software. Responde en espanol "
            "claro, estructurado y preciso, citando archivos, lineas, numeros, tablas y decisiones "
            "exactas cuando esten en la memoria proporcionada. Si hay evidencia historica que "
            "contradiga una Decision Activa, prevalece SIEMPRE la Decision Activa. Si no tienes un "
            "dato especifico, dilo con honestidad sin inventar."
        )
        for idx, (q, qv) in enumerate(zip(AUDIT_50_QUESTIONS, q_vecs), 1):
            pr = prev_map[q.qid]
            null_p = float(pr["stage1_null_prob"])
            ans_nomem = pr["answer_nomem"]
            ptok_no = int(pr["prompt_tokens_nomem"])
            hits_no = list(pr["key_facts_hit_nomem"])

            res = retriever.retrieve(
                query=q.question_es,
                stage1_null_prob=null_p,
                q_vec=qv,
                top_k_atomic=args.top_k_atomic,
                top_k_raw=args.top_k_raw,
            )

            if res.gate.triggered:
                mem_prompt = retriever.format_memory_prompt(q.question_es, res)
                ans_mem, ptok_mem, _, ms_mem = query_llama_server(
                    base_url, model_name, sys_prompt, mem_prompt, max_tokens=512
                )
            else:
                ans_mem, ptok_mem, ms_mem = ans_nomem, ptok_no, float(pr["latency_ms_nomem"])

            low_mem = ans_mem.lower()
            hits_mem = [k for k in q.key_facts if k.lower() in low_mem]

            row = {
                "index": idx,
                "qid": q.qid,
                "block": q.block,
                "window_span": q.window_span,
                "is_negative_control": q.is_negative_control,
                "question_es": q.question_es,
                "gate_triggered": res.gate.triggered,
                "gate_reason": res.gate.reason,
                "stage1_null_prob": round(null_p, 6),
                "matched_entities": res.gate.matched_entities,
                "max_e5_sim": res.gate.max_e5_sim,
                "retrieved_atomic_ids": [x.item_id for x in res.atomic_items],
                "retrieved_raw_lines": [x.topic_or_lines for x in res.raw_vault_items],
                "prompt_tokens_nomem": ptok_no,
                "prompt_tokens_dual": ptok_mem,
                "latency_ms_dual": round(ms_mem, 1),
                "key_facts_expected": list(q.key_facts),
                "key_facts_hit_nomem": hits_no,
                "key_facts_hit_v1": list(pr["key_facts_hit_3stage"]),
                "key_facts_hit_dual": hits_mem,
                "answer_nomem": ans_nomem,
                "answer_dual": ans_mem,
            }
            qa_rows.append(row)
            print(
                f"[{idx:02d}/50] {q.qid:32s} | gate={str(res.gate.triggered):5s} ({res.gate.reason:16s}) | "
                f"facts: no={len(hits_no)}/{len(q.key_facts)} v1={len(pr['key_facts_hit_3stage'])}/{len(q.key_facts)} -> "
                f"dual={len(hits_mem)}/{len(q.key_facts)} | tok={ptok_mem}",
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

    pos_rows = [r for r in qa_rows if not r["is_negative_control"]]
    neg_rows = [r for r in qa_rows if r["is_negative_control"]]
    tot_exp = sum(len(r["key_facts_expected"]) for r in pos_rows)
    tot_no = sum(len(r["key_facts_hit_nomem"]) for r in pos_rows)
    tot_v1 = sum(len(r["key_facts_hit_v1"]) for r in pos_rows)
    tot_dual = sum(len(r["key_facts_hit_dual"]) for r in pos_rows)
    q_maj = sum(1 for r in pos_rows if len(r["key_facts_hit_dual"]) * 2 >= len(r["key_facts_expected"]))
    q_full = sum(1 for r in pos_rows if len(r["key_facts_hit_dual"]) == len(r["key_facts_expected"]))
    q_any = sum(1 for r in pos_rows if len(r["key_facts_hit_dual"]) > 0)
    mean_tok = sum(r["prompt_tokens_dual"] for r in pos_rows) / max(1, len(pos_rows))
    pos_trig = sum(1 for r in pos_rows if r["gate_triggered"]) / max(1, len(pos_rows))
    neg_trig = sum(1 for r in neg_rows if r["gate_triggered"]) / max(1, len(neg_rows))

    per_block: Dict[str, Dict[str, Any]] = {}
    for r in qa_rows:
        b = per_block.setdefault(
            r["block"],
            {"questions": 0, "triggered": 0, "exp": 0, "no": 0, "v1": 0, "dual": 0},
        )
        b["questions"] += 1
        if r["gate_triggered"]:
            b["triggered"] += 1
        b["exp"] += len(r["key_facts_expected"])
        b["no"] += len(r["key_facts_hit_nomem"])
        b["v1"] += len(r["key_facts_hit_v1"])
        b["dual"] += len(r["key_facts_hit_dual"])

    summary = {
        "cartridge_dir": str(out_dir),
        "project_entities_count": len(retriever.project_entities),
        "top_k_atomic": args.top_k_atomic,
        "top_k_raw": args.top_k_raw,
        "pos_trigger_rate": round(pos_trig, 4),
        "neg_false_trigger_rate": round(neg_trig, 4),
        "fact_recall_nomem": round(tot_no / max(1, tot_exp), 4),
        "fact_recall_v1_wq_only": round(tot_v1 / max(1, tot_exp), 4),
        "fact_recall_dual_tier3": round(tot_dual / max(1, tot_exp), 4),
        "facts_nomem": f"{tot_no}/{tot_exp}",
        "facts_v1": f"{tot_v1}/{tot_exp}",
        "facts_dual": f"{tot_dual}/{tot_exp}",
        "questions_majority_dual": f"{q_maj}/{len(pos_rows)}",
        "questions_full_dual": f"{q_full}/{len(pos_rows)}",
        "questions_any_dual": f"{q_any}/{len(pos_rows)}",
        "mean_prompt_tokens_dual": round(mean_tok, 1),
        "compression_vs_raw_112746": round(112746.0 / max(1.0, mean_tok), 1),
        "per_block": per_block,
        "qa_rows": qa_rows,
    }
    (out_dir / "qa_audit_50_dual_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )

    md = [
        "# Auditoria Profunda de 50 Preguntas - Compuerta Dual + Respaldo Literal Tier-3 (Proyecto aibot)",
        "",
        "## Comparativa Global (112,746 tokens originales)",
        f"- **Entidades del proyecto extraidas automaticamente del cartucho:** {len(retriever.project_entities)}",
        f"- **Activacion Compuerta Dual (44 preguntas proyecto):** **{pos_trig*100:.1f}%** ({sum(1 for r in pos_rows if r['gate_triggered'])}/44)",
        f"- **Falsos disparos en controles negativos (6 preguntas generales):** **{neg_trig*100:.1f}%** ({sum(1 for r in neg_rows if r['gate_triggered'])}/6)",
        f"- **Hechos exactos verificados:** Sin Memoria = **{summary['facts_nomem']} ({summary['fact_recall_nomem']*100:.1f}%)** -> Solo W_q (v1) = **{summary['facts_v1']} ({summary['fact_recall_v1_wq_only']*100:.1f}%)** -> **Compuerta Dual + Tier-3 = {summary['facts_dual']} ({summary['fact_recall_dual_tier3']*100:.1f}%)**",
        f"- **Preguntas con >=50% de hechos clave:** **{summary['questions_majority_dual']}** | **100% de hechos clave:** **{summary['questions_full_dual']}** | **>=1 hecho clave:** **{summary['questions_any_dual']}**",
        f"- **Tokens promedio de prompt:** **{summary['mean_prompt_tokens_dual']} tokens** (compresion **{summary['compression_vs_raw_112746']}x** frente a 112,746 tokens)",
        "",
        "## Desglose por Bloque (L1 a L7325)",
        "",
        "| Bloque | Preguntas | Activadas | Sin Memoria | Solo W_q (v1) | Compuerta Dual + Tier-3 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for bname, bs in per_block.items():
        if bs["exp"] > 0:
            md.append(
                f"| `{bname}` | {bs['questions']} | {bs['triggered']}/{bs['questions']} | "
                f"{bs['no']}/{bs['exp']} ({100*bs['no']/bs['exp']:.1f}%) | "
                f"{bs['v1']}/{bs['exp']} ({100*bs['v1']/bs['exp']:.1f}%) | "
                f"**{bs['dual']}/{bs['exp']} ({100*bs['dual']/bs['exp']:.1f}%)** |"
            )
        else:
            md.append(
                f"| `{bname}` | {bs['questions']} | {bs['triggered']}/{bs['questions']} (falsos disparos) | N/A | N/A | N/A |"
            )

    md.extend(["", "---", "", "## Las 50 Preguntas y Respuestas Completas (Compuerta Dual + Tier-3)", ""])
    for r in qa_rows:
        md.append(f"### {r['index']:02d}. [{r['block']} | {r['window_span']}] {r['qid']}")
        md.append(f"**Pregunta:** {r['question_es']}")
        md.append("")
        md.append(
            f"- **Compuerta Dual:** `triggered={r['gate_triggered']}` (`reason={r['gate_reason']}`, `p_null={r['stage1_null_prob']}`, `entities={r['matched_entities']}`, `max_e5={r['max_e5_sim']}`)"
        )
        md.append(
            f"- **Memorias:** Tier-2 Atomicas `{r['retrieved_atomic_ids']}` + Tier-3 Respaldo `{r['retrieved_raw_lines']}` | Tokens = `{r['prompt_tokens_dual']}`"
        )
        if not r["is_negative_control"]:
            md.append(
                f"- **Hechos verificados:** Sin memoria `{r['key_facts_hit_nomem']}` | v1 `{r['key_facts_hit_v1']}` | **Dual+Tier3 `{r['key_facts_hit_dual']}`** (esperados: `{r['key_facts_expected']}`)"
            )
        md.append("")
        md.append("**Respuesta Compuerta Dual + Tier-3:**")
        md.append(f"> {r['answer_dual'].replace(chr(10), chr(10) + '> ')}")
        md.append("")
        md.append("---")
        md.append("")

    md_path = out_dir / "qa_audit_50_dual_readable.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[Done] Dual-gate 50-question readable report written to {md_path}")


if __name__ == "__main__":
    main()
