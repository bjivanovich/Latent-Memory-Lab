"""
Interactive / Single-Shot 3-Stage Memory Query CLI for UNME / Qwen-Memory-Lab.

Allows the user to ask ANY real question against any generated cartridge (e.g. step8_deep_50
or aibot_real_history) using ThreeStageMemoryRetriever (Dual Gate + Tier-2 Atomic + Tier-3
Verbatim Evidence) backed by a local llama-server (Qwen3.8-27B, Inkling 2 Mini, or Gyro-Coder).
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.hybrid_memory.long_doc_benchmark import (
    LLAMA_SERVER_EXE,
    MODEL_PROFILES,
    wait_for_server,
)
from benchmarks.hybrid_memory.real_project_qa_50 import query_llama_server
from memory.retrieval.three_stage_retriever import ThreeStageMemoryRetriever


SYSTEM_PROMPT = (
    "Eres un asistente tecnico experto en ingenieria de software. Responde en espanol claro, "
    "directo y preciso, citando archivos, lineas, numeros y decisiones exactas cuando esten en "
    "la memoria proporcionada. Si hay evidencia historica que contradiga una Decision Activa, "
    "prevalece SIEMPRE la Decision Activa. Si no tienes un dato, dilo sin inventar."
)


def answer_question(
    retriever: ThreeStageMemoryRetriever,
    base_url: str,
    model_name: str,
    question: str,
    top_k_atomic: int,
    top_k_raw: int,
    compare_nomem: bool,
) -> None:
    res = retriever.retrieve(
        query=question,
        stage1_null_prob=None,  # Entity + E5 gate active even without live llama-qml-eval hook
        top_k_atomic=top_k_atomic,
        top_k_raw=top_k_raw,
    )
    print("\n" + "=" * 72)
    print(f"[Gate] triggered={res.gate.triggered} | reason={res.gate.reason} | "
          f"entities={res.gate.matched_entities} | max_e5={res.gate.max_e5_sim}")
    if res.gate.triggered:
        print(f"[Tier-2 Atomic] {[x.item_id for x in res.atomic_items]}")
        print(f"[Tier-3 Raw]    {[x.topic_or_lines for x in res.raw_vault_items]}")

    if compare_nomem:
        ans_no, ptok_no, _, ms_no = query_llama_server(
            base_url, model_name, SYSTEM_PROMPT, question, max_tokens=512
        )
        print(f"\n--- SIN MEMORIA ({ptok_no} tok, {ms_no:.0f} ms) ---\n{ans_no}")

    prompt = retriever.format_memory_prompt(question, res) if res.gate.triggered else question
    ans, ptok, _, ms = query_llama_server(
        base_url, model_name, SYSTEM_PROMPT, prompt, max_tokens=512
    )
    print(f"\n--- CON MEMORIA 3-ETAPAS ({ptok} tok, {ms:.0f} ms) ---\n{ans}")
    print("=" * 72 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query a Qwen-Memory-Lab Cartridge Interactively")
    parser.add_argument(
        "--cartridge-dir",
        type=str,
        default=str(REPO_ROOT / "experiments/results/aibot_real_history"),
    )
    parser.add_argument("--model", type=str, default="qwen38", choices=["qwen38", "inkling", "gyro"])
    parser.add_argument("--question", type=str, default="")
    parser.add_argument("--top-k-atomic", type=int, default=5)
    parser.add_argument("--top-k-raw", type=int, default=2)
    parser.add_argument("--compare-nomem", action="store_true")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--server-url", type=str, default="")
    args = parser.parse_args()

    retriever = ThreeStageMemoryRetriever(args.cartridge_dir)
    prof = MODEL_PROFILES[args.model]
    model_name = pathlib.Path(prof["gguf"]).stem

    proc = None
    log_fh = None
    base_url = args.server_url.rstrip("/") if args.server_url else f"http://127.0.0.1:{args.port}"

    if not args.server_url:
        cmd = [
            str(LLAMA_SERVER_EXE),
            "-m",
            prof["gguf"],
            *prof["extra_args"],
            "--port",
            str(args.port),
            "--host",
            "127.0.0.1",
            "--no-webui",
            "--parallel",
            "1",
        ]
        log_path = pathlib.Path(args.cartridge_dir) / f"llama_server_cli_{args.model}.log"
        log_fh = log_path.open("w", encoding="utf-8")
        print(f"[CLI] Launching {prof['display_name']} on {base_url}...")
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
        wait_for_server(base_url, timeout_sec=180.0)
        print("[CLI] Model ready.")

    try:
        if args.question:
            answer_question(
                retriever, base_url, model_name, args.question,
                args.top_k_atomic, args.top_k_raw, args.compare_nomem
            )
            return

        print("Interactive 3-Stage Memory CLI (type 'exit' to quit):")
        while True:
            try:
                q = input("\nPregunta> ").strip()
            except EOFError:
                break
            if not q or q.lower() in ("exit", "quit", "salir"):
                break
            answer_question(
                retriever, base_url, model_name, q,
                args.top_k_atomic, args.top_k_raw, args.compare_nomem
            )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    main()
