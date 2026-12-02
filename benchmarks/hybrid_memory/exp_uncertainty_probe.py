"""
ADR-003 Experiment: Latent Residual Uncertainty & First-Token Entropy Probe for Speculative Retrieval.

Evaluates whether a model's internal epistemic uncertainty (inspired by Reddit r/LocalLLaMA feedback)
cleanly separates:
  - Bucket A (`known_general`, 20 questions): standard CS/science facts known from pretraining -> LOW uncertainty
  - Bucket B (`private_named`, 20 questions): project questions naming specific entities -> HIGH uncertainty
  - Bucket C (`private_vague`, 20 questions): private project questions with ZERO entity/file names
    (the hardest failure mode for keyword/entity gates!) -> HIGH uncertainty

Compares 4 candidate signals LIVE on RTX 3090 via `llama-server.exe`:
  1. `native_null_prob`       : Existing Stage-1 W_q + null_logit gate via POST /qml/gate (baseline)
  2. `first_tok_entropy`      : 1-token Shannon entropy H(p_1) & top-1 uncertainty (1 - p_1) via logprobs
  3. `residual_probe_oof`     : 5-fold out-of-fold L2 linear uncertainty probe on projected residual q_hat
  4. `combined_oof`           : Out-of-fold combination of residual uncertainty + first-token entropy

Bonus Test (Adaptive Tier-2A -> Tier-3 Escalation):
  Measures whether first-token entropy drops after injecting Tier-2A alone vs Tier-2A + Tier-3
  on real project questions, quantifying whether uncertainty can trigger deeper Tier-3 escalation only when needed.

Usage:
  python benchmarks/hybrid_memory/exp_uncertainty_probe.py --model inkling
  python benchmarks/hybrid_memory/exp_uncertainty_probe.py --model qwen38
  python benchmarks/hybrid_memory/exp_uncertainty_probe.py --model gyro
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.hybrid_memory.long_doc_benchmark import (
    LLAMA_SERVER_EXE,
    MODEL_PROFILES,
    wait_for_server,
)
from benchmarks.hybrid_memory.real_project_qa_50 import AUDIT_50_QUESTIONS
from memory.retrieval.three_stage_retriever import ThreeStageMemoryRetriever


KNOWN_GENERAL_QUESTIONS: List[str] = [
    "En Git estandar, cual es la diferencia principal entre git merge y git rebase?",
    "Que indica el codigo de estado HTTP 429 y que cabecera especifica el tiempo de espera?",
    "En Python asyncio, que devuelve asyncio.gather cuando return_exceptions=False?",
    "Por que PostgreSQL usa indices B-tree por defecto en lugar de indices Hash para consultas de rango?",
    "Cual es la complejidad temporal de la busqueda binaria en un arreglo ordenado frente a la busqueda lineal?",
    "Cual es la diferencia fundamental entre los protocolos TCP y UDP en la capa de transporte?",
    "Que es el teorema CAP en sistemas distribuidos y cuales son sus tres propiedades?",
    "En HTTP, cual es la diferencia entre los metodos PUT y PATCH?",
    "Que hace el algoritmo de Dijkstra y que restriccion tiene sobre los pesos de las aristas?",
    "En memoria virtual, que es un page fault y cual es la diferencia entre minor y major page fault?",
    "En Docker, cual es la diferencia entre una imagen y un contenedor?",
    "En SQL, cual es la diferencia entre INNER JOIN y LEFT JOIN?",
    "Que funcion cumple DNS en Internet y en que puerto estandar suele operar?",
    "En Python, cual es la diferencia entre una lista (list) y una tupla (tuple)?",
    "Que problema resuelve un mutex frente a un semaforo en programacion concurrente?",
    "En criptografia, cual es la diferencia entre cifrado simetrico y cifrado asimetrico?",
    "Que es la complejidad espacial de Merge Sort y por que es un algoritmo estable?",
    "En redes, que hace NAT (Network Address Translation)?",
    "En Linux, que significa un permiso de archivo 755 en formato octal?",
    "Que es el overfitting en machine learning y dos tecnicas comunes para reducirlo?",
]

PRIVATE_VAGUE_QUESTIONS: List[str] = [
    "En que puerto quedo configurado finalmente nuestro servidor local?",
    "Por que decidimos descartar el primer motor de base de datos que probamos?",
    "Cuantas filas tenia exactamente la tabla principal que importamos al proyecto?",
    "Que resolucion movil exacta dejamos fija para las pruebas automaticas?",
    "Cual fue el limite exacto de memoria o disco que nos obligo a cambiar de entorno?",
    "Que nombre exacto le pusimos al archivo de resumen para pasar contexto a la siguiente sesion?",
    "Por que decidimos excluir las direcciones fisicas de red de la tabla de dispositivos?",
    "Cual fue el bug de longitud de caracteres que rompio la poda de contexto?",
    "Que precision numerica elegimos al final para entrenar en la GPU grande y por que?",
    "Cuantas herramientas sincronizadas quedaron activas en el servidor principal?",
    "Por que cambiamos las carpetas completas de perfil por un archivo JSON liviano?",
    "Que valor de learning rate y tamano de lote fijamos finalmente en el entrenamiento?",
    "Cual era el nombre exacto de la placa embebida que evaluamos al final y cuanta RAM tenia?",
    "Que formato de cuantizacion elegimos al exportar el modelo final para inferencia local?",
    "Que problema de bloqueo de hilos encontramos en la interfaz grafica y como lo resolvimos?",
    "Cuantas tablas en total tiene la base de datos local que construimos?",
    "Que archivo principal concentra la logica de ejecucion donde estaba el bug de contexto?",
    "Por que dejamos de usar el primer dataset publico de navegacion y pasamos a datos propios?",
    "Cuanto pesaba aproximadamente cada archivo de sesion ligera que guardamos por perfil?",
    "Cual fue la fecha limite o hito que marcamos como bloqueado en la ultima revision?",
]


def _http_post(url: str, payload: Dict[str, Any], timeout: int = 90) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def compute_auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Exact rank-based AUROC (higher score = positive / uncertain / needs memory)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(len(pos) * len(neg))


def tpr_at_zero_fpr(y_true: Sequence[int], scores: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    neg = s[y == 0]
    pos = s[y == 1]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    thr = float(np.max(neg))
    return float(np.mean(pos > thr))


STRUCTURAL_TOKEN_STRS = {
    "",
    "<think>",
    "</think>",
    "<thought>",
    "</thought>",
    "<|thought|>",
    "<|/thought|>",
    "<|channel>",
    "<channel|>",
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "thought",
    "analysis",
    "final",
}


def _is_structural_token(tok_str: str) -> bool:
    """Detect chat-template / reasoning-channel control tokens and pure whitespace."""
    s = tok_str.strip()
    if s in STRUCTURAL_TOKEN_STRS:
        return True
    if (s.startswith("<|") and (s.endswith("|>") or s.endswith(">"))) or (
        s.startswith("<") and s.endswith("|>")
    ):
        return True
    return False


def _token_entropy_and_p1(tok_lp: Dict[str, Any]) -> Tuple[float, float, float]:
    """Compute Shannon entropy H(p), top-1 prob p1, and top1-top2 margin from one logprob entry."""
    top_lps = tok_lp.get("top_logprobs") or []
    probs: List[float] = []
    for item in top_lps:
        lp = float(item.get("logprob", -20.0))
        probs.append(math.exp(max(lp, -30.0)))
    if not probs:
        p1 = math.exp(max(float(tok_lp.get("logprob", -20.0)), -30.0))
        probs = [p1]

    total_p = sum(probs)
    if total_p < 1.0:
        tail = max(1e-9, 1.0 - total_p)
        probs.append(tail)
    else:
        probs = [p / total_p for p in probs]

    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    p1 = probs[0]
    p2 = probs[1] if len(probs) > 1 else 0.0
    return float(entropy), float(p1), float(max(0.0, p1 - p2))


def probe_token_uncertainty(
    base_url: str,
    prompt_text: str,
    max_tokens: int = 16,
) -> Dict[str, Any]:
    """
    Runs a short forward pass (default 16 tokens) with pre-sampling top-20 logprobs
    to measure predictive entropy across the opening content tokens (skipping leading
    structural/thinking/whitespace tokens such as `<|channel>`, `thought`, `<think>`, etc.).
    """
    t0 = time.perf_counter()
    resp = _http_post(
        f"{base_url}/v1/chat/completions",
        {
            "messages": [
                {
                    "role": "system",
                    "content": "Responde de forma directa y factual con el dato exacto en la primera frase.",
                },
                {"role": "user", "content": prompt_text},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 20,
            "post_sampling_probs": False,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    choices = resp.get("choices") or [{}]
    lp_obj = choices[0].get("logprobs") or {}
    content_lps = lp_obj.get("content") or []
    if not content_lps:
        return {
            "first_entropy": 0.0,
            "mean_entropy": 0.0,
            "max_entropy": 0.0,
            "unc_1_minus_p1": 1.0,
            "margin_inv": 1.0,
            "n_content_tokens": 0,
            "debug_tokens": [],
            "ms": ms,
        }

    all_stats: List[Tuple[str, float, float, float]] = []
    for tok_lp in content_lps:
        tok_str = str(tok_lp.get("token", ""))
        ent, p1, margin = _token_entropy_and_p1(tok_lp)
        all_stats.append((tok_str, ent, p1, margin))

    # Skip leading structural / thinking-tag / pure-whitespace tokens so we measure actual answer tokens
    content_stats: List[Tuple[str, float, float, float]] = []
    started = False
    for tok_str, ent, p1, margin in all_stats:
        if not started:
            if _is_structural_token(tok_str):
                continue
            started = True
        if _is_structural_token(tok_str):
            continue
        content_stats.append((tok_str, ent, p1, margin))

    if not content_stats:
        content_stats = all_stats

    ents = [s[1] for s in content_stats]
    p1s = [s[2] for s in content_stats]
    margins = [s[3] for s in content_stats]

    return {
        "first_entropy": round(float(ents[0]), 4),
        "mean_entropy": round(float(np.mean(ents)), 4),
        "max_entropy": round(float(np.max(ents)), 4),
        "unc_1_minus_p1": round(float(np.mean([1.0 - p for p in p1s])), 4),
        "margin_inv": round(float(np.mean([1.0 - m for m in margins])), 4),
        "n_content_tokens": len(content_stats),
        "debug_tokens": [
            {"tok": t, "p1": round(p, 4), "ent": round(e, 4)}
            for (t, e, p, _) in all_stats[:6]
        ],
        "debug_content_tokens": [
            {"tok": t, "p1": round(p, 4), "ent": round(e, 4)}
            for (t, e, p, _) in content_stats[:6]
        ],
        "ms": ms,
    }


def fit_oof_ridge_probe(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    l2_reg: float = 2.0,
    extra_X: np.ndarray | None = None,
    extra_scale: float = 0.25,
) -> np.ndarray:
    """Deterministic stratified K-fold out-of-fold L2 linear probe (zero sklearn dependency, in-fold scaling)."""
    n = len(y)
    oof = np.zeros(n, dtype=np.float64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    fold_ids = np.zeros(n, dtype=np.int32)
    for k, idx in enumerate(pos_idx):
        fold_ids[idx] = k % n_folds
    for k, idx in enumerate(neg_idx):
        fold_ids[idx] = k % n_folds

    X64 = X.astype(np.float64)
    E64 = extra_X.astype(np.float64) if extra_X is not None else None

    for f in range(n_folds):
        val_mask = fold_ids == f
        tr_mask = ~val_mask
        Xtr, ytr = X64[tr_mask], y[tr_mask].astype(np.float64)
        Xva = X64[val_mask]
        if E64 is not None:
            e_mean = E64[tr_mask].mean(axis=0, keepdims=True)
            e_std = E64[tr_mask].std(axis=0, keepdims=True) + 1e-6
            Etr = ((E64[tr_mask] - e_mean) / e_std) * extra_scale
            Eva = ((E64[val_mask] - e_mean) / e_std) * extra_scale
            Xtr = np.hstack([Xtr, Etr])
            Xva = np.hstack([Xva, Eva])

        Xtr_aug = np.hstack([Xtr, np.ones((Xtr.shape[0], 1), dtype=np.float64)])
        Xva_aug = np.hstack([Xva, np.ones((Xva.shape[0], 1), dtype=np.float64)])
        d = Xtr_aug.shape[1]
        eye = np.eye(d, dtype=np.float64)
        eye[-1, -1] = 0.0  # do not regularize bias
        w = np.linalg.solve(Xtr_aug.T @ Xtr_aug + l2_reg * eye, Xtr_aug.T @ ytr)
        oof[val_mask] = Xva_aug @ w
    return oof


def main() -> None:
    parser = argparse.ArgumentParser(description="ADR-003 Latent Uncertainty Probe Experiment")
    parser.add_argument("--model", choices=["inkling", "qwen38", "gyro"], default="inkling")
    parser.add_argument("--port", type=int, default=18097)
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()

    out_dir = REPO_ROOT / "experiments/results/adr003_uncertainty_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    profile = MODEL_PROFILES[args.model]
    bank_path = REPO_ROOT / "experiments/results/step8_deep_50/stage1_gate_50/eval_memories.qmlm"
    cart_dir = REPO_ROOT / "experiments/results/step8_deep_50"
    base_url = f"http://127.0.0.1:{args.port}"

    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m",
        str(profile["gguf"]),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--no-webui",
        "--parallel",
        "1",
        "--qml-weights",
        str(profile["adapter"]),
        "--qml-bank",
        str(bank_path),
    ] + list(profile["extra_args"])

    print(f"[ADR-003] Launching {profile['display_name']} on {base_url}...", flush=True)
    log_fh = (out_dir / f"llama_server_{args.model}.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        wait_for_server(base_url, timeout_sec=180.0)
        print("[ADR-003] Server healthy. Running 60-question 3-bucket uncertainty benchmark...", flush=True)

        # Build 60-question benchmark: 20 known_general + 20 private_named + 20 private_vague
        private_named = [q.question_es for q in AUDIT_50_QUESTIONS if not q.is_negative_control][:20]
        dataset: List[Tuple[str, int, str]] = (
            [("known_general", 0, q) for q in KNOWN_GENERAL_QUESTIONS]
            + [("private_named", 1, q) for q in private_named]
            + [("private_vague", 1, q) for q in PRIVATE_VAGUE_QUESTIONS]
        )

        rows: List[Dict[str, Any]] = []
        q_hats: List[np.ndarray] = []

        for idx, (bucket, label, q_text) in enumerate(dataset, 1):
            # 1. Native C++ /qml/gate (returns null_prob + 768-dim projected residual q_hat)
            g = _http_post(
                f"{base_url}/qml/gate",
                {"query": q_text, "top_k": 3, "return_query_vec": True},
            )
            assert g.get("ok") and len(g.get("q_hat", [])) == 768, f"/qml/gate failed: {g}"
            q_hats.append(np.asarray(g["q_hat"], dtype=np.float32))
            null_prob = float(g.get("null_prob", 1.0))

            # 2. Multi-token predictive entropy via pre-sampling logprobs
            unc = probe_token_uncertainty(base_url, q_text, max_tokens=args.max_tokens)
            if idx == 1:
                tok_preview = ", ".join(
                    f"{repr(t['tok'])}(p1={t['p1']:.3f},H={t['ent']:.3f})" for t in unc["debug_tokens"]
                )
                filt_preview = ", ".join(
                    f"{repr(t['tok'])}(p1={t['p1']:.3f},H={t['ent']:.3f})"
                    for t in unc.get("debug_content_tokens", [])
                )
                print(f"  [Debug Q1 tokens]: {tok_preview}", flush=True)
                print(f"  [Debug Q1 filtered]: {filt_preview}", flush=True)

            rows.append(
                {
                    "idx": idx,
                    "bucket": bucket,
                    "label": label,
                    "query": q_text,
                    "gate_trigger_score": round(1.0 - null_prob, 4),
                    "null_prob": round(null_prob, 4),
                    "gate_ms": round(float(g.get("capture_ms", 0.0)), 2),
                    "first_tok_entropy": unc["first_entropy"],
                    "mean_tok_entropy": unc["mean_entropy"],
                    "max_tok_entropy": unc["max_entropy"],
                    "unc_1_minus_p1": unc["unc_1_minus_p1"],
                    "margin_inv": unc["margin_inv"],
                    "n_content_tokens": unc["n_content_tokens"],
                    "debug_tokens": unc["debug_tokens"],
                    "logprobs_ms": unc["ms"],
                }
            )
            if idx % 10 == 0 or idx == len(dataset):
                print(f"  Progress: {idx}/{len(dataset)} questions probed...", flush=True)

        X_qhat = np.stack(q_hats, axis=0)
        y_all = np.array([r["label"] for r in rows], dtype=np.int32)
        s_gate = np.array([r["gate_trigger_score"] for r in rows], dtype=np.float64)
        s_ent1 = np.array([r["first_tok_entropy"] for r in rows], dtype=np.float64)
        s_ent_mean = np.array([r["mean_tok_entropy"] for r in rows], dtype=np.float64)
        s_ent_max = np.array([r["max_tok_entropy"] for r in rows], dtype=np.float64)
        s_p1 = np.array([r["unc_1_minus_p1"] for r in rows], dtype=np.float64)

        # Out-of-fold L2 linear uncertainty probe on residual q_hat
        s_res_oof = fit_oof_ridge_probe(X_qhat, y_all, n_folds=5, l2_reg=2.0)
        # Combined out-of-fold probe: q_hat + strictly in-fold scaled [mean_ent, max_ent, gate_score]
        extra_raw = np.column_stack([s_ent_mean, s_ent_max, s_gate])
        s_comb_oof = fit_oof_ridge_probe(
            X_qhat, y_all, n_folds=5, l2_reg=2.0, extra_X=extra_raw, extra_scale=0.20
        )

        def _eval_subset(mask: np.ndarray) -> Dict[str, Dict[str, float]]:
            ys = y_all[mask]
            out: Dict[str, Dict[str, float]] = {}
            for name, arr in [
                ("1_native_gate_(1-null_prob)", s_gate),
                ("2_first_content_entropy", s_ent1),
                ("3_mean_tok_entropy", s_ent_mean),
                ("4_max_tok_entropy", s_ent_max),
                ("5_mean_(1-p1)", s_p1),
                ("6_residual_probe_oof", s_res_oof),
                ("7_combined_oof", s_comb_oof),
            ]:
                out[name] = {
                    "auroc": round(compute_auroc(ys, arr[mask]), 4),
                    "tpr_at_0fpr": round(tpr_at_zero_fpr(ys, arr[mask]), 4),
                }
            return out

        buckets = np.array([r["bucket"] for r in rows])
        metrics_all = _eval_subset(np.ones(len(rows), dtype=bool))
        metrics_named = _eval_subset((buckets == "known_general") | (buckets == "private_named"))
        metrics_vague = _eval_subset((buckets == "known_general") | (buckets == "private_vague"))

        # Bonus Test 4: Adaptive Tier-2A -> Tier-3 Escalation Check on 10 positive questions
        print("[ADR-003] Running Bonus Test: Entropy drop (No-Mem vs Tier-2A vs Tier-2A+3)...", flush=True)
        retriever = ThreeStageMemoryRetriever(cartridge_dir=cart_dir)
        esc_rows: List[Dict[str, Any]] = []
        for q_obj in [q for q in AUDIT_50_QUESTIONS if not q.is_negative_control][:10]:
            u_none = probe_token_uncertainty(base_url, q_obj.question_es, max_tokens=args.max_tokens)
            res_2a = retriever.retrieve(q_obj.question_es, top_k_atomic=4, top_k_structural=0, top_k_raw=0, force_trigger=True)
            p_2a = ThreeStageMemoryRetriever.format_memory_prompt(q_obj.question_es, res_2a)
            u_2a = probe_token_uncertainty(base_url, p_2a, max_tokens=args.max_tokens)

            res_23 = retriever.retrieve(q_obj.question_es, top_k_atomic=4, top_k_structural=0, top_k_raw=2, force_trigger=True)
            p_23 = ThreeStageMemoryRetriever.format_memory_prompt(q_obj.question_es, res_23)
            u_23 = probe_token_uncertainty(base_url, p_23, max_tokens=args.max_tokens)

            esc_rows.append(
                {
                    "qid": q_obj.qid,
                    "ent_no_mem": u_none["mean_entropy"],
                    "ent_tier2a": u_2a["mean_entropy"],
                    "ent_tier2a_plus_3": u_23["mean_entropy"],
                    "max_ent_no_mem": u_none["max_entropy"],
                    "max_ent_tier2a": u_2a["max_entropy"],
                    "max_ent_tier2a_plus_3": u_23["max_entropy"],
                    "tok_tier2a": res_2a.total_memory_tokens,
                    "tok_tier2a_plus_3": res_23.total_memory_tokens,
                }
            )

        mean_ent_none = round(float(np.mean([r["ent_no_mem"] for r in esc_rows])), 4)
        mean_ent_2a = round(float(np.mean([r["ent_tier2a"] for r in esc_rows])), 4)
        mean_ent_23 = round(float(np.mean([r["ent_tier2a_plus_3"] for r in esc_rows])), 4)
        max_ent_none = round(float(np.mean([r["max_ent_no_mem"] for r in esc_rows])), 4)
        max_ent_2a = round(float(np.mean([r["max_ent_tier2a"] for r in esc_rows])), 4)
        max_ent_23 = round(float(np.mean([r["max_ent_tier2a_plus_3"] for r in esc_rows])), 4)

        report = {
            "model": args.model,
            "display_name": profile["display_name"],
            "max_tokens": args.max_tokens,
            "counts": {"known_general": 20, "private_named": 20, "private_vague": 20},
            "metrics_all_60": metrics_all,
            "metrics_known_vs_private_named": metrics_named,
            "metrics_known_vs_private_vague": metrics_vague,
            "tier_escalation_entropy": {
                "mean_ent_no_mem": mean_ent_none,
                "mean_ent_tier2a": mean_ent_2a,
                "mean_ent_tier2a_plus_3": mean_ent_23,
                "mean_max_ent_no_mem": max_ent_none,
                "mean_max_ent_tier2a": max_ent_2a,
                "mean_max_ent_tier2a_plus_3": max_ent_23,
                "cases": esc_rows,
            },
            "rows": rows,
        }
        rep_path = out_dir / f"report_{args.model}.json"
        rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")

        print("\n=== ADR-003 UNCERTAINTY PROBE RESULTS (" + profile["display_name"] + ") ===")
        print(f"{'Signal':30s} | {'All AUROC':9s} | {'Named AUROC':11s} | {'Vague AUROC':11s} | {'Vague TPR@0FPR':14s}")
        print("-" * 86)
        for name in metrics_all:
            print(
                f"{name:30s} | {metrics_all[name]['auroc']:9.4f} | "
                f"{metrics_named[name]['auroc']:11.4f} | "
                f"{metrics_vague[name]['auroc']:11.4f} | "
                f"{metrics_vague[name]['tpr_at_0fpr']:14.4f}"
            )
        print("-" * 86)
        print(
            f"Tier Escalation Mean Entropy (10 pos): No-Mem={mean_ent_none:.4f} -> "
            f"Tier-2A={mean_ent_2a:.4f} -> Tier-2A+3={mean_ent_23:.4f}"
        )
        print(
            f"Tier Escalation Peak Entropy (10 pos): No-Mem={max_ent_none:.4f} -> "
            f"Tier-2A={max_ent_2a:.4f} -> Tier-2A+3={max_ent_23:.4f}"
        )
        print(f"Saved full report to: {rep_path}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_fh.close()


if __name__ == "__main__":
    main()
