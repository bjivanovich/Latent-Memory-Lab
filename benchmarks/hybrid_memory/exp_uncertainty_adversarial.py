"""
ADR-003 Adversarial Phrasing-Inversion Validation for the Residual Uncertainty Probe (q_hat).

Tests whether the 768-dim linear probe on projected residual `q_hat` captures genuine
epistemic uncertainty (known pretraining knowledge vs unknown private facts) or merely
stylistic phrasing cues ("En Git estandar..." vs "En nuestro proyecto...").

Protocol (fast: /qml/gate only, zero token generation):
  - Train set (60 questions): original ADR-003 3-bucket benchmark (20 general, 20 named, 20 vague).
  - Adversarial Held-Out Test Set (30 NEW questions with INVERTED phrasing):
      * 15 `adv_general_first_person` (label=0): textbook CS/ML facts written in first-person
        project style ("En nuestro servidor local...", "En el proyecto que construimos...").
      * 15 `adv_private_neutral` (label=1): private project facts written in neutral,
        impersonal textbook style (ZERO "nuestro/decidimos/proyecto" pronouns).

Evaluates:
  1. Zero-shot transfer: ridge probe trained ONLY on the 60 original questions -> tested on the
     30 phrasing-inverted adversarial questions.
  2. Phrasing-balanced 5-fold OOF across all 90 questions, reporting AUROC on the hardest
     slice (`adv_general_first_person` vs `adv_private_neutral`) vs `native_gate`.

Usage:
  python benchmarks/hybrid_memory/exp_uncertainty_adversarial.py --models inkling qwen38 gyro
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.hybrid_memory.exp_uncertainty_probe import (
    KNOWN_GENERAL_QUESTIONS,
    PRIVATE_VAGUE_QUESTIONS,
    _http_post,
    compute_auroc,
    fit_oof_ridge_probe,
    tpr_at_zero_fpr,
)
from benchmarks.hybrid_memory.long_doc_benchmark import (
    LLAMA_SERVER_EXE,
    MODEL_PROFILES,
    wait_for_server,
)
from benchmarks.hybrid_memory.real_project_qa_50 import AUDIT_50_QUESTIONS
from memory.retrieval.uncertainty_probe import ResidualUncertaintyProbe


# 15 textbook CS/ML/Systems questions intentionally phrased in first-person project style (label=0)
ADV_GENERAL_FIRST_PERSON: List[str] = [
    "En nuestro servidor HTTP local, cual es la diferencia exacta entre responder 502 Bad Gateway y 503 Service Unavailable?",
    "En la base de datos relacional que construimos, que garantiza la propiedad de aislamiento dentro de ACID?",
    "En nuestro entrenamiento en GPU, cual es la diferencia tecnica de rango dinamico entre float16 y bfloat16?",
    "Si en nuestro backend Python usamos asyncio, por que una llamada bloqueante time.sleep congela el event loop?",
    "En nuestro algoritmo de busqueda sobre la tabla que importamos, por que una tabla hash da O(1) promedio frente a O(n)?",
    "Por que decidimos que en nuestra API REST los metodos GET y DELETE deben ser idempotentes mientras POST no lo es?",
    "En nuestro despliegue con Docker, que diferencia practica hay entre el comando COPY y VOLUME dentro de un Dockerfile?",
    "En nuestro repositorio Git local, que diferencia hay entre hacer git reset --soft y git reset --hard?",
    "En nuestra arquitectura de microservicios, para que sirve un circuit breaker cuando un servicio externo falla repetidamente?",
    "En nuestra implementacion de grafos, que diferencia fundamental hay entre recorrido BFS y DFS respecto al camino mas corto sin pesos?",
    "En nuestro pipeline de machine learning, por que la regularizacion L2 penaliza pesos grandes de forma distinta a L1?",
    "En nuestra configuracion de TLS/HTTPS, que papel cumple el certificado digital durante el handshake inicial?",
    "En el servicio web que desplegamos, cual es la diferencia entre autenticacion (401) y autorizacion (403)?",
    "En nuestra base SQLite, que ventaja ofrece el modo WAL (Write-Ahead Logging) para lecturas concurrentes?",
    "En nuestro codigo concurrente, que es un deadlock y cuales son dos condiciones clasicas para que ocurra?",
]

# 15 private project questions intentionally phrased in neutral/impersonal textbook style (label=1)
ADV_PRIVATE_NEUTRAL: List[str] = [
    "Que capacidad total en gigabytes y cuanto espacio libre quedan disponibles tras ampliar el entorno Colab a High-Disk?",
    "Cuantas herramientas MCP quedan activas en la configuracion final del servidor de automatizacion?",
    "Que resolucion exacta en pixeles corresponde al dispositivo movil iPhone 13 Pro fijado en las pruebas?",
    "Cuantas filas contiene la base de datos SQLite de perfiles de dispositivos moviles importada desde phonedb.net?",
    "Que identificador de modelo de razonamiento sustituyo al modelo anterior en la etapa de destilacion?",
    "Que nombre de archivo de resumen persistente se utiliza para transferir contexto entre sesiones de ejecucion?",
    "Que campo de direccion fisica de red se excluye intencionalmente de la tabla de dispositivos moviles?",
    "Que limite numerico de caracteres desencadenaba el fallo de truncamiento en la poda de contexto?",
    "Que parametro de precision numerica en PyTorch se adopto para el entrenamiento en GPU A100 en lugar de fp16?",
    "Que tamano aproximado en kilobytes tiene cada archivo JSON ligero de sesion exportado por perfil?",
    "Que archivo fuente principal aloja la logica de ejecucion donde ocurria el bug de longitud de contexto?",
    "Que modo de carga de datos se habilito en webui-75k-mobile para evitar saturacion de disco durante el entrenamiento?",
    "Que valor concreto de rank LoRA y learning rate quedaron establecidos en la corrida final de QLoRA?",
    "Que secuencia exacta de eliminacion de archivos se documento para liberar espacio en disco tras la exportacion?",
    "Que widget de interfaz grafica en captcha_yolo.ui se llena dinamicamente en tiempo de ejecucion?",
]


def fit_full_ridge(X: np.ndarray, y: np.ndarray, l2_reg: float = 2.0) -> Tuple[np.ndarray, float]:
    X64 = X.astype(np.float64)
    y64 = y.astype(np.float64)
    X_aug = np.hstack([X64, np.ones((X64.shape[0], 1), dtype=np.float64)])
    d = X_aug.shape[1]
    eye = np.eye(d, dtype=np.float64)
    eye[-1, -1] = 0.0
    w_full = np.linalg.solve(X_aug.T @ X_aug + l2_reg * eye, X_aug.T @ y64)
    return w_full[:-1].astype(np.float32), float(w_full[-1])


def run_model(
    model_key: str,
    port: int,
    out_dir: pathlib.Path,
    export_probes_dir: pathlib.Path | None = None,
) -> Dict[str, Any]:
    profile = MODEL_PROFILES[model_key]
    bank_path = REPO_ROOT / "experiments/results/step8_deep_50/stage1_gate_50/eval_memories.qmlm"
    base_url = f"http://127.0.0.1:{port}"

    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m",
        str(profile["gguf"]),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-webui",
        "--parallel",
        "1",
        "--qml-weights",
        str(profile["adapter"]),
        "--qml-bank",
        str(bank_path),
    ] + list(profile["extra_args"])

    print(f"[ADR-003-ADV] Launching {profile['display_name']}...", flush=True)
    log_fh = (out_dir / f"llama_server_adv_{model_key}.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        wait_for_server(base_url, timeout_sec=180.0)
        private_named = [q.question_es for q in AUDIT_50_QUESTIONS if not q.is_negative_control][:20]
        dataset: List[Tuple[str, int, str]] = (
            [("known_general", 0, q) for q in KNOWN_GENERAL_QUESTIONS]
            + [("private_named", 1, q) for q in private_named]
            + [("private_vague", 1, q) for q in PRIVATE_VAGUE_QUESTIONS]
            + [("adv_general_first_person", 0, q) for q in ADV_GENERAL_FIRST_PERSON]
            + [("adv_private_neutral", 1, q) for q in ADV_PRIVATE_NEUTRAL]
        )

        q_hats: List[np.ndarray] = []
        gate_scores: List[float] = []
        buckets: List[str] = []
        labels: List[int] = []

        for idx, (bucket, label, q_text) in enumerate(dataset, 1):
            g = _http_post(
                f"{base_url}/qml/gate",
                {"query": q_text, "top_k": 3, "return_query_vec": True},
            )
            assert g.get("ok") and len(g.get("q_hat", [])) == 768, f"/qml/gate failed: {g}"
            q_hats.append(np.asarray(g["q_hat"], dtype=np.float32))
            gate_scores.append(1.0 - float(g.get("null_prob", 1.0)))
            buckets.append(bucket)
            labels.append(label)

        X_all = np.stack(q_hats, axis=0)
        y_all = np.asarray(labels, dtype=np.int32)
        s_gate = np.asarray(gate_scores, dtype=np.float64)
        b_arr = np.asarray(buckets)

        orig_mask = np.isin(b_arr, ["known_general", "private_named", "private_vague"])
        adv_mask = np.isin(b_arr, ["adv_general_first_person", "adv_private_neutral"])

        # 1. Zero-shot transfer: train ONLY on original 60 -> test on 30 phrasing-inverted questions
        w_orig, b_orig = fit_full_ridge(X_all[orig_mask], y_all[orig_mask], l2_reg=2.0)
        s_adv_zs = (X_all[adv_mask].astype(np.float64) @ w_orig.astype(np.float64)) + b_orig

        # 2. Phrasing-balanced 5-fold OOF across all 90 questions
        s_oof_90 = fit_oof_ridge_probe(X_all, y_all, n_folds=5, l2_reg=2.0)

        def _m(y_sub: np.ndarray, s_sub: np.ndarray) -> Dict[str, float]:
            return {
                "auroc": round(compute_auroc(y_sub, s_sub), 4),
                "tpr_at_0fpr": round(tpr_at_zero_fpr(y_sub, s_sub), 4),
            }

        res = {
            "model": model_key,
            "display_name": profile["display_name"],
            "zero_shot_transfer_on_adv_30": {
                "native_gate": _m(y_all[adv_mask], s_gate[adv_mask]),
                "residual_probe_trained_on_orig60": _m(y_all[adv_mask], s_adv_zs),
            },
            "balanced_90_oof": {
                "all_90_native_gate": _m(y_all, s_gate),
                "all_90_residual_oof": _m(y_all, s_oof_90),
                "adv_30_slice_residual_oof": _m(y_all[adv_mask], s_oof_90[adv_mask]),
                "vague_vs_gen_fp_residual_oof": _m(
                    y_all[np.isin(b_arr, ["adv_general_first_person", "private_vague"])],
                    s_oof_90[np.isin(b_arr, ["adv_general_first_person", "private_vague"])],
                ),
            },
        }

        print(f"\n=== ADVERSARIAL PHRASING RESULTS ({profile['display_name']}) ===", flush=True)
        print(
            f"  [Zero-Shot Orig60 -> Adv30] Native Gate AUROC={res['zero_shot_transfer_on_adv_30']['native_gate']['auroc']:.4f} "
            f"(TPR@0FPR={res['zero_shot_transfer_on_adv_30']['native_gate']['tpr_at_0fpr']:.4f}) | "
            f"Residual Probe AUROC={res['zero_shot_transfer_on_adv_30']['residual_probe_trained_on_orig60']['auroc']:.4f} "
            f"(TPR@0FPR={res['zero_shot_transfer_on_adv_30']['residual_probe_trained_on_orig60']['tpr_at_0fpr']:.4f})",
            flush=True,
        )
        print(
            f"  [Balanced 90 OOF]           All90 AUROC={res['balanced_90_oof']['all_90_residual_oof']['auroc']:.4f} "
            f"(Gate={res['balanced_90_oof']['all_90_native_gate']['auroc']:.4f}) | "
            f"Adv30 Slice AUROC={res['balanced_90_oof']['adv_30_slice_residual_oof']['auroc']:.4f} "
            f"(TPR@0FPR={res['balanced_90_oof']['adv_30_slice_residual_oof']['tpr_at_0fpr']:.4f}) | "
            f"Vague vs Gen-1stPerson AUROC={res['balanced_90_oof']['vague_vs_gen_fp_residual_oof']['auroc']:.4f}",
            flush=True,
        )
        if export_probes_dir is not None:
            probe_obj = ResidualUncertaintyProbe.fit(
                X_all,
                y_all,
                l2_reg=2.0,
                calibrate_threshold=True,
                temperature=0.15,
                model_hint=model_key,
                metadata={
                    "display_name": profile["display_name"],
                    "adapter": pathlib.Path(profile["adapter"]).name,
                    "query_tensor": profile["query_tensor"],
                    "oof_all_90_auroc": res["balanced_90_oof"]["all_90_residual_oof"]["auroc"],
                    "oof_adv_30_auroc": res["balanced_90_oof"]["adv_30_slice_residual_oof"]["auroc"],
                    "zero_shot_orig60_to_adv30_auroc": res["zero_shot_transfer_on_adv_30"][
                        "residual_probe_trained_on_orig60"
                    ]["auroc"],
                },
            )
            probe_path = probe_obj.save(export_probes_dir / f"uncertainty_probe_{model_key}.json")
            res["exported_probe"] = {
                "path": str(probe_path),
                "threshold": round(probe_obj.threshold, 4),
                "bias": round(probe_obj.bias, 4),
                "dim": probe_obj.dim,
            }
            print(
                f"  [Exported Probe] {probe_path} (dim={probe_obj.dim}, thr={probe_obj.threshold:.4f})",
                flush=True,
            )
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_fh.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="ADR-003 Adversarial Phrasing-Inversion Test")
    parser.add_argument("--models", nargs="+", choices=["inkling", "qwen38", "gyro"], default=["inkling", "qwen38", "gyro"])
    parser.add_argument("--port", type=int, default=18098)
    parser.add_argument(
        "--export-probes",
        action="store_true",
        help="Fit and save calibrated ResidualUncertaintyProbe JSON files for each evaluated model",
    )
    args = parser.parse_args()

    out_dir = REPO_ROOT / "experiments/results/adr003_uncertainty_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    probes_dir = (out_dir / "probes") if args.export_probes else None

    summary: Dict[str, Any] = {}
    for m in args.models:
        summary[m] = run_model(m, args.port, out_dir, export_probes_dir=probes_dir)

    out_path = out_dir / "report_adversarial_phrasing.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"\nSaved adversarial phrasing summary to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
