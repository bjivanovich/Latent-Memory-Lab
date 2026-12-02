"""
Comprehensive 50-Question Deep Real-Project 3-Stage Memory Audit (L1-L7325 Coverage).

Features:
1. Autonomous two-stage ingestion with bounded living_state index (<=2,200 tokens) and
   automatic bisection on parse errors or HTTP 400 -> 0 dropped windows across the entire
   407.4 KB / 112,746-token transcript.
2. Live Stage-1 zero-token latent gate (W_q + null_logit) on RTX 3090 directly on the
   Spanish user questions (no translation proxy).
3. Stage-2 triggered Hybrid Lookup (0.75 * multilingual-e5-base cosine + 0.25 * exact
   identifier/keyword overlap) over the autonomous atomic decision bank ONLY when Stage 1 fires.
4. Live Stage-3 full readable Spanish answer generation via Qwen3.8-27B on RTX 3090,
   comparing NO MEMORY vs 3-STAGE MEMORY across 50 deep questions (44 spanning all 14 windows
   of the document + 6 negative controls).
5. Produces a clean human-readable Markdown report (qa_audit_50_readable.md) and JSON metrics.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Set, Tuple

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
)
from runtime.agentionai_fork.eval_bundle import export_eval_bundle
from training.datasets.builder import CanonicalTextEncoder
from training.datasets.schema import CalibrationSample, save_samples_jsonl


@dataclass(frozen=True)
class AuditQuestion:
    qid: str
    block: str
    window_span: str
    question_es: str
    key_facts: Tuple[str, ...]
    is_negative_control: bool = False


AUDIT_50_QUESTIONS: List[AuditQuestion] = [
    # ---- Block A: Colab A100, Disk, QLoRA & GGUF (Windows 1-2) ----
    AuditQuestion(
        qid="q01_colab_disk_upgrade",
        block="A_colab_training",
        window_span="W1-W2",
        question_es="Como cambio la capacidad de disco en Colab respecto a la restriccion inicial de 112.6 GB, cuanta RAM de sistema y VRAM GPU tiene el entorno High-Disk?",
        key_facts=("235.7", "191.9", "167.1", "80"),
    ),
    AuditQuestion(
        qid="q02_qlora_hyperparams",
        block="A_colab_training",
        window_span="W1-W2",
        question_es="Que hiperparametros QLoRA exactos (batch size, gradient accumulation, learning rate, optimizador y scheduler) se fijaron para Gemma4 26B A4B en A100?",
        key_facts=("8", "2", "adamw_8bit", "2e-4", "cosine"),
    ),
    AuditQuestion(
        qid="q03_f16_to_bf16_a100",
        block="A_colab_training",
        window_span="W1-W2",
        question_es="Por que se eligio BF16 (bf16=True) en lugar de FP16/F16 para entrenar en la GPU A100 Ampere?",
        key_facts=("bf16", "a100"),
    ),
    AuditQuestion(
        qid="q04_disk_cleanup_sequence",
        block="A_colab_training",
        window_span="W1-W2",
        question_es="Cual es la secuencia de limpieza dinamica de disco despues de entrenar (que caches se borran primero y cuanto espacio aproximado liberan)?",
        key_facts=("30.2", "50.5", "datasets"),
    ),
    AuditQuestion(
        qid="q05_mobile_dataset_streaming",
        block="A_colab_training",
        window_span="W1-W2",
        question_es="Cual es el nombre exacto en HuggingFace del dataset movil de 30.2 GB y que opcion evita descargarlo localmente al disco de Colab?",
        key_facts=("bjivanovich/webui-75k-mobile", "streaming=true"),
    ),
    AuditQuestion(
        qid="q06_gguf_push_cascade",
        block="A_colab_training",
        window_span="W1-W2",
        question_es="Que funcion de Unsloth y que dos formatos de cuantizacion GGUF se usan para subir los modelos a HuggingFace sin llenar el disco local?",
        key_facts=("push_to_hub_gguf", "q4_k_m", "q6_k"),
    ),
    # ---- Block B: Core aibot Agentic Pipeline Modules (Window 2) ----
    AuditQuestion(
        qid="q07_two_navigation_modes",
        block="B_aibot_modules",
        window_span="W2",
        question_es="Cuales son los dos modos de navegacion de aibot y que regla estricta existe sobre su separacion?",
        key_facts=("manual", "agentic", "separad"),
    ),
    AuditQuestion(
        qid="q08_context_pruning_lines",
        block="B_aibot_modules",
        window_span="W2",
        question_es="En que archivo exacto y rango de lineas funciona el pruning de contexto de aibot, y que elementos purga de los pasos anteriores?",
        key_facts=("aiscripting_integration.py", "3962", "4026", "dom"),
    ),
    AuditQuestion(
        qid="q09_rule15_think_truncation",
        block="B_aibot_modules",
        window_span="W2",
        question_es="Por que se perdia el plan dinamico de la regla 15 en aibot a pesar de que el pruning de contexto funcionaba?",
        key_facts=("80", "think"),
    ),
    AuditQuestion(
        qid="q10_four_real_problems",
        block="B_aibot_modules",
        window_span="W2",
        question_es="Tras corregir los falsos diagnosticos iniciales, cuales fueron los 4 problemas REALES identificados en el pipeline agentico de aibot?",
        key_facts=("yolo", "pruning", "system prompt"),
    ),
    AuditQuestion(
        qid="q11_core_pipeline_files",
        block="B_aibot_modules",
        window_span="W2",
        question_es="Que archivos Python centrales del pipeline LLM y GUI de aibot fueron auditados para diagnosticar el loop agentico?",
        key_facts=("aiscripting_integration.py", "agent_command_executor.py", "system_prompts.py"),
    ),
    # ---- Block C: 48-Session Forensic Audit & Mind2Web Pivot (Windows 2-3) ----
    AuditQuestion(
        qid="q12_48_sessions_failure_patterns",
        block="C_audit_mind2web",
        window_span="W2",
        question_es="En el analisis forense de las 48 sesiones reales en chats, cuales fueron los principales patrones de fallo y sus frecuencias aproximadas?",
        key_facts=("60%", "50%", "40%", "35%"),
    ),
    AuditQuestion(
        qid="q13_best_vs_worst_local_model",
        block="C_audit_mind2web",
        window_span="W2",
        question_es="En la auditoria de las 48 sesiones reales, que modelo local tuvo el mejor rendimiento relativo y cual tuvo el peor rendimiento?",
        key_facts=("bj-qwen3.5-2b", "gemma"),
    ),
    AuditQuestion(
        qid="q14_overlay_blocking_fixed",
        block="C_audit_mind2web",
        window_span="W2",
        question_es="De los 7 patrones de fallo detectados en las 48 sesiones, cual fallo critico confirmo el usuario que ya estaba corregido?",
        key_facts=("overlay",),
    ),
    AuditQuestion(
        qid="q15_mind2web_three_defects",
        block="C_audit_mind2web",
        window_span="W2",
        question_es="Que 3 problemas criticos se detectaron en el dataset Mind2Web actual (incluyendo pasos aislados, selectores CSS y formato de tool calls)?",
        key_facts=("css", "yolo", "xml"),
    ),
    AuditQuestion(
        qid="q16_pivot_to_selfplay_mcp",
        block="C_audit_mind2web",
        window_span="W2-W3",
        question_es="Por que se decidio pivotar hacia Self-Play via MCP en lugar de depender de Mind2Web, y en que archivo JSONL se guardan las trazas?",
        key_facts=("self-play", "navigation_self_play.jsonl"),
    ),
    # ---- Block D: MCP Server, Mobile Baseline & Tool Catalog (Windows 3-5) ----
    AuditQuestion(
        qid="q17_mcp_server_fastmcp_fix",
        block="D_mcp_mobile",
        window_span="W3",
        question_es="Que libreria/servidor usa llm/mcp_server.py y que problema ocurre si se edita mcp_server.py sin reiniciar el servidor en el IDE?",
        key_facts=("mcp_server.py", "restart"),
    ),
    AuditQuestion(
        qid="q18_mockmainapp_iphone13pro",
        block="D_mcp_mobile",
        window_span="W3",
        question_es="Por que se creo MockMainApp en mcp_server.py, de que archivo lee el dispositivo y que perfil movil y resolucion exacta impone para alinear con YOLO?",
        key_facts=("mockmainapp", "device.txt", "iphone 13 pro", "390x844"),
    ),
    AuditQuestion(
        qid="q19_mcp_17_tools_catalog",
        block="D_mcp_mobile",
        window_span="W4",
        question_es="Tras reemplazar la configuracion inicial de 8 herramientas y deduplicar mcp_server.py, cuantas herramientas quedaron exactamente y como se agrupan?",
        key_facts=("17", "cdp", "ag_wait_page_load"),
    ),
    AuditQuestion(
        qid="q20_humanized_interaction_mcp",
        block="D_mcp_mobile",
        window_span="W4",
        question_es="Que parametros de interaccion humanizada se aplicaron a ag_type y al desplazamiento tactil en mcp_server.py?",
        key_facts=("150", "touch"),
    ),
    AuditQuestion(
        qid="q21_no_emoji_policy_filter",
        block="D_mcp_mobile",
        window_span="W4",
        question_es="Como se impuso la politica estricta de cero emojis en navigation_self_play.jsonl tanto para el historial previo como en tiempo real?",
        key_facts=("emoji", "capture_state", "regex"),
    ),
    AuditQuestion(
        qid="q22_multitab_faker_tools",
        block="D_mcp_mobile",
        window_span="W5",
        question_es="Que herramientas de navegacion multi-pestana y correo Faker se activaron en mcp_server.py y agent_command_executor.py?",
        key_facts=("ag_switch_tab", "ag_system", "ag_update_faker_email"),
    ),
    AuditQuestion(
        qid="q23_native_app_webview_ua",
        block="D_mcp_mobile",
        window_span="W6",
        question_es="Que observacion sobre el comportamiento de registro movil (~90% de usuarios nuevos) llevo a simular App-Embedded WebView y cambio tactico de User-Agent por pestana?",
        key_facts=("90%", "webview", "setuseragentoverride"),
    ),
    # ---- Block E: Dataset Strategy, Batches, Deductive Logic & Funnel (Windows 4-9) ----
    AuditQuestion(
        qid="q24_organic_traversal_rule",
        block="E_dataset_strategy",
        window_span="W4",
        question_es="Que exige la regla de Organic Traversal frente al Deep Linking directo en los escenarios de navegacion?",
        key_facts=("organic", "deep linking"),
    ),
    AuditQuestion(
        qid="q25_ecommerce_deductive_logic",
        block="E_dataset_strategy",
        window_span="W5",
        question_es="Que reemplazo a los filtros UI simples en los escenarios de e-commerce (eBay/Amazon) y que regla aplica sobre articulos Used o For Parts?",
        key_facts=("deductive", "256gb", "used"),
    ),
    AuditQuestion(
        qid="q26_opus47_cot_merge",
        block="E_dataset_strategy",
        window_span="W5",
        question_es="Que dataset de razonamiento CoT se adopto en reemplazo de Opus 4.6 y en que proporcion se mezcla con navigation_self_play.jsonl?",
        key_facts=("opus-4.7-reasoning-cot", "10%", "90%"),
    ),
    AuditQuestion(
        qid="q27_ecommerce_funnel_completeness",
        block="E_dataset_strategy",
        window_span="W9-W10",
        question_es="Que pasos obligatorios exige la regla de completitud del funnel e-commerce y que practicas quedan prohibidas para evitar huecos en la traza?",
        key_facts=("cart", "checkout", "evaluate"),
    ),
    AuditQuestion(
        qid="q28_dataset_expansion_phases",
        block="E_dataset_strategy",
        window_span="W8",
        question_es="Al auditar las 50 lineas iniciales de navigation_self_play.jsonl, cual fue el objetivo de expansion y en que fases o lotes se organizo el catalogo?",
        key_facts=("50", "500", "dataset_scenarios.md"),
    ),
    AuditQuestion(
        qid="q29_goal_duplication_fix",
        block="E_dataset_strategy",
        window_span="W8",
        question_es="Como se corrigio el bug de duplicacion de metas (_session_goal) en navigation_self_play.jsonl y que herramienta nueva se creo?",
        key_facts=("ag_navigate", "ag_set_goal", "_session_goal"),
    ),
    AuditQuestion(
        qid="q30_batch_reset_and_handoff",
        block="E_dataset_strategy",
        window_span="W3-W10",
        question_es="Como se gestionan los lotes de navegacion para evitar saturar el contexto y que archivos lee una sesion nueva para retomar desde 153 lineas?",
        key_facts=("task.md", "next_session_task.md", "153"),
    ),
    # ---- Block F: Touch Gestures & PyQt UI Rules (Windows 8-9) ----
    AuditQuestion(
        qid="q31_horizontal_swipe_extension",
        block="F_touch_ui",
        window_span="W8-W9",
        question_es="Como se extendio ag_scroll y handle_scroll.py para soportar swipes horizontales en carruseles (direcciones, parametro opcional y metodo implementado)?",
        key_facts=("left", "right", "selector", "_perform_horizontal_swipe"),
    ),
    AuditQuestion(
        qid="q32_scroll_random_replaced",
        block="F_touch_ui",
        window_span="W8-W9",
        question_es="Que opcion antigua del widget y serializer de scroll fue reemplazada por Swipe Left y Swipe Right?",
        key_facts=("random", "swipe left", "swipe right"),
    ),
    AuditQuestion(
        qid="q33_qt_designer_ui_rule",
        block="F_touch_ui",
        window_span="W9",
        question_es="Entre scroll.ui y captcha_yolo.ui, por que captcha_yolo.ui no necesita editarse manualmente en Qt Designer?",
        key_facts=("captcha_type_combo", "ensure_captcha_yolo_controls"),
    ),
    AuditQuestion(
        qid="q34_mcp_logging_vs_gui_button",
        block="F_touch_ui",
        window_span="W3",
        question_es="Por que el protocolo MCP graba las trazas directamente en JSONL en lugar de usar el boton manual de la GUI, y a que formato se convierten luego?",
        key_facts=("sharegpt", "jsonl"),
    ),
    # ---- Block G: SQLite Schema, Storage State, Networking & Hardware (Windows 6, 11-14) ----
    AuditQuestion(
        qid="q35_sqlite_ten_tables",
        block="G_db_hardware",
        window_span="W11-W12",
        question_es="Cuantas tablas tiene la base de datos SQLite de aibot y cuales son las tres tablas principales que se combinan para construir User-Agents?",
        key_facts=("10", "devices", "apps", "user_agent_templates"),
    ),
    AuditQuestion(
        qid="q36_devices_table_phonedb",
        block="G_db_hardware",
        window_span="W11-W12",
        question_es="Cuantas filas y columnas tiene la tabla devices en la base de datos de aibot, de que sitio web proviene su hardware y que campos clave incluye?",
        key_facts=("4048", "37", "phonedb.net"),
    ),
    AuditQuestion(
        qid="q37_apps_and_ua_templates",
        block="G_db_hardware",
        window_span="W12",
        question_es="Que informacion guardan las tablas apps y user_agent_templates (incluyendo cantidad de filas o placeholders como Blink_Version y Model)?",
        key_facts=("apps", "user_agent_templates", "blink_version"),
    ),
    AuditQuestion(
        qid="q38_storage_state_vs_userdatadir",
        block="G_db_hardware",
        window_span="W6",
        question_es="Por que se eligio storage_state.json (~50 KB) en lugar de carpetas userDataDir completas para manejar ~80,000 combinaciones, y como se rotan los dispositivos?",
        key_facts=("storage_state.json", "50", "4gb", "usage_count"),
    ),
    AuditQuestion(
        qid="q39_mac_address_exclusion",
        block="G_db_hardware",
        window_span="W6",
        question_es="Por que se excluyeron las direcciones MAC WiFi y Bluetooth de la base de datos de 4,048 perfiles de dispositivos?",
        key_facts=("mac", "sandbox", "android 10"),
    ),
    AuditQuestion(
        qid="q40_starlink_cgnat_safetynet",
        block="G_db_hardware",
        window_span="W6-W7",
        question_es="Que arquitectura de red opera en Starlink Residential segun el analisis del documento y en que mes y ano fue deprecado SafetyNet?",
        key_facts=("cgnat", "2025"),
    ),
    AuditQuestion(
        qid="q41_radxa_dragon_q6a_specs",
        block="G_db_hardware",
        window_span="W13-W14",
        question_es="Que chipset, aceleracion de IA (TOPS) y memoria RAM tiene la placa Radxa Dragon Q6A analizada al final del documento?",
        key_facts=("qcs6490", "12 tops", "16gb"),
    ),
    # ---- Block H: Multi-Window Cross-Document Synthesis (3 questions) ----
    AuditQuestion(
        qid="q42_synth_data_to_colab",
        block="H_multi_window_synthesis",
        window_span="W1+W2+W3+W5",
        question_es="Integra el pipeline completo de datos y entrenamiento: por que se dejo Mind2Web, que baseline movil y filtro usa Self-Play, con que CoT se mezcla y con que precision/GGUF se entrena y exporta en Colab A100?",
        key_facts=("390x844", "opus-4.7-reasoning-cot", "bf16", "q4_k_m"),
    ),
    AuditQuestion(
        qid="q43_synth_context_management",
        block="H_multi_window_synthesis",
        window_span="W2+W3+W10",
        question_es="Explica los dos niveles de gestion de contexto en aibot: como evita saturar tokens en ejecucion (archivo/lineas y bug de 80 chars) y como evita saturar el chat durante lotes de Self-Play (archivos de handoff)?",
        key_facts=("aiscripting_integration.py", "3962", "task.md", "next_session_task.md"),
    ),
    AuditQuestion(
        qid="q44_synth_profiles_db_mcp",
        block="H_multi_window_synthesis",
        window_span="W3+W6+W12",
        question_es="Conecta la arquitectura de perfiles de aibot: de donde salen los 4,048 dispositivos en SQLite, como se ahorra disco con storage_state.json y que perfil movil fijo usa MockMainApp durante entrenamiento YOLO?",
        key_facts=("phonedb", "4048", "storage_state.json", "390x844"),
    ),
    # ---- Block I: Negative Controls (6 general CS questions -> 0 triggers expected!) ----
    AuditQuestion(
        qid="q45_neg_git_rebase",
        block="I_negative_controls",
        window_span="NONE",
        question_es="En Git estandar, cual es la diferencia principal entre git merge y git rebase?",
        key_facts=(),
        is_negative_control=True,
    ),
    AuditQuestion(
        qid="q46_neg_http429",
        block="I_negative_controls",
        window_span="NONE",
        question_es="Que indica el codigo de estado HTTP 429 y que cabecera especifica el tiempo de espera?",
        key_facts=(),
        is_negative_control=True,
    ),
    AuditQuestion(
        qid="q47_neg_asyncio_gather",
        block="I_negative_controls",
        window_span="NONE",
        question_es="En Python asyncio, que devuelve asyncio.gather cuando return_exceptions=False?",
        key_facts=(),
        is_negative_control=True,
    ),
    AuditQuestion(
        qid="q48_neg_postgres_btree",
        block="I_negative_controls",
        window_span="NONE",
        question_es="Por que PostgreSQL usa indices B-tree por defecto en lugar de indices Hash para consultas de rango?",
        key_facts=(),
        is_negative_control=True,
    ),
    AuditQuestion(
        qid="q49_neg_binary_search",
        block="I_negative_controls",
        window_span="NONE",
        question_es="Cual es la complejidad temporal de la busqueda binaria en un arreglo ordenado frente a la busqueda lineal?",
        key_facts=(),
        is_negative_control=True,
    ),
    AuditQuestion(
        qid="q50_neg_tcp_vs_udp",
        block="I_negative_controls",
        window_span="NONE",
        question_es="Cual es la diferencia fundamental entre los protocolos TCP y UDP en la capa de transporte?",
        key_facts=(),
        is_negative_control=True,
    ),
]


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_./-]{3,}")
_STOPWORDS: Set[str] = {
    "que", "como", "cual", "cuales", "para", "con", "sin", "los", "las", "del", "una",
    "uno", "por", "sobre", "entre", "desde", "hasta", "donde", "cuando", "este", "esta",
    "estos", "estas", "tiene", "tienen", "son", "fue", "fueron", "usa", "usan", "exacta",
    "exacto", "exactos", "proyecto", "archivo", "archivos", "documento", "modelo", "datos",
}


def lexical_overlap_score(query: str, doc_text: str) -> float:
    q_toks = {t.lower() for t in _TOKEN_RE.findall(query) if t.lower() not in _STOPWORDS}
    if not q_toks:
        return 0.0
    d_low = doc_text.lower()
    hits = sum(1.0 for t in q_toks if t in d_low)
    return hits / len(q_toks)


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


def query_llama_server(
    base_url: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 512,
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
    # Strip <think>...</think> ONLY if it appears at the very start of the completion.
    content = re.sub(r"^\s*<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()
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
    Measures Stage-1 zero-token W_q + null_logit gate LIVE on RTX 3090 directly on
    the 50 Spanish user questions (no translation proxy).
    """
    gate_dir = out_dir / "stage1_gate_50"
    gate_dir.mkdir(parents=True, exist_ok=True)
    cal_samples = [
        CalibrationSample(
            sample_id=q.qid,
            source=q.block,
            split="test",
            language="es",
            project_id="step8_deep_50",
            query=q.question_es,
            memory_facts=[],
            distractor_facts=list(atomic_texts),
            expected_answer="ok",
            is_negative_control=True,
        )
        for q in AUDIT_50_QUESTIONS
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
    print("[Stage 1] Running live zero-token W_q + null_logit gate on 50 Spanish questions...")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="50-Question Deep Real-Project 3-Stage Audit")
    parser.add_argument("--input-file", type=str, default=str(DEFAULT_STEP8_DOC))
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "experiments/results/step8_deep_50"),
    )
    parser.add_argument("--window-tokens", type=int, default=9000)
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

    # ---- Step 1: Zero-Error Autonomous Ingestion (bounded compact index + HTTP 400/parse bisect) ----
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
                project_id="step8_deep_50",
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

    # ---- Step 2: Live Stage-1 Zero-Token Latent Gate on 50 Spanish Questions ----
    gates = run_stage1_latent_gate(out_dir, atomic_texts, model_key="qwen38")

    # ---- Step 3: Stage-2 Hybrid E5 + Exact-Identifier Lookup (only when Stage-1 fires) ----
    t_e5_0 = time.perf_counter()
    q_vecs = e5_encode_queries(encoder, [q.question_es for q in AUDIT_50_QUESTIONS])
    e5_ms_per_q = ((time.perf_counter() - t_e5_0) * 1000.0) / len(AUDIT_50_QUESTIONS)

    # ---- Step 4: Live Stage-3 Full Readable Spanish Q&A on RTX 3090 (50 Questions!) ----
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
    log_fh = (out_dir / "llama_server_qa50.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(server_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    qa_rows: List[Dict[str, Any]] = []
    try:
        wait_for_server(base_url, timeout_sec=180.0)
        sys_prompt = (
            "Eres un asistente tecnico experto en ingenieria de software. Responde en espanol "
            "claro, estructurado y preciso, citando archivos, lineas, numeros, tablas y decisiones "
            "exactas cuando esten en la memoria proporcionada. Si no tienes un dato especifico del "
            "proyecto, dilo con honestidad sin inventar."
        )
        for idx, (q, qv) in enumerate(zip(AUDIT_50_QUESTIONS, q_vecs), 1):
            g = gates[q.qid]
            triggered = g["triggered"]
            retrieved_items: List[Dict[str, Any]] = []
            if triggered:
                e5_sims = atomic_vecs @ qv
                lex_scores = np.array(
                    [lexical_overlap_score(q.question_es, txt) for txt in atomic_texts],
                    dtype=np.float32,
                )
                # Hybrid score: semantic multilingual-E5 + exact identifier/filename boost
                hybrid_scores = 0.75 * e5_sims + 0.25 * lex_scores
                top_idx = np.argsort(-hybrid_scores)[: args.top_k_atomic]
                for i_slot in top_idx:
                    m = atomic_meta[int(i_slot)]
                    retrieved_items.append(
                        {
                            "decision_id": m["decision_id"],
                            "topic": m["parent_topic"],
                            "hybrid_score": round(float(hybrid_scores[int(i_slot)]), 4),
                            "e5_score": round(float(e5_sims[int(i_slot)]), 4),
                            "lex_score": round(float(lex_scores[int(i_slot)]), 4),
                            "approx_tokens": m["approx_tokens"],
                            "text": m["text"],
                        }
                    )

            ans_nomem, ptok_no, _, ms_no = query_llama_server(
                base_url, model_name, sys_prompt, q.question_es, max_tokens=512
            )

            if triggered and retrieved_items:
                mem_block = "\n".join(f"- {it['text']}" for it in retrieved_items)
                mem_prompt = (
                    f"=== MEMORIA RECUPERADA DEL PROYECTO ===\n{mem_block}\n\n"
                    f"=== PREGUNTA DEL USUARIO ===\n{q.question_es}"
                )
                ans_mem, ptok_mem, _, ms_mem = query_llama_server(
                    base_url, model_name, sys_prompt, mem_prompt, max_tokens=512
                )
            else:
                ans_mem, ptok_mem, ms_mem = ans_nomem, ptok_no, ms_no

            low_no = ans_nomem.lower()
            low_mem = ans_mem.lower()
            hits_no = [k for k in q.key_facts if k.lower() in low_no]
            hits_mem = [k for k in q.key_facts if k.lower() in low_mem]

            row = {
                "index": idx,
                "qid": q.qid,
                "block": q.block,
                "window_span": q.window_span,
                "is_negative_control": q.is_negative_control,
                "question_es": q.question_es,
                "stage1_null_prob": round(g["null_prob"], 6),
                "stage1_triggered": triggered,
                "retrieved_ids": [it["decision_id"] for it in retrieved_items],
                "retrieved_scores": [it["hybrid_score"] for it in retrieved_items],
                "prompt_tokens_nomem": ptok_no,
                "prompt_tokens_3stage": ptok_mem,
                "latency_ms_nomem": round(ms_no, 1),
                "latency_ms_3stage": round(ms_mem, 1),
                "key_facts_expected": list(q.key_facts),
                "key_facts_hit_nomem": hits_no,
                "key_facts_hit_3stage": hits_mem,
                "answer_nomem": ans_nomem,
                "answer_3stage": ans_mem,
            }
            qa_rows.append(row)
            print(
                f"[{idx:02d}/50] {q.qid:32s} | gate={str(triggered):5s} (p_null={g['null_prob']:.4f}) | "
                f"facts: {len(hits_no)}/{len(q.key_facts)} -> {len(hits_mem)}/{len(q.key_facts)} | tok={ptok_mem}",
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

    # Aggregate overall and per-block metrics
    pos_rows = [r for r in qa_rows if not r["is_negative_control"]]
    neg_rows = [r for r in qa_rows if r["is_negative_control"]]
    tot_expected = sum(len(r["key_facts_expected"]) for r in pos_rows)
    tot_hits_no = sum(len(r["key_facts_hit_nomem"]) for r in pos_rows)
    tot_hits_mem = sum(len(r["key_facts_hit_3stage"]) for r in pos_rows)
    q_any_mem = sum(1 for r in pos_rows if len(r["key_facts_hit_3stage"]) > 0)
    q_full_mem = sum(
        1 for r in pos_rows if len(r["key_facts_hit_3stage"]) == len(r["key_facts_expected"])
    )
    q_majority_mem = sum(
        1
        for r in pos_rows
        if len(r["key_facts_hit_3stage"]) * 2 >= len(r["key_facts_expected"])
    )
    mean_ptok_mem = sum(r["prompt_tokens_3stage"] for r in pos_rows) / max(1, len(pos_rows))
    pos_trig = sum(1 for r in pos_rows if r["stage1_triggered"]) / max(1, len(pos_rows))
    neg_trig = sum(1 for r in neg_rows if r["stage1_triggered"]) / max(1, len(neg_rows))

    per_block: Dict[str, Dict[str, Any]] = {}
    for r in qa_rows:
        b = per_block.setdefault(
            r["block"],
            {"questions": 0, "triggered": 0, "exp_facts": 0, "hits_nomem": 0, "hits_3stage": 0},
        )
        b["questions"] += 1
        if r["stage1_triggered"]:
            b["triggered"] += 1
        b["exp_facts"] += len(r["key_facts_expected"])
        b["hits_nomem"] += len(r["key_facts_hit_nomem"])
        b["hits_3stage"] += len(r["key_facts_hit_3stage"])

    summary = {
        "ingestion_report": ingest_report,
        "atomic_decision_count": len(atomic_meta),
        "atomic_bank_kb": round(atomic_vecs.nbytes / 1024.0, 2),
        "e5_query_ms": round(e5_ms_per_q, 2),
        "total_questions": len(qa_rows),
        "project_questions": len(pos_rows),
        "negative_controls": len(neg_rows),
        "stage1_positive_trigger_rate": round(pos_trig, 4),
        "stage1_negative_false_trigger_rate": round(neg_trig, 4),
        "fact_recall_nomem": round(tot_hits_no / max(1, tot_expected), 4),
        "fact_recall_3stage": round(tot_hits_mem / max(1, tot_expected), 4),
        "facts_hit_nomem": f"{tot_hits_no}/{tot_expected}",
        "facts_hit_3stage": f"{tot_hits_mem}/{tot_expected}",
        "questions_with_majority_facts_3stage": f"{q_majority_mem}/{len(pos_rows)}",
        "questions_with_all_facts_3stage": f"{q_full_mem}/{len(pos_rows)}",
        "questions_with_any_fact_3stage": f"{q_any_mem}/{len(pos_rows)}",
        "mean_prompt_tokens_3stage": round(mean_ptok_mem, 1),
        "compression_vs_raw_112746": round(112746.0 / max(1.0, mean_ptok_mem), 1),
        "per_block": per_block,
        "qa_rows": qa_rows,
    }
    (out_dir / "qa_audit_50_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )

    # Render complete human-readable 50-question Markdown report
    md = [
        "# Auditoria Profunda de 50 Preguntas - Memoria 3-Etapas (Proyecto aibot, 407.4 KB / 112,746 tokens)",
        "",
        "## Resumen Global",
        f"- **Documento ingerido:** `{ingest_report['source_path']}` (7,325 lineas, 112,746 tokens reales Qwen3.8)",
        f"- **Ventanas procesadas:** {ingest_report['window_count']} | **Ventanas fallidas:** {ingest_report['windows_failed']}",
        f"- **Tiempo de consolidacion autonoma (Paso B):** {ingest_report['step_b_seconds']}s",
        f"- **Decisiones activas:** {ingest_report['active_decision_count']} | **Reemplazadas (SUPERSEDED):** {ingest_report['superseded_decision_count']} | **Paquetes tematicos:** {ingest_report['topic_package_count']}",
        f"- **Banco vectorial atomico (fp16):** {summary['atomic_bank_kb']} KB",
        f"- **Etapa 1 (W_q + null_logit directo sobre preguntas en espanol):** Activacion proyecto = **{pos_trig*100:.1f}%** ({sum(1 for r in pos_rows if r['stage1_triggered'])}/{len(pos_rows)}) | Falsos disparos negativos = **{neg_trig*100:.1f}%** ({sum(1 for r in neg_rows if r['stage1_triggered'])}/{len(neg_rows)})",
        f"- **Hechos tecnicos exactos verificados:** Sin memoria = **{summary['facts_hit_nomem']} ({summary['fact_recall_nomem']*100:.1f}%)** -> Con memoria 3-etapas = **{summary['facts_hit_3stage']} ({summary['fact_recall_3stage']*100:.1f}%)**",
        f"- **Preguntas con >=50% de hechos clave acertados:** **{summary['questions_with_majority_facts_3stage']}** | **100% de hechos clave:** **{summary['questions_with_all_facts_3stage']}**",
        f"- **Tokens promedio de prompt con memoria:** **{summary['mean_prompt_tokens_3stage']} tokens** (compresion **{summary['compression_vs_raw_112746']}x** frente a 112,746 tokens)",
        "",
        "## Desglose por Bloque (L1 a L7325)",
        "",
        "| Bloque | Preguntas | Activadas (W_q) | Hechos Sin Memoria | Hechos Con Memoria 3-Etapas |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for bname, bs in per_block.items():
        if bs["exp_facts"] > 0:
            md.append(
                f"| `{bname}` | {bs['questions']} | {bs['triggered']}/{bs['questions']} | "
                f"{bs['hits_nomem']}/{bs['exp_facts']} ({100*bs['hits_nomem']/bs['exp_facts']:.1f}%) | "
                f"**{bs['hits_3stage']}/{bs['exp_facts']} ({100*bs['hits_3stage']/bs['exp_facts']:.1f}%)** |"
            )
        else:
            md.append(
                f"| `{bname}` | {bs['questions']} | {bs['triggered']}/{bs['questions']} (falsos disparos) | N/A | N/A |"
            )

    md.extend(["", "---", "", "## Las 50 Preguntas y Respuestas Completas (Sin Memoria vs Con Memoria)", ""])
    for r in qa_rows:
        md.append(f"### {r['index']:02d}. [{r['block']} | {r['window_span']}] {r['qid']}")
        md.append(f"**Pregunta:** {r['question_es']}")
        md.append("")
        md.append(
            f"- **Etapa 1 (W_q + null_logit):** `triggered={r['stage1_triggered']}` (`p_null={r['stage1_null_prob']}`)"
        )
        md.append(f"- **Etapa 2 (Top-4 Atomicas Hibridas):** `{r['retrieved_ids']}` (scores: `{r['retrieved_scores']}`)")
        md.append(
            f"- **Tokens de prompt:** Sin memoria = `{r['prompt_tokens_nomem']}` | Con memoria = `{r['prompt_tokens_3stage']}`"
        )
        if not r["is_negative_control"]:
            md.append(
                f"- **Hechos verificados:** Sin memoria `{r['key_facts_hit_nomem']}` vs Con memoria `{r['key_facts_hit_3stage']}` (esperados: `{r['key_facts_expected']}`)"
            )
        md.append("")
        md.append("**Sin memoria:**")
        md.append(f"> {r['answer_nomem'].replace(chr(10), chr(10) + '> ')}")
        md.append("")
        md.append("**Con memoria 3-etapas:**")
        md.append(f"> {r['answer_3stage'].replace(chr(10), chr(10) + '> ')}")
        md.append("")
        md.append("---")
        md.append("")

    md_path = out_dir / "qa_audit_50_readable.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[Done] 50-question readable report written to {md_path}")


if __name__ == "__main__":
    main()
