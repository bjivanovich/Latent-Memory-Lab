"""
Bootstraps the real multi-project cartridge registry (`aibot`, `qwen_memory_lab`, `unme`,
`_global_patterns`), runs deterministic Tier-2B `.ui`/`.py` structural indexing on real
codebases, and executes a live end-to-end OpenAI HTTP test through `tools/memory_proxy_server.py`
-> `llama-server.exe` (Qwen3.8-27B on RTX 3090).
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.hybrid_memory.long_doc_benchmark import (
    LLAMA_SERVER_EXE,
    MODEL_PROFILES,
    wait_for_server,
)
from memory.ingestion.auto_ingestor import estimate_tokens
from memory.ingestion.structural_indexer import index_workspace_into_cartridge
from memory.retrieval.multi_project_router import MultiProjectMemoryHub
from tools.memory_proxy_server import create_proxy_handler
from training.datasets.builder import CanonicalTextEncoder


AIBOT_CODE_DIR = pathlib.Path(r"D:\aibot_workspace\project")
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
REGISTRY_PATH = RESULTS_DIR / "cartridges_registry.json"


def _seed_unme_starter_cartridge(unme_dir: pathlib.Path, encoder: CanonicalTextEncoder) -> None:
    unme_dir.mkdir(parents=True, exist_ok=True)
    decisions = [
        {
            "decision_id": "unme_memory_integration_goal",
            "parent_topic": "unme_architecture",
            "milestone_state": "ACTIVE",
            "files": ["D:/unme"],
            "text": (
                "[unme_architecture / unme_memory_integration_goal] [ACTIVE] UNME is the main "
                "production memory project that inherits validated memory components, adapters, "
                "and retrieval architecture from Qwen-Memory-Lab without mixing project cartridges."
            ),
        },
        {
            "decision_id": "unme_strict_isolation_policy",
            "parent_topic": "unme_architecture",
            "milestone_state": "IMPLEMENTED",
            "files": ["cartridges_registry.json"],
            "text": (
                "[unme_architecture / unme_strict_isolation_policy] [IMPLEMENTED] UNME enforces "
                "1 writable primary cartridge per active project plus read-only linked/on-demand "
                "cross-project mounts and a shared _global_patterns cartridge."
            ),
        },
    ]
    for d in decisions:
        d["approx_tokens"] = estimate_tokens(d["text"])
    texts = [d["text"] for d in decisions]
    vecs = encoder.encode_passages(texts).astype(np.float16)
    (unme_dir / "atomic_decisions_meta.json").write_text(
        json.dumps(decisions, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    (unme_dir / "atomic_memory_index.json").write_text(
        json.dumps({t: i for i, t in enumerate(texts)}, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    np.savez_compressed(unme_dir / "atomic_memory_bank.npz", vectors=vecs)


def _post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    encoder = CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512)

    aibot_cart = RESULTS_DIR / "aibot_real_history"
    qml_cart = RESULTS_DIR / "qwen_memory_lab_cartridge"
    unme_cart = RESULTS_DIR / "unme_cartridge"

    # 1. Deterministic Tier-2B Structural Index of real Qwen-Memory-Lab (.py + ADR .md docs)
    print("[1/4] Indexing Qwen-Memory-Lab (.py + docs/*.md) deterministically...")
    qml_stats = index_workspace_into_cartridge(
        workspace_dir=REPO_ROOT,
        cartridge_dir=qml_cart,
        encoder=encoder,
        include_ui=False,
        include_py=True,
        include_md=True,
        max_records=600,
    )
    print(f"  qwen_memory_lab Tier-2B: {qml_stats}")

    # 2. Deterministic Tier-2B Structural Index of real AIBot codebase (.ui + .py -> 100% objectNames!)
    aibot_struct_stats: Dict[str, Any] = {}
    sample_ui_widget_name = ""
    sample_ui_file = ""
    if AIBOT_CODE_DIR.exists():
        print(f"[2/4] Indexing real AIBot codebase (.ui + .py) from {AIBOT_CODE_DIR}...")
        aibot_struct_stats = index_workspace_into_cartridge(
            workspace_dir=AIBOT_CODE_DIR,
            cartridge_dir=aibot_cart,
            encoder=encoder,
            include_ui=True,
            include_py=True,
            include_md=False,
            max_records=1500,
        )
        print(f"  aibot Tier-2B: {aibot_struct_stats}")
        smeta = json.loads((aibot_cart / "structural_items_meta.json").read_text(encoding="utf-8"))
        for sm in smeta:
            if sm["kind"] == "qt_ui_file" and sm.get("symbols"):
                # Pick a descriptive interactive widget objectName for live verification
                for sym in sm["symbols"]:
                    if any(k in sym.lower() for k in ("btn", "combo", "slider", "edit", "cbox", "spin")):
                        sample_ui_widget_name = sym
                        sample_ui_file = sm["rel_path"]
                        break
                if sample_ui_widget_name:
                    break
    else:
        print(f"[2/4] AIBot codebase dir not found at {AIBOT_CODE_DIR}; skipping AIBot Tier-2B.")

    # 3. Seed UNME starter cartridge + Master Registry + Promote 1 real reusable pattern to _global_patterns
    print("[3/4] Creating master registry and promoting reusable Qt threading patch to _global_patterns...")
    _seed_unme_starter_cartridge(unme_cart, encoder)
    hub = MultiProjectMemoryHub(REGISTRY_PATH, encoder=encoder)
    hub.register_project(
        project_id="aibot",
        cartridge_dir=aibot_cart,
        description="1-year real history (59 sessions, 279 decisions) + deterministic .ui/.py index of AIBot",
        aliases=["aibot", "aibot_real_history", "epictrafficbot"],
        linked_readonly=["_global_patterns"],
    )
    hub.register_project(
        project_id="qwen_memory_lab",
        cartridge_dir=qml_cart,
        description="Neural memory research lab: ADR-001, ADR-002, multi-arch adapters, 3-stage retriever",
        aliases=["qwen-memory-lab", "qml", "laboratorio de memoria"],
        linked_readonly=["_global_patterns"],
    )
    hub.register_project(
        project_id="unme",
        cartridge_dir=unme_cart,
        description="Main UNME memory project inheriting validated patterns from Qwen-Memory-Lab",
        aliases=["unme"],
        linked_readonly=["qwen_memory_lab", "_global_patterns"],
    )
    promoted = hub.promote_decision_to_global("aibot", "agent_threading_sync_fix")
    print(f"  Promoted pattern to _global_patterns: {promoted}")

    # 4. Live End-to-End OpenAI HTTP Proxy Verification on RTX 3090 (Paseo -> Proxy:8088 -> llama-server:8080)
    print("[4/4] Launching llama-server (Qwen3.8-27B) + MemoryProxyServer for live cross-project test...")
    model_gguf = MODEL_PROFILES["qwen38"]["gguf"]
    up_port = 8089
    proxy_port = 8088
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
        str(up_port),
        "--host",
        "127.0.0.1",
        "--no-webui",
        "--parallel",
        "1",
    ]
    log_fh = (RESULTS_DIR / "llama_server_proxy_verify.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(server_cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    handler_cls = create_proxy_handler(
        hub=hub,
        upstream_url=f"http://127.0.0.1:{up_port}",
        default_project="unme",
        verbose=True,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", proxy_port), handler_cls)
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    results_log: List[Dict[str, Any]] = []
    try:
        wait_for_server(f"http://127.0.0.1:{up_port}", timeout_sec=180.0)
        proxy_url = f"http://127.0.0.1:{proxy_port}/v1/chat/completions"

        test_cases = [
            {
                "name": "1_negative_control_unme",
                "model": "qwen38@unme",
                "prompt": "En redes, cual es la diferencia principal entre TCP y UDP?",
            },
            {
                "name": "2_linked_readonly_unme_to_qml",
                "model": "qwen38@unme",
                "prompt": "Segun ADR-002 de Qwen-Memory-Lab, cuales son las 3 etapas de la arquitectura de memoria adoptada para UNME y cuanto tarda la restauracion nativa de KV cache en Inkling, Gyro-Coder y Qwen3.8?",
            },
            {
                "name": "3_ondemand_cross_unme_mentions_aibot",
                "model": "qwen38@unme",
                "prompt": "Estoy trabajando en unme, pero revisa en aibot como resolvimos el deadlock de Qt en aiscripting_integration.py y si ese patron aplica aqui.",
            },
        ]
        if sample_ui_widget_name:
            test_cases.append(
                {
                    "name": "4_aibot_tier2b_exact_ui_objectname",
                    "model": "qwen38@aibot",
                    "prompt": f"En aibot, en que archivo .ui esta el elemento con objectName `{sample_ui_widget_name}`, que clase Qt es y que otros controles lo acompanan o a que se conecta?",
                }
            )

        for tc in test_cases:
            resp = _post_json(
                proxy_url,
                {
                    "model": tc["model"],
                    "temperature": 0.0,
                    "max_tokens": 360,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Responde en espanol claro y conciso usando exactamente la memoria proporcionada.",
                        },
                        {"role": "user", "content": "/no_think\n" + tc["prompt"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            ans = resp["choices"][0]["message"]["content"].strip()
            qml_meta = resp.get("qml_memory", {})
            usage = resp.get("usage", {})
            row = {
                "name": tc["name"],
                "model": tc["model"],
                "prompt": tc["prompt"],
                "qml_memory": qml_meta,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "answer": ans,
            }
            results_log.append(row)
            print(
                f"\n=== [{tc['name']}] model={tc['model']} ===\n"
                f"qml_memory: {qml_meta} | prompt_tokens={usage.get('prompt_tokens')}\n"
                f"answer:\n{ans[:500]}\n",
                flush=True,
            )
    finally:
        httpd.shutdown()
        httpd.server_close()
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_fh.close()

    out_report = RESULTS_DIR / "multi_project_proxy_verify.json"
    out_report.write_text(
        json.dumps(
            {
                "registry_path": str(REGISTRY_PATH),
                "qwen_memory_lab_structural": qml_stats,
                "aibot_structural": aibot_struct_stats,
                "sample_ui_widget_tested": {"objectName": sample_ui_widget_name, "file": sample_ui_file},
                "promoted_global": promoted,
                "live_proxy_tests": results_log,
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[Done] Live multi-project proxy verification saved to {out_report}")


if __name__ == "__main__":
    main()
