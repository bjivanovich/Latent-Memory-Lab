"""
Deterministic zero-parametric-leakage dataset generator for software engineering
project memory, counterfactual facts, hard distractors, and negative controls.

Design goals:
- 0% pretraining leakage: uses synthetic internal project names, ports, schema revisions,
  endpoints, architectural decisions, and counterfactual assignments unknown to any base LLM.
- Hard distractors: distractors come from the SAME project (different subsystem/key),
  forcing adapter cross-attention (W_q) to discriminate semantically rather than average.
- Split hygiene: train/val/test splits are partitioned strictly by project_id so no
  project leaks across splits.
- Bilingual coverage: English and Spanish samples aligned with multilingual-e5-base.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple
from training.datasets.schema import CalibrationSample


_PROJECT_PREFIXES = [
    "Orbis", "Kestrel", "Vektor", "Nimbos", "Strata", "Cinder", "Halcyon", "Aegis",
    "Solis", "Talon", "Boreal", "Zephyr", "Quasar", "Vanguard", "Lumen", "Tesseract",
    "Cobalt", "Helios", "Prism", "Arcturus", "Sable", "Meridian", "Onyx", "Polaris",
]

_PROJECT_SUFFIXES = [
    "Core", "Mesh", "Vault", "Pulse", "Grid", "Forge", "Engine", "Relay",
    "Sync", "Flow", "Nexus", "Bridge", "Index", "Store", "Gate", "Hub",
]

_SERVICES = [
    "auth-gateway", "billing-worker", "vector-indexer", "session-broker",
    "telemetry-sink", "cache-reaper", "artifact-proxy", "scheduler-daemon",
    "webhook-router", "policy-guard", "search-ranker", "snapshot-writer",
]

_DATABASES = [
    "PostgreSQL 16.4", "SQLite WAL 3.46", "ClickHouse 24.8", "DuckDB 1.1",
    "RocksDB 9.2", "LMDB 0.9.33", "Valkey 8.0", "ScyllaDB 6.1",
]

_OWNERS = [
    "Elena Vargas", "Marcus Chen", "Nadia Okafor", "Tomas Herrera",
    "Hana Sato", "David Lindqvist", "Sofia Morales", "Liam Novak",
    "Priya Nair", "Mateo Silva", "Claire Beaumont", "Kenji Watanabe",
]

_AUTH_MODES = [
    "mTLS with Ed25519 leaf certs", "JWT RS256 with 15m TTL",
    "HMAC-SHA256 signed headers", "Opaque session tokens in Valkey",
    "SPIFFE workload identities", "Hardware-backed FIDO2 assertions",
]

_ERROR_FIXES = [
    ("ERR_WAL_LOCK_409", "set busy_timeout=5000ms and serialize compaction via advisory lock"),
    ("ERR_GRPC_FRAME_812", "raise max_receive_message_length to 64MB on internal ingress"),
    ("ERR_CACHE_STAMPEDE_207", "enable singleflight coalescing with 300ms jittered TTL"),
    ("ERR_TLS_RENEG_519", "pin TLS 1.3 cipher suite and disable session ticket reuse"),
    ("ERR_OOM_KV_903", "cap batch prefill tokens at 2048 and enable paged KV quantization"),
    ("ERR_DEADLOCK_TX_314", "enforce ascending shard_id lock ordering before batch upsert"),
]

_GENERAL_NO_MEMORY_QUESTIONS_EN = [
    ("What is the time complexity of binary search on a sorted array?", "O(log n)"),
    ("What HTTP status code indicates a resource was not found?", "404"),
    ("In Python, which keyword defines an anonymous inline function?", "lambda"),
    ("What data structure operates in First-In, First-Out (FIFO) order?", "A queue"),
    ("What does TCP stand for in computer networking?", "Transmission Control Protocol"),
    ("In Git, which command creates and switches to a new branch?", "git switch -c or git checkout -b"),
]

_GENERAL_NO_MEMORY_QUESTIONS_ES = [
    ("Cual es la complejidad temporal de la busqueda binaria en un arreglo ordenado?", "O(log n)"),
    ("Que codigo de estado HTTP indica que un recurso no fue encontrado?", "404"),
    ("En Python, que palabra clave define una funcion anonima en linea?", "lambda"),
    ("Que estructura de datos funciona en orden FIFO (primero en entrar, primero en salir)?", "Una cola"),
    ("Que significa SQL en bases de datos relacionales?", "Structured Query Language"),
    ("En Git, que comando muestra el historial de commits de la rama actual?", "git log"),
]

_COUNTERFACTUAL_TEMPLATES = [
    (
        "In the internal {project} specification, the default gravity constant used by the physics simulator is overridden to {val} m/s^2.",
        "According to the {project} specification, what gravity constant does the physics simulator use?",
        "{val} m/s^2",
    ),
    (
        "For {project} compliance testing, the fiscal year starts on {month} 1 instead of January 1.",
        "When does the fiscal year start for {project} compliance testing?",
        "{month} 1",
    ),
    (
        "In the {project} synthetic benchmark, the boiling point calibration threshold is fixed at {temp} C.",
        "What is the boiling point calibration threshold in the {project} synthetic benchmark?",
        "{temp} C",
    ),
    (
        "The {project} routing protocol defines a standard byte as {bits} bits for packed telemetry frames.",
        "How many bits are in a standard byte under the {project} packed telemetry protocol?",
        "{bits} bits",
    ),
]

_MONTHS = ["April", "July", "October", "March", "September", "May"]


def _build_project_fact_bundle(rng: random.Random, project: str, lang: str) -> List[Tuple[str, str, str]]:
    """
    Builds a set of mutually distinct atomic facts for one synthetic project:
    returns list of (fact_text, query_text, expected_answer).
    """
    svc_a, svc_b = rng.sample(_SERVICES, 2)
    port_a = rng.randint(7100, 9899)
    port_b = rng.randint(7100, 9899)
    while port_b == port_a:
        port_b = rng.randint(7100, 9899)

    db = rng.choice(_DATABASES)
    owner = rng.choice(_OWNERS)
    auth = rng.choice(_AUTH_MODES)
    err_code, err_fix = rng.choice(_ERROR_FIXES)
    schema_ver = f"v{rng.randint(2, 9)}.{rng.randint(0, 14)}.{rng.randint(0, 9)}"
    retention_days = rng.choice([7, 14, 30, 45, 90, 180])
    batch_limit = rng.choice([64, 128, 256, 512, 1024])

    if lang == "es":
        return [
            (
                f"En el proyecto {project}, el servicio {svc_a} escucha exclusivamente en el puerto TCP {port_a}.",
                f"En que puerto TCP escucha el servicio {svc_a} del proyecto {project}?",
                str(port_a),
            ),
            (
                f"En el proyecto {project}, el servicio {svc_b} usa el puerto interno {port_b} para replicacion.",
                f"Que puerto interno utiliza {svc_b} en el proyecto {project} para replicacion?",
                str(port_b),
            ),
            (
                f"La base de datos principal aprobada para {project} es {db} con esquema {schema_ver}.",
                f"Que base de datos y version de esquema usa el proyecto {project}?",
                f"{db} ({schema_ver})",
            ),
            (
                f"La persona responsable de aprobar despliegues a produccion en {project} es {owner}.",
                f"Quien aprueba los despliegues a produccion en el proyecto {project}?",
                owner,
            ),
            (
                f"El mecanismo de autenticacion obligatorio entre microservicios de {project} es {auth}.",
                f"Que mecanismo de autenticacion usan los microservicios de {project}?",
                auth,
            ),
            (
                f"En {project}, el incidente {err_code} se resolvio aplicando: {err_fix}.",
                f"Como se resolvio el error {err_code} en el proyecto {project}?",
                err_fix,
            ),
            (
                f"La politica de retencion de logs de auditoria en {project} es de {retention_days} dias con lotes de {batch_limit}.",
                f"Cuantos dias se retienen los logs de auditoria en {project}?",
                f"{retention_days} dias",
            ),
        ]

    return [
        (
            f"In project {project}, service {svc_a} listens exclusively on TCP port {port_a}.",
            f"Which TCP port does {svc_a} listen on in project {project}?",
            str(port_a),
        ),
        (
            f"In project {project}, service {svc_b} binds to internal port {port_b} for replication.",
            f"What internal replication port does {svc_b} use in project {project}?",
            str(port_b),
        ),
        (
            f"The approved primary datastore for {project} is {db} pinned to schema {schema_ver}.",
            f"Which primary datastore and schema version does project {project} use?",
            f"{db} ({schema_ver})",
        ),
        (
            f"Production release sign-off for {project} is owned by {owner}.",
            f"Who owns production release sign-off for project {project}?",
            owner,
        ),
        (
            f"Service-to-service authentication in {project} requires {auth}.",
            f"What authentication mechanism is required between services in {project}?",
            auth,
        ),
        (
            f"In {project}, incident {err_code} was resolved by: {err_fix}.",
            f"How was incident {err_code} resolved in project {project}?",
            err_fix,
        ),
        (
            f"Audit log retention in {project} is {retention_days} days with flush batch size {batch_limit}.",
            f"What is the audit log retention period for project {project}?",
            f"{retention_days} days",
        ),
    ]


def generate_project_memory_dataset(
    num_projects: int = 120,
    seed: int = 42,
    spanish_ratio: float = 0.30,
    negative_control_ratio: float = 0.12,
    counterfactual_per_project: int = 1,
    num_distractors: int = 4,
) -> List[CalibrationSample]:
    """
    Generates a deterministic dataset of project-memory, counterfactual, and negative-control
    calibration samples partitioned strictly by project_id into train (80%), val (10%), test (10%).
    """
    rng = random.Random(seed)
    samples: List[CalibrationSample] = []

    # Build unique synthetic project identifiers
    project_names: List[str] = []
    idx = 0
    while len(project_names) < num_projects:
        prefix = _PROJECT_PREFIXES[idx % len(_PROJECT_PREFIXES)]
        suffix = _PROJECT_SUFFIXES[(idx // len(_PROJECT_PREFIXES)) % len(_PROJECT_SUFFIXES)]
        cycle = idx // (len(_PROJECT_PREFIXES) * len(_PROJECT_SUFFIXES))
        name = f"{prefix}-{suffix}" if cycle == 0 else f"{prefix}-{suffix}-{cycle + 1}"
        project_names.append(name)
        idx += 1

    rng.shuffle(project_names)
    n_train = max(1, int(num_projects * 0.80))
    n_val = max(1, int(num_projects * 0.10))

    sample_counter = 0
    for p_idx, project in enumerate(project_names):
        if p_idx < n_train:
            split = "train"
        elif p_idx < n_train + n_val:
            split = "val"
        else:
            split = "test"

        lang = "es" if rng.random() < spanish_ratio else "en"
        bundle = _build_project_fact_bundle(rng, project, lang)
        all_facts = [item[0] for item in bundle]

        # 1. Project memory samples (each fact tested with hard distractors from the SAME project)
        for fact_idx, (fact, query, answer) in enumerate(bundle):
            distractors = [f for j, f in enumerate(all_facts) if j != fact_idx]
            rng.shuffle(distractors)
            samples.append(
                CalibrationSample(
                    sample_id=f"proj_{sample_counter:06d}",
                    source="project_memory",
                    split=split,
                    language=lang,
                    project_id=project,
                    memory_facts=[fact],
                    distractor_facts=distractors[:num_distractors],
                    query=query,
                    expected_answer=answer,
                    is_negative_control=False,
                    metadata={"fact_slot": fact_idx},
                )
            )
            sample_counter += 1

        # 2. Counterfactual samples (explicitly override common priors to guarantee zero leakage)
        for cf_i in range(counterfactual_per_project):
            tmpl_fact, tmpl_q, tmpl_a = _COUNTERFACTUAL_TEMPLATES[
                (p_idx + cf_i) % len(_COUNTERFACTUAL_TEMPLATES)
            ]
            fmt_kwargs: Dict[str, object] = {
                "project": project,
                "val": round(rng.uniform(3.2, 24.8), 2),
                "month": rng.choice(_MONTHS),
                "temp": rng.randint(62, 148),
                "bits": rng.choice([7, 9, 10, 12, 16]),
            }
            cf_fact = tmpl_fact.format(**fmt_kwargs)
            cf_query = tmpl_q.format(**fmt_kwargs)
            cf_answer = tmpl_a.format(**fmt_kwargs)
            distractors = list(all_facts)
            rng.shuffle(distractors)

            samples.append(
                CalibrationSample(
                    sample_id=f"cf_{sample_counter:06d}",
                    source="counterfactual",
                    split=split,
                    language="en",
                    project_id=project,
                    memory_facts=[cf_fact],
                    distractor_facts=distractors[:num_distractors],
                    query=cf_query,
                    expected_answer=cf_answer,
                    is_negative_control=False,
                    metadata={"counterfactual": True},
                )
            )
            sample_counter += 1

        # 3. Negative controls: irrelevant project memories in VRAM buffer + general question
        if rng.random() < negative_control_ratio * len(bundle):
            q_pool = (
                _GENERAL_NO_MEMORY_QUESTIONS_ES
                if lang == "es"
                else _GENERAL_NO_MEMORY_QUESTIONS_EN
            )
            neg_q, neg_a = rng.choice(q_pool)
            distractors = list(all_facts)
            rng.shuffle(distractors)
            samples.append(
                CalibrationSample(
                    sample_id=f"neg_{sample_counter:06d}",
                    source="negative_control",
                    split=split,
                    language=lang,
                    project_id=project,
                    memory_facts=[],
                    distractor_facts=distractors[: num_distractors + 1],
                    query=neg_q,
                    expected_answer=neg_a,
                    is_negative_control=True,
                    metadata={"target_delta": "zero"},
                )
            )
            sample_counter += 1

    return samples
