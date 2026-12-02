"""
Antigravity Real Conversation History Ingestor (Chronological Multi-Session Project Builder).

Discovers all sessions belonging to a target project (e.g. `aibot`) inside
`C:/Users/<user>/.gemini/antigravity/brain/`, filters out terminal/log noise (~1.7 GB of
raw `.log` and `.txt` outputs and `.resolved.*` duplicates), extracts clean `.md` artifacts
and User/Assistant turns from `transcript.jsonl` in strict chronological order (oldest to
newest), and feeds the timeline into AutoMemoryIngestor using the local LLM on RTX 3090.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.hybrid_memory.long_doc_benchmark import (
    LLAMA_SERVER_EXE,
    MODEL_PROFILES,
    wait_for_server,
)
from memory.ingestion.auto_ingestor import (
    AutoMemoryIngestor,
    LocalOpenAIConsolidator,
    estimate_tokens,
)
from training.datasets.builder import CanonicalTextEncoder


DEFAULT_BRAIN_DIR = pathlib.Path.home() / ".gemini" / "antigravity" / "brain"

# Skip sensitive/secret filenames and binary/duplicate artifacts.
_SKIP_NAME_PATTERNS = (
    ".resolved",
    "keybox",
    "tok2",
    "secret",
    "credential",
    "password",
    ".env",
    "integrity_token",
)


@dataclass
class SessionDoc:
    conversation_id: str
    date_iso: str
    timestamp: float
    md_files: List[str]
    has_transcript: bool
    extracted_chars: int
    approx_tokens: int


def _should_skip_file(path: pathlib.Path) -> bool:
    low = path.name.lower()
    return any(pat in low for pat in _SKIP_NAME_PATTERNS)


def _extract_clean_transcript_turns(
    transcript_path: pathlib.Path,
    max_chars_per_session: int = 45000,
    max_turn_chars: int = 2500,
) -> str:
    """
    Extracts only human user messages and final assistant prose from a compact Antigravity
    transcript.jsonl, stripping raw tool outputs, stack traces, and binary blobs.
    """
    if not transcript_path.exists():
        return ""
    turns: List[str] = []
    used = 0
    try:
        with transcript_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                role = str(obj.get("role") or obj.get("type") or "").lower()
                if role not in ("user", "assistant", "model"):
                    continue
                # Extract text field robustly across transcript schemas
                text = ""
                if isinstance(obj.get("content"), str):
                    text = obj["content"]
                elif isinstance(obj.get("text"), str):
                    text = obj["text"]
                elif isinstance(obj.get("parts"), list):
                    text = "\n".join(
                        str(p.get("text", ""))
                        for p in obj["parts"]
                        if isinstance(p, dict) and p.get("text")
                    )
                text = re.sub(r"<SYSTEM_MESSAGE>.*?</SYSTEM_MESSAGE>", "", text, flags=re.DOTALL).strip()
                text = re.sub(r"<CONTEXT_SUMMARY>.*?</CONTEXT_SUMMARY>", "", text, flags=re.DOTALL).strip()
                if len(text) < 20:
                    continue
                if len(text) > max_turn_chars:
                    text = text[:max_turn_chars] + "... [truncated]"
                header = "### User" if role == "user" else "### Assistant"
                block = f"{header}\n{text}\n"
                if used + len(block) > max_chars_per_session:
                    break
                turns.append(block)
                used += len(block)
    except OSError:
        return ""
    return "\n".join(turns)


def build_chronological_project_corpus(
    brain_dir: pathlib.Path,
    project_keywords: Sequence[str],
    output_dir: pathlib.Path,
    include_transcripts: bool = True,
    max_transcript_chars_per_session: int = 35000,
    max_sessions: Optional[int] = None,
) -> Tuple[pathlib.Path, List[SessionDoc], Dict[str, Any]]:
    """
    Scans `brain_dir`, identifies all sessions matching `project_keywords`, sorts them
    oldest -> newest, and writes a clean chronological markdown corpus ready for ingestion.
    """
    kw_low = [k.strip().lower() for k in project_keywords if k.strip()]
    candidates: List[Tuple[float, pathlib.Path, List[pathlib.Path], Optional[pathlib.Path]]] = []

    for conv_dir in sorted(brain_dir.iterdir()):
        if not conv_dir.is_dir():
            continue
        mds = sorted(
            [
                f
                for f in conv_dir.glob("*.md")
                if f.is_file() and not _should_skip_file(f) and f.stat().st_size > 80
            ],
            key=lambda p: p.stat().st_mtime,
        )
        tr_path = conv_dir / ".system_generated" / "logs" / "transcript.jsonl"
        tr_file = tr_path if (include_transcripts and tr_path.exists()) else None

        matched = False
        for m in mds[:6]:
            head = m.read_text(encoding="utf-8", errors="ignore")[:16000].lower()
            if any(k in head for k in kw_low):
                matched = True
                break
        if not matched and tr_file is not None:
            head = tr_file.read_text(encoding="utf-8", errors="ignore")[:32000].lower()
            if any(k in head for k in kw_low):
                matched = True
        if not matched:
            continue

        mtimes = [f.stat().st_mtime for f in mds]
        if tr_file is not None:
            mtimes.append(tr_file.stat().st_mtime)
        ts = max(mtimes) if mtimes else conv_dir.stat().st_mtime
        candidates.append((ts, conv_dir, mds, tr_file))

    candidates.sort(key=lambda x: x[0])
    if max_sessions is not None and len(candidates) > max_sessions:
        candidates = candidates[-max_sessions:]

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_parts: List[str] = []
    manifest: List[SessionDoc] = []

    for ts, conv_dir, mds, tr_file in candidates:
        date_iso = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
        sec_parts: List[str] = [
            f"## Session [{date_iso}] ID={conv_dir.name}",
        ]
        used_mds: List[str] = []
        for m in mds:
            content = m.read_text(encoding="utf-8", errors="ignore").strip()
            if not content:
                continue
            used_mds.append(m.name)
            sec_parts.append(f"### Artifact: {m.name} ({date_iso})\n{content}\n")

        tr_text = ""
        if tr_file is not None:
            tr_text = _extract_clean_transcript_turns(
                tr_file, max_chars_per_session=max_transcript_chars_per_session
            )
            if tr_text:
                sec_parts.append(f"### Conversation Transcript ({date_iso})\n{tr_text}\n")

        sec_body = "\n".join(sec_parts)
        if len(sec_body) < 120:
            continue
        corpus_parts.append(sec_body)
        manifest.append(
            SessionDoc(
                conversation_id=conv_dir.name,
                date_iso=date_iso,
                timestamp=ts,
                md_files=used_mds,
                has_transcript=bool(tr_text),
                extracted_chars=len(sec_body),
                approx_tokens=estimate_tokens(sec_body),
            )
        )

    full_corpus = "\n\n---\n\n".join(corpus_parts) + "\n"
    corpus_path = output_dir / "project_chronological_corpus.md"
    corpus_path.write_text(full_corpus, encoding="utf-8")

    stats = {
        "brain_dir": str(brain_dir),
        "project_keywords": kw_low,
        "sessions_included": len(manifest),
        "date_range": [manifest[0].date_iso, manifest[-1].date_iso] if manifest else [],
        "total_md_files": sum(len(s.md_files) for s in manifest),
        "sessions_with_transcript": sum(1 for s in manifest if s.has_transcript),
        "corpus_chars": len(full_corpus),
        "corpus_approx_tokens": estimate_tokens(full_corpus),
        "corpus_path": str(corpus_path),
    }
    (output_dir / "session_manifest.json").write_text(
        json.dumps({"stats": stats, "sessions": [asdict(s) for s in manifest]}, indent=2, ensure_ascii=True)
        + "\n",
        encoding="utf-8",
    )
    return corpus_path, manifest, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Real Antigravity Project History")
    parser.add_argument("--brain-dir", type=str, default=str(DEFAULT_BRAIN_DIR))
    parser.add_argument(
        "--project-keywords",
        type=str,
        default="aibot,aiscripting,mcp_server,epictrafficbot",
    )
    parser.add_argument("--project-id", type=str, default="aibot_real_history")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "experiments/results/aibot_real_history"),
    )
    parser.add_argument("--no-transcripts", action="store_true")
    parser.add_argument("--max-sessions", type=int, default=None)
    parser.add_argument("--window-tokens", type=int, default=10000)
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--corpus-only", action="store_true")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.output_dir)
    keywords = [k.strip() for k in args.project_keywords.split(",") if k.strip()]

    corpus_path, _, stats = build_chronological_project_corpus(
        brain_dir=pathlib.Path(args.brain_dir),
        project_keywords=keywords,
        output_dir=out_dir,
        include_transcripts=not args.no_transcripts,
        max_sessions=args.max_sessions,
    )
    print(
        f"[Corpus] Built chronological corpus: {stats['sessions_included']} sessions "
        f"({stats['date_range'][0] if stats['date_range'] else 'N/A'} -> "
        f"{stats['date_range'][1] if stats['date_range'] else 'N/A'}) | "
        f"{stats['total_md_files']} .md files + {stats['sessions_with_transcript']} transcripts | "
        f"{stats['corpus_chars']/1024:.1f} KB (~{stats['corpus_approx_tokens']:,} approx tokens)"
    )
    if args.corpus_only:
        return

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
        print("[Ingest] llama-server healthy. Starting autonomous chronological ingestion...")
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
            encoder=CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512),
            consolidator=consolidator,
            window_token_budget=args.window_tokens,
            overlap_chunks=1,
            raw_chunk_tokens=450,
        )
        report, _, _, _ = ingestor.ingest_file(
            file_path=corpus_path,
            project_id=args.project_id,
            output_dir=out_dir,
            progress_cb=lambda m: print(m, flush=True),
        )
        print(
            f"\n[Done] Autonomous real-history cartridge built: "
            f"{report.active_decision_count} active decisions, {report.superseded_decision_count} superseded, "
            f"{report.topic_package_count} packages, {report.windows_failed} failed windows."
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_fh.close()


if __name__ == "__main__":
    main()
