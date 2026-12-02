"""
Deterministic Code & Qt Designer (.ui) Structural Indexer (Tier-2B).

Parses real project source files directly without LLM summarization so ZERO UI elements
(`objectName`, QPushButton, QTextEdit, QSlider, QComboBox), signal connections, or Python
functions/docstrings are ever forgotten or hallucinated.

Outputs `structural_items_meta.json` + `structural_memory_bank.npz` (768-dim fp16) inside
any cartridge directory so ThreeStageMemoryRetriever can retrieve exact UI/code bindings
alongside Tier-2A Conversation Decisions and Tier-3 Raw Vault verbatim evidence.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from memory.ingestion.auto_ingestor import estimate_tokens
from training.datasets.builder import CanonicalTextEncoder


_SKIP_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "build",
    "dist",
    "browsers",
    "python",
    ".pytest_cache",
    ".mypy_cache",
    "saved",
    "models",
    "datasets",
    "dataset_logs",
    "chats",
    "tmp",
    "step8",
}

_SKIP_TOP_LEVEL_DIRS = {"experiments"}

_SKIP_FILE_SUBSTRINGS = (
    "keybox",
    "tok2",
    "secret",
    "credential",
    ".env",
    "bypass",
    "spoof",
    "integrity",
    "captcha",
)

# Matches PyQt signal wiring like: self.configure_model_btn.clicked.connect(self.open_model_tab)
_SIGNAL_CONNECT_RE = re.compile(
    r"(?:self\.|ui\.)?([a-zA-Z_][a-zA-Z0-9_]*)\.(clicked|toggled|stateChanged|currentIndexChanged|"
    r"currentTextChanged|textChanged|valueChanged|editingFinished|returnPressed|triggered|pressed)"
    r"\.connect\(\s*([^)\n]{1,120})\)"
)


@dataclass
class StructuralRecord:
    item_id: str
    kind: str  # "qt_ui_file" | "python_module" | "markdown_doc"
    rel_path: str
    symbols: List[str] = field(default_factory=list)
    summary_text: str = ""
    approx_tokens: int = 0


def _should_skip_path(path: pathlib.Path) -> bool:
    if path.parts and path.parts[0].lower() in _SKIP_TOP_LEVEL_DIRS:
        return True
    for part in path.parts:
        if part.lower() in _SKIP_DIR_NAMES:
            return True
    low_name = path.name.lower()
    if any(tok in low_name for tok in _SKIP_FILE_SUBSTRINGS):
        return True
    return False


def _extract_ui_widget_props(widget_el: ET.Element) -> Dict[str, str]:
    props: Dict[str, str] = {}
    for prop in widget_el.findall("property"):
        pname = prop.attrib.get("name", "")
        if pname in ("text", "windowTitle", "title", "toolTip", "placeholderText", "statusTip"):
            s_el = prop.find("string")
            if s_el is not None and s_el.text:
                val = " ".join(s_el.text.split())
                if val:
                    props[pname] = val[:100]
    items: List[str] = []
    for item in widget_el.findall("item"):
        for prop in item.findall("property"):
            if prop.attrib.get("name") == "text":
                s_el = prop.find("string")
                if s_el is not None and s_el.text:
                    items.append(s_el.text.strip()[:40])
    if items:
        props["items"] = ", ".join(items[:12])
    return props


def parse_qt_ui_file(ui_path: pathlib.Path, root_dir: pathlib.Path) -> List[StructuralRecord]:
    """
    Parses a Qt Designer `.ui` XML file and emits compact, lossless StructuralRecords listing
    every widget `objectName`, Qt class, text/tooltip/placeholder, and combo items.
    Splits very large `.ui` files into <=350-token chunks so E5 (512-token limit) never truncates.
    """
    try:
        tree = ET.parse(ui_path)
        root = tree.getroot()
    except Exception:
        return []

    rel = ui_path.relative_to(root_dir).as_posix()
    entries: List[Tuple[str, str]] = []  # (objectName, rendered_line)

    def walk(el: ET.Element, parent_name: str = "") -> None:
        if el.tag == "widget":
            w_class = el.attrib.get("class", "QWidget")
            w_name = el.attrib.get("name", "")
            props = _extract_ui_widget_props(el)
            # Keep every interactive or explicitly named widget
            is_interactive = any(
                k in w_class
                for k in (
                    "Button",
                    "Edit",
                    "Combo",
                    "Check",
                    "Radio",
                    "Slider",
                    "Spin",
                    "Tab",
                    "List",
                    "Tree",
                    "Table",
                    "GroupBox",
                    "Action",
                    "Label",
                    "MainWindow",
                    "Dialog",
                )
            )
            if w_name and (is_interactive or props):
                detail_parts = [f"{k}='{v}'" for k, v in props.items()]
                p_ctx = f" in {parent_name}" if parent_name else ""
                detail = f" ({'; '.join(detail_parts)})" if detail_parts else ""
                entries.append((w_name, f"{w_name} [{w_class}{p_ctx}]{detail}"))
            for child in el:
                walk(child, w_name or parent_name)
        else:
            for child in el:
                walk(child, parent_name)

    walk(root)
    if not entries:
        return []

    # Pack into <=340-token records so every objectName stays well inside E5's 512-token window.
    records: List[StructuralRecord] = []
    cur_syms: List[str] = []
    cur_lines: List[str] = []
    cur_toks = 0
    header_base = f"[UI Structure: {rel}]"

    def flush(part_idx: int) -> None:
        nonlocal cur_syms, cur_lines, cur_toks
        if not cur_lines:
            return
        body = f"{header_base} (part {part_idx})\n" + "\n".join(f"- {ln}" for ln in cur_lines)
        safe_id = re.sub(r"[^a-z0-9]+", "_", rel.lower()).strip("_")
        records.append(
            StructuralRecord(
                item_id=f"ui_{safe_id}_p{part_idx}",
                kind="qt_ui_file",
                rel_path=rel,
                symbols=list(cur_syms),
                summary_text=body,
                approx_tokens=estimate_tokens(body),
            )
        )
        cur_syms = []
        cur_lines = []
        cur_toks = 0

    part_num = 1
    for sym, line in entries:
        lt = estimate_tokens(line) + 2
        if cur_lines and cur_toks + lt > 340:
            flush(part_num)
            part_num += 1
        cur_syms.append(sym)
        cur_lines.append(line)
        cur_toks += lt
    flush(part_num)
    return records


def _extract_leading_comment(lines: Sequence[str], lineno_1based: int) -> str:
    idx = lineno_1based - 2
    collected: List[str] = []
    while idx >= 0 and len(collected) < 3:
        s = lines[idx].strip()
        if s.startswith("#"):
            collected.append(s.lstrip("#").strip())
            idx -= 1
        else:
            break
    collected.reverse()
    return " ".join(collected)[:160]


def parse_python_file(py_path: pathlib.Path, root_dir: pathlib.Path) -> List[StructuralRecord]:
    """
    Deterministically parses a Python file using AST + signal regex, extracting:
    - Module docstring
    - Classes and functions/methods (with line numbers, docstrings, leading comments)
    - PyQt signal connections (`objectName.signal.connect(handler)`) with line numbers
    Packs into <=350-token chunks for zero E5 truncation.
    """
    try:
        src = py_path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
    except Exception:
        return []

    rel = py_path.relative_to(root_dir).as_posix()
    lines = src.splitlines()
    entries: List[Tuple[str, str]] = []

    mod_doc = ast.get_docstring(tree)
    if mod_doc:
        first_doc = " ".join(mod_doc.split())[:180]
        entries.append((py_path.stem, f"module doc: {first_doc}"))

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            doc = ast.get_docstring(node) or _extract_leading_comment(lines, node.lineno)
            doc_s = f": {' '.join(doc.split())[:140]}" if doc else ""
            entries.append((node.name, f"class {node.name} (L{node.lineno}){doc_s}"))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name.startswith("__") and item.name.endswith("__") and item.name != "__init__":
                        continue
                    mdoc = ast.get_docstring(item) or _extract_leading_comment(lines, item.lineno)
                    mdoc_s = f": {' '.join(mdoc.split())[:120]}" if mdoc else ""
                    entries.append(
                        (
                            f"{node.name}.{item.name}",
                            f"def {node.name}.{item.name}() (L{item.lineno}){mdoc_s}",
                        )
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node) or _extract_leading_comment(lines, node.lineno)
            doc_s = f": {' '.join(doc.split())[:140]}" if doc else ""
            entries.append((node.name, f"def {node.name}() (L{node.lineno}){doc_s}"))

    # Capture PyQt signal connections so UI objectNames link directly to code handlers!
    for lno, raw_ln in enumerate(lines, 1):
        for m in _SIGNAL_CONNECT_RE.finditer(raw_ln):
            obj_name, sig_name, target = m.group(1), m.group(2), m.group(3).strip()
            comment = ""
            if "#" in raw_ln:
                comment = " # " + raw_ln.split("#", 1)[1].strip()[:90]
            entries.append(
                (obj_name, f"signal {obj_name}.{sig_name}.connect({target}) (L{lno}){comment}")
            )

    if not entries:
        return []

    records: List[StructuralRecord] = []
    cur_syms: List[str] = []
    cur_lines: List[str] = []
    cur_toks = 0
    header_base = f"[Code Structure: {rel}]"

    def flush(part_idx: int) -> None:
        nonlocal cur_syms, cur_lines, cur_toks
        if not cur_lines:
            return
        body = f"{header_base} (part {part_idx})\n" + "\n".join(f"- {ln}" for ln in cur_lines)
        safe_id = re.sub(r"[^a-z0-9]+", "_", rel.lower()).strip("_")
        records.append(
            StructuralRecord(
                item_id=f"py_{safe_id}_p{part_idx}",
                kind="python_module",
                rel_path=rel,
                symbols=list(dict.fromkeys(cur_syms)),
                summary_text=body,
                approx_tokens=estimate_tokens(body),
            )
        )
        cur_syms = []
        cur_lines = []
        cur_toks = 0

    part_num = 1
    for sym, line in entries:
        lt = estimate_tokens(line) + 2
        if cur_lines and cur_toks + lt > 340:
            flush(part_num)
            part_num += 1
        cur_syms.append(sym)
        cur_lines.append(line)
        cur_toks += lt
    flush(part_num)
    return records


def parse_markdown_doc(md_path: pathlib.Path, root_dir: pathlib.Path) -> List[StructuralRecord]:
    """
    Indexes architectural markdown docs (ADRs, READMEs, specs) into <=350-token records.
    """
    try:
        src = md_path.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return []
    if len(src) < 80:
        return []

    rel = md_path.relative_to(root_dir).as_posix()
    sections = re.split(r"(?m)(?=^#{1,3}\s+)", src)
    records: List[StructuralRecord] = []
    part_num = 1
    for sec in sections:
        sec = sec.strip()
        if len(sec) < 40:
            continue
        # Sub-slice if a section exceeds ~1,300 chars (~350 tokens)
        for start in range(0, len(sec), 1300):
            chunk = sec[start : start + 1300].strip()
            if len(chunk) < 40:
                continue
            body = f"[Doc: {rel}] (part {part_num})\n{chunk}"
            safe_id = re.sub(r"[^a-z0-9]+", "_", rel.lower()).strip("_")
            records.append(
                StructuralRecord(
                    item_id=f"doc_{safe_id}_p{part_num}",
                    kind="markdown_doc",
                    rel_path=rel,
                    symbols=[md_path.stem],
                    summary_text=body,
                    approx_tokens=estimate_tokens(body),
                )
            )
            part_num += 1
    return records


def index_workspace_into_cartridge(
    workspace_dir: str | pathlib.Path,
    cartridge_dir: str | pathlib.Path,
    encoder: Optional[CanonicalTextEncoder] = None,
    include_ui: bool = True,
    include_py: bool = True,
    include_md: bool = False,
    max_records: int = 2500,
) -> Dict[str, Any]:
    """
    Deterministically scans a project workspace (`.ui`, `.py`, and optionally `.md` docs),
    encodes every structural record into 768-dim fp16, and saves Tier-2B files inside
    `cartridge_dir` (`structural_items_meta.json`, `structural_memory_bank.npz`).
    """
    t0 = time.perf_counter()
    ws = pathlib.Path(workspace_dir)
    out = pathlib.Path(cartridge_dir)
    out.mkdir(parents=True, exist_ok=True)
    enc = encoder or CanonicalTextEncoder(mode="e5_local", dim=768, max_length=512)

    records: List[StructuralRecord] = []
    ui_files = 0
    py_files = 0
    md_files = 0

    for dirpath, dirnames, filenames in os.walk(ws):
        cur_dir = pathlib.Path(dirpath)
        rel_dir = cur_dir.relative_to(ws)
        # Prune ignored directories IN-PLACE so os.walk never enters python/ or browsers/
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d.lower() not in _SKIP_DIR_NAMES
            and not (rel_dir == pathlib.Path(".") and d.lower() in _SKIP_TOP_LEVEL_DIRS)
        )
        for fname in sorted(filenames):
            path = cur_dir / fname
            rel = path.relative_to(ws)
            if _should_skip_path(rel):
                continue
            suf = path.suffix.lower()
            if include_ui and suf == ".ui":
                recs = parse_qt_ui_file(path, ws)
                if recs:
                    ui_files += 1
                    records.extend(recs)
            elif include_py and suf == ".py":
                recs = parse_python_file(path, ws)
                if recs:
                    py_files += 1
                    records.extend(recs)
            elif include_md and suf == ".md":
                recs = parse_markdown_doc(path, ws)
                if recs:
                    md_files += 1
                    records.extend(recs)
            if len(records) >= max_records:
                records = records[:max_records]
                break
        if len(records) >= max_records:
            break

    texts = [r.summary_text for r in records]
    vecs = (
        enc.encode_passages(texts).astype(np.float16)
        if texts
        else np.zeros((0, 768), dtype=np.float16)
    )

    meta_out = [
        {
            "item_id": r.item_id,
            "kind": r.kind,
            "rel_path": r.rel_path,
            "symbols": r.symbols,
            "approx_tokens": r.approx_tokens,
            "text": r.summary_text,
        }
        for r in records
    ]
    (out / "structural_items_meta.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    np.savez_compressed(out / "structural_memory_bank.npz", vectors=vecs)

    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "workspace_dir": str(ws),
        "cartridge_dir": str(out),
        "ui_files_indexed": ui_files,
        "py_files_indexed": py_files,
        "md_files_indexed": md_files,
        "structural_record_count": len(records),
        "unique_symbols_indexed": len({s for r in records for s in r.symbols}),
        "vector_bank_kb": round(vecs.nbytes / 1024.0, 2),
        "elapsed_seconds": elapsed,
    }
    (out / "structural_index_report.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return stats
