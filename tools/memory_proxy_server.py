"""
OpenAI-Compatible Multi-Project Memory Proxy Server for Paseo (pi-coding-agent) & llamAmpere-Ultra.

Sits transparently between ANY OpenAI-compatible client (Paseo, OpenCode, Cline, curl) and
`llama-server.exe` (llamAmpere-Ultra running Qwen3.8-27B, Inkling 2 Mini, or Gyro-Coder):

  [Paseo / Client] --(http://127.0.0.1:8088/v1)--> [Memory Proxy] --(http://127.0.0.1:8080/v1)--> [llama-server]

Features:
- Supports virtual model syntax:
    - `qwen38@unme`        -> primary `unme` (+ permanent `linked_readonly` like `qwen_memory_lab`)
    - `qwen38@unme+aibot`  -> primary `unme` + `aibot` mounted read-only
    - `qwen38@unme+all`    -> primary `unme` + all registered cartridges read-only
    - `qwen38@aibot`       -> primary `aibot` (strictly isolated)
- Supports BOTH streaming (`stream: true` SSE pass-through) and non-streaming responses.
- Injects 0 tokens on general queries (Dual Gate abstention), or ~1k-2k provenance-tagged tokens
  (`[PROYECTO ACTIVO]` + `[REFERENCIA SOLO-LECTURA]` + Tier-2B `.ui`/`.py` structure) when triggered.
- Exposes inspection, live auto-save, pre-compaction, and CRUD management endpoints:
    - GET  /health
    - GET  /v1/models
    - GET  /memory/projects
    - GET  /memory/inspect?project=<id>&topic=<t>&query=<q>&pinned_only=false&include_history=false
    - GET  /memory/buffer?project=<id>
    - POST /memory/search
    - POST /memory/flush
    - POST /memory/forget
    - POST /memory/pin
    - POST /memory/supersede
    - POST /memory/remember
    - POST /memory/promote
"""

from __future__ import annotations

import argparse
import http.client
import json
import pathlib
import re
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from memory.ingestion.live_session_writer import (
    LiveSessionWriter,
    format_tool_calls_summary,
)
from memory.ingestion.workspace_watcher import WorkspaceWatcher
from memory.retrieval.multi_project_router import (
    MultiProjectMemoryHub,
    parse_model_project_spec,
)
from memory.retrieval.native_gate_client import NativeQmlGateClient
from memory.retrieval.uncertainty_probe import (
    ResidualUncertaintyProbe,
    TokenEntropyMonitor,
)


def _strip_leading_think(text: str) -> str:
    return re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def _accumulate_sse_delta(
    line_bytes: bytes,
    content_parts: List[str],
    tool_calls_by_idx: Dict[int, Dict[str, Any]],
) -> None:
    line = line_bytes.decode("utf-8", errors="ignore").strip()
    if not line.startswith("data:"):
        return
    data_str = line[5:].strip()
    if not data_str or data_str == "[DONE]":
        return
    try:
        ev = json.loads(data_str)
        choices = ev.get("choices") or []
        if not choices:
            return
        delta = choices[0].get("delta") or {}
        piece = delta.get("content")
        if isinstance(piece, str) and piece:
            content_parts.append(piece)
        tcs = delta.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                idx = int(tc.get("index", 0))
                slot = tool_calls_by_idx.setdefault(idx, {"function": {"name": "", "arguments": ""}})
                fn = tc.get("function") or {}
                if isinstance(fn.get("name"), str) and fn["name"]:
                    slot["function"]["name"] += fn["name"]
                if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                    slot["function"]["arguments"] += fn["arguments"]
    except Exception:
        return


def _extract_sse_logprobs(line_bytes: bytes) -> List[Dict[str, Any]]:
    line = line_bytes.decode("utf-8", errors="ignore").strip()
    if not line.startswith("data:"):
        return []
    data_str = line[5:].strip()
    if not data_str or data_str == "[DONE]":
        return []
    try:
        ev = json.loads(data_str)
        choices = ev.get("choices") or []
        if not choices:
            return []
        lp = choices[0].get("logprobs") or {}
        content = lp.get("content")
        return content if isinstance(content, list) else []
    except Exception:
        return []


def _combine_assistant_reply(content_raw: str, tool_calls: Any) -> str:
    parts: List[str] = []
    c = _strip_leading_think(content_raw)
    if c:
        parts.append(c)
    tc_txt = format_tool_calls_summary(tool_calls)
    if tc_txt:
        parts.append(tc_txt)
    return "\n".join(parts).strip()


def apply_rolling_window(
    messages: List[Dict[str, Any]],
    keep_turns: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Trims a long OpenAI `messages` history to `[leading system] + [last `keep_turns` user turns]`
    strictly on complete `user` turn boundaries (never splitting an `assistant(tool_calls)` +
    `tool(result)` pair). When `keep_turns <= 0`, returns `(messages, [])` unchanged.
    """
    if keep_turns <= 0 or not isinstance(messages, list) or not messages:
        return messages, []

    leading_system: List[Dict[str, Any]] = []
    idx = 0
    while idx < len(messages) and str(messages[idx].get("role", "")).lower() == "system":
        leading_system.append(messages[idx])
        idx += 1

    turn_groups: List[List[Dict[str, Any]]] = []
    current_group: List[Dict[str, Any]] = []
    for msg in messages[idx:]:
        role = str(msg.get("role", "")).lower()
        if role == "user" and current_group:
            turn_groups.append(current_group)
            current_group = [msg]
        else:
            current_group.append(msg)
    if current_group:
        turn_groups.append(current_group)

    if len(turn_groups) <= keep_turns:
        return messages, []

    evicted_groups = turn_groups[:-keep_turns]
    kept_groups = turn_groups[-keep_turns:]
    evicted_msgs = [m for grp in evicted_groups for m in grp]
    kept_msgs = leading_system + [m for grp in kept_groups for m in grp]
    return kept_msgs, evicted_msgs


def _extract_last_user_text(messages: List[Dict[str, Any]]) -> Tuple[int, str]:
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if str(msg.get("role", "")).lower() != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            return idx, content
        if isinstance(content, list):
            parts = [
                str(p.get("text", ""))
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            return idx, "\n".join(parts)
    return -1, ""


def _inject_memory_into_messages(
    messages: List[Dict[str, Any]],
    user_idx: int,
    formatted_user_prompt: str,
) -> List[Dict[str, Any]]:
    updated = [dict(m) for m in messages]
    orig = updated[user_idx]
    if isinstance(orig.get("content"), str):
        orig["content"] = formatted_user_prompt
    elif isinstance(orig.get("content"), list):
        new_parts = []
        replaced = False
        for p in orig["content"]:
            if isinstance(p, dict) and p.get("type") == "text" and not replaced:
                np_copy = dict(p)
                np_copy["text"] = formatted_user_prompt
                new_parts.append(np_copy)
                replaced = True
            else:
                new_parts.append(p)
        if not replaced:
            new_parts.append({"type": "text", "text": formatted_user_prompt})
        orig["content"] = new_parts
    return updated


def create_proxy_handler(
    hub: MultiProjectMemoryHub,
    upstream_url: str,
    default_project: str,
    writer: Optional[LiveSessionWriter] = None,
    gate_client: Optional[NativeQmlGateClient] = None,
    watcher: Optional[WorkspaceWatcher] = None,
    active_counter: Optional[List[int]] = None,
    rolling_window: int = 0,
    adaptive_tier3_threshold: float = 0.0,
    adaptive_tier3_window: int = 12,
    adaptive_tier3_raw_k: int = 2,
    verbose: bool = True,
):
    parsed_up = urllib.parse.urlparse(upstream_url)
    up_host = parsed_up.hostname or "127.0.0.1"
    up_port = parsed_up.port or (443 if parsed_up.scheme == "https" else 80)
    use_https = parsed_up.scheme == "https"

    def _open_upstream(timeout: float = 300.0) -> http.client.HTTPConnection:
        if use_https:
            return http.client.HTTPSConnection(up_host, up_port, timeout=timeout)
        return http.client.HTTPConnection(up_host, up_port, timeout=timeout)

    compaction_lock = threading.Lock()
    last_msg_count: Dict[str, int] = {}
    inflight_lock = threading.Lock()
    inflight = active_counter if active_counter is not None else [0]

    class MemoryProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if verbose:
                sys.stderr.write(f"[MemoryProxy] {self.address_string()} - {format % args}\n")

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def _proxy_passthrough(self, method: str, body_bytes: Optional[bytes] = None) -> None:
            conn = _open_upstream()
            try:
                hdrs: Dict[str, str] = {}
                if body_bytes is not None:
                    hdrs["Content-Type"] = self.headers.get("Content-Type", "application/json")
                    hdrs["Content-Length"] = str(len(body_bytes))
                conn.request(method, self.path, body=body_bytes, headers=hdrs)
                up_resp = conn.getresponse()
                ctype = up_resp.getheader("Content-Type", "application/json")
                if "text/event-stream" in ctype.lower():
                    self.send_response(up_resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    while True:
                        chunk = up_resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = up_resp.read()
                    self.send_response(up_resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(data)
            except Exception as exc:
                self._send_json(502, {"error": f"Upstream llama-server error: {exc}"})
            finally:
                conn.close()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, Authorization, X-QML-Project, X-QML-Conversation, X-QML-Conversation-Scope",
            )
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed_req = urllib.parse.urlparse(self.path)
            path = parsed_req.path
            qs = urllib.parse.parse_qs(parsed_req.query)

            if path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "upstream": upstream_url,
                        "default_project": default_project,
                        "registered_projects": list(hub.entries.keys()),
                        "autosave_enabled": bool(writer and writer.enabled),
                        "native_qml_gate": bool(gate_client and gate_client.is_available),
                        "uncertainty_probe_loaded": bool(
                            gate_client and gate_client.uncertainty_probe is not None
                        ),
                        "adaptive_tier3_threshold": float(adaptive_tier3_threshold),
                        "adaptive_tier3_window": int(adaptive_tier3_window),
                        "rolling_window_turns": int(rolling_window),
                    },
                )
                return

            if path == "/memory/projects":
                self._send_json(200, {"projects": hub.list_projects()})
                return

            if path == "/memory/inspect":
                proj = qs.get("project", [default_project])[0].strip().lower()
                topic = qs.get("topic", [None])[0]
                query = qs.get("query", [None])[0]
                conv_id = qs.get("conversation_id", [None])[0]
                pinned_only = qs.get("pinned_only", ["false"])[0].lower() in ("1", "true", "yes")
                include_history = qs.get("include_history", ["false"])[0].lower() in ("1", "true", "yes")
                try:
                    info = hub.inspect_project(
                        project_id=proj,
                        topic=topic,
                        query=query,
                        conversation_id=conv_id,
                        pinned_only=pinned_only,
                        include_history=include_history,
                    )
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(200, info)
                return

            if path == "/memory/buffer":
                proj = qs.get("project", [None])[0]
                if writer is None:
                    self._send_json(200, {"enabled": False, "buffers": {}})
                else:
                    self._send_json(
                        200,
                        {
                            "enabled": writer.enabled,
                            "buffers": writer.buffer_summary(proj),
                        },
                    )
                return

            if path == "/memory/watcher":
                if watcher is None:
                    self._send_json(200, {"enabled": False, "watched": {}})
                else:
                    st = watcher.status()
                    st["enabled"] = True
                    self._send_json(200, st)
                return

            if path in ("/v1/models", "/models"):
                # Merge real upstream model aliases + virtual model@project entries for Paseo / OpenAI clients
                now = int(time.time())
                models: List[Dict[str, Any]] = []
                seen_ids: set[str] = set()
                try:
                    u_conn = _open_upstream(timeout=3.0)
                    try:
                        u_conn.request("GET", "/v1/models")
                        u_resp = u_conn.getresponse()
                        if u_resp.status == 200:
                            u_json = json.loads(u_resp.read().decode("utf-8"))
                            for item in u_json.get("data", []):
                                if isinstance(item, dict) and item.get("id"):
                                    models.append(item)
                                    seen_ids.add(str(item["id"]))
                    finally:
                        u_conn.close()
                except Exception:
                    pass

                for pid in sorted(hub.entries.keys()):
                    if hub.entries[pid].is_global:
                        continue
                    mid = f"local@{pid}"
                    if mid not in seen_ids:
                        models.append(
                            {
                                "id": mid,
                                "object": "model",
                                "created": now,
                                "owned_by": "qwen-memory-lab",
                            }
                        )
                        seen_ids.add(mid)
                all_id = f"local@{default_project}+all"
                if all_id not in seen_ids:
                    models.append(
                        {
                            "id": all_id,
                            "object": "model",
                            "created": now,
                            "owned_by": "qwen-memory-lab",
                        }
                    )
                self._send_json(200, {"object": "list", "data": models})
                return

            if path.startswith("/memory/"):
                self._send_json(404, {"error": f"Unknown GET endpoint: {self.path}"})
                return

            # Transparently proxy all other GET endpoints (/props, /slots, /metrics, /vmm/status, /qml/status, etc.)
            self._proxy_passthrough("GET")

        def do_POST(self) -> None:
            parsed_req = urllib.parse.urlparse(self.path)
            path = parsed_req.path
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"

            # Transparently forward non-memory / non-chat POST endpoints directly to upstream llama-server
            # (e.g. /tokenize, /detokenize, /slots/:id, /vmm/sleep, /v1/completions, /v1/embeddings, /qml/gate)
            if not path.startswith("/memory/") and not path.startswith("/v1/chat/completions") and not path.startswith("/chat/completions"):
                self._proxy_passthrough("POST", raw_body)
                return

            try:
                body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            # ---- Create / Register a Project or Conversation Cartridge ----
            if path == "/memory/projects":
                pid = str(body.get("project_id", "")).strip().lower()
                if not pid:
                    self._send_json(400, {"error": "Missing 'project_id'"})
                    return
                entry = hub.ensure_project(
                    project_id=pid,
                    description=str(body.get("description", "")),
                    linked_readonly=body.get("linked_readonly"),
                )
                self._send_json(
                    200,
                    {
                        "project_id": entry.project_id,
                        "cartridge_dir": entry.cartridge_dir,
                        "description": entry.description,
                        "linked_readonly": entry.linked_readonly,
                    },
                )
                return

            # ---- Direct Memory Inspection / Search Endpoint ----
            if path == "/memory/search":
                query = str(body.get("query", "")).strip()
                primary = str(body.get("project", default_project)).strip().lower()
                extra = body.get("extra_readonly", [])
                conv_id = str(body.get("conversation_id", "")).strip() or None
                conv_scope = str(body.get("conversation_scope", "all")).strip().lower()
                if not query:
                    self._send_json(400, {"error": "Missing 'query'"})
                    return
                res = hub.retrieve_for_turn(
                    query=query,
                    primary_project=primary,
                    extra_readonly=extra if isinstance(extra, list) else [],
                    conversation_id=conv_id,
                    conversation_scope=conv_scope,
                )
                self._send_json(
                    200,
                    {
                        "primary_project": res.primary_project,
                        "mounted_readonly": res.mounted_readonly,
                        "on_demand_mounted": res.on_demand_mounted,
                        "triggered": res.triggered,
                        "total_memory_tokens": res.total_memory_tokens,
                        "primary_atomic_ids": [x.item_id for x in res.primary_result.atomic_items]
                        if res.primary_result
                        else [],
                        "primary_structural_ids": [x.item_id for x in res.primary_result.structural_items]
                        if res.primary_result
                        else [],
                        "reference_hits": {
                            k: {
                                "atomic_ids": [x.item_id for x in v.atomic_items],
                                "structural_ids": [x.item_id for x in v.structural_items],
                            }
                            for k, v in res.reference_results.items()
                        },
                        "formatted_prompt": res.formatted_prompt,
                    },
                )
                return

            # ---- Pre-Compaction / Manual Flush Endpoint ----
            if path == "/memory/flush":
                if writer is None:
                    self._send_json(400, {"error": "Autosave writer is disabled"})
                    return
                proj = str(body.get("project", default_project)).strip().lower()
                sync = bool(body.get("sync", True))
                try:
                    info = writer.flush(project_id=proj, sync=sync)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(200, info)
                return

            # ---- Controlled Forgetting (Respects PINNED Protection) ----
            if path == "/memory/forget":
                proj = str(body.get("project", default_project)).strip().lower()
                dec_id = str(body.get("decision_id", "")).strip()
                reason = str(body.get("reason", "user_requested")).strip()
                force = bool(body.get("force", False))
                if not dec_id:
                    self._send_json(400, {"error": "Missing 'decision_id'"})
                    return
                try:
                    info = hub.forget_decision(
                        project_id=proj, decision_id=dec_id, reason=reason, force=force
                    )
                except PermissionError as exc:
                    self._send_json(403, {"error": str(exc)})
                    return
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(200, info)
                return

            # ---- Pin / Unpin Decision ----
            if path == "/memory/pin":
                proj = str(body.get("project", default_project)).strip().lower()
                dec_id = str(body.get("decision_id", "")).strip()
                pinned = bool(body.get("pinned", True))
                if not dec_id:
                    self._send_json(400, {"error": "Missing 'decision_id'"})
                    return
                try:
                    info = hub.pin_decision(project_id=proj, decision_id=dec_id, pinned=pinned)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(200, info)
                return

            # ---- Manual Supersede Decision ----
            if path == "/memory/supersede":
                proj = str(body.get("project", default_project)).strip().lower()
                old_id = str(body.get("old_decision_id", "")).strip()
                new_summary = str(body.get("new_summary", "")).strip()
                if not old_id or not new_summary:
                    self._send_json(400, {"error": "Missing 'old_decision_id' or 'new_summary'"})
                    return
                try:
                    info = hub.supersede_decision(
                        project_id=proj,
                        old_decision_id=old_id,
                        new_summary=new_summary,
                        new_decision_id=body.get("new_decision_id"),
                        topic=body.get("topic"),
                        rationale=str(body.get("rationale", "manual_supersede")),
                        files=body.get("files"),
                        force_pinned=bool(body.get("force_pinned", False)),
                    )
                except PermissionError as exc:
                    self._send_json(403, {"error": str(exc)})
                    return
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(200, info)
                return

            # ---- Manual Remember (Explicit Write) ----
            if path == "/memory/remember":
                proj = str(body.get("project", default_project)).strip().lower()
                topic = str(body.get("topic", "general")).strip()
                summary = str(body.get("summary", "")).strip()
                if not summary:
                    self._send_json(400, {"error": "Missing 'summary'"})
                    return
                try:
                    info = hub.remember_decision(
                        project_id=proj,
                        topic=topic,
                        summary=summary,
                        decision_id=body.get("decision_id"),
                        rationale=str(body.get("rationale", "")),
                        files=body.get("files"),
                        milestone_state=str(body.get("milestone_state", "ACTIVE")),
                        pinned=bool(body.get("pinned", False)),
                        conversation_id=body.get("conversation_id"),
                    )
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(200, info)
                return

            # ---- Register Workspace Path for Automatic Tier-2B File Watching ----
            if path == "/memory/watch":
                if watcher is None:
                    self._send_json(400, {"error": "Workspace watcher is disabled"})
                    return
                proj = str(body.get("project", default_project)).strip().lower()
                ws_dir = str(body.get("workspace_dir", "")).strip()
                if not ws_dir:
                    self._send_json(400, {"error": "Missing 'workspace_dir'"})
                    return
                watcher.watch(proj, ws_dir)
                reindexed = watcher.scan_once() if bool(body.get("scan_now", False)) else {}
                self._send_json(200, {"watcher": watcher.status(), "reindexed": reindexed})
                return

            # ---- Promote Reusable Decision to _global_patterns ----
            if path == "/memory/promote":
                src_proj = str(body.get("source_project", "")).strip()
                dec_id = str(body.get("decision_id", "")).strip()
                if not src_proj or not dec_id:
                    self._send_json(400, {"error": "Missing 'source_project' or 'decision_id'"})
                    return
                try:
                    info = hub.promote_decision_to_global(src_proj, dec_id)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(200, info)
                return

            # ---- OpenAI-Compatible /v1/chat/completions with Automatic Memory Injection + Auto-Save ----
            if path.startswith("/v1/chat/completions") or path.startswith("/chat/completions"):
                model_in = str(body.get("model", f"local@{default_project}"))
                header_proj = self.headers.get("X-QML-Project", "").strip()
                eff_default = header_proj or default_project
                base_model, primary_proj, extra_refs = parse_model_project_spec(
                    model_in, default_project=eff_default
                )

                # Auto-create isolated cartridge for `general` or ad-hoc `chat_<name>` scopes
                if primary_proj not in hub.entries and (
                    primary_proj == "general" or primary_proj.startswith("chat_")
                ):
                    hub.ensure_project(primary_proj)

                # Optional per-conversation tagging & scoping (header or body, stripped before upstream)
                conv_id = (
                    self.headers.get("X-QML-Conversation", "").strip()
                    or str(body.pop("conversation_id", "") or "").strip()
                )
                conv_scope = (
                    self.headers.get("X-QML-Conversation-Scope", "").strip().lower()
                    or str(body.pop("conversation_scope", "") or "").strip().lower()
                )
                if not conv_scope:
                    conv_scope = "boost" if conv_id else "all"

                messages = body.get("messages", [])
                raw_user_text = ""
                compaction_flushed = False
                backfilled_turns = 0
                evicted_count = 0
                if isinstance(messages, list):
                    cur_msgs = len(messages)
                    with compaction_lock:
                        prev_msgs = last_msg_count.get(primary_proj, 0)
                        last_msg_count[primary_proj] = cur_msgs
                    # Auto-detect harness compaction or new-chat reset: flush pending buffer automatically
                    if (
                        writer is not None
                        and writer.enabled
                        and prev_msgs >= 6
                        and cur_msgs <= max(3, prev_msgs // 2)
                    ):
                        buf_info = writer.buffer_summary(primary_proj).get(primary_proj, {})
                        if buf_info.get("buffered_turns", 0) > 0:
                            writer.flush(primary_proj, sync=False)
                            compaction_flushed = True
                            if verbose:
                                sys.stderr.write(
                                    f"[MemoryProxy] Compaction/reset detected on '{primary_proj}' "
                                    f"(messages {prev_msgs} -> {cur_msgs}): auto-flushing pending buffer\n"
                                )
                    # Auto-backfill any unseen prior turns from an already-started conversation
                    if writer is not None and writer.enabled and cur_msgs >= 3:
                        bf = writer.backfill_history(primary_proj, messages, conversation_id=conv_id)
                        backfilled_turns = int(bf.get("backfilled_turns", 0))
                        if backfilled_turns > 0 and verbose:
                            sys.stderr.write(
                                f"[MemoryProxy] Backfilled {backfilled_turns} unseen prior turn(s) "
                                f"from conversation history into '{primary_proj}'\n"
                            )
                    # Optional Rolling Window mode (--rolling-window K > 0):
                    # Keep [leading system] + [last K complete user turns]; evicted turns are
                    # already safely captured in LiveSessionWriter above.
                    if rolling_window > 0:
                        kept_msgs, evicted_msgs = apply_rolling_window(messages, rolling_window)
                        if evicted_msgs:
                            evicted_count = len(evicted_msgs)
                            messages = kept_msgs
                            body["messages"] = kept_msgs
                            if verbose:
                                sys.stderr.write(
                                    f"[MemoryProxy] RollingWindow({rolling_window}) on '{primary_proj}': "
                                    f"evicted {evicted_count} older msgs, forwarding {len(kept_msgs)} msgs\n"
                                )

                memory_meta: Dict[str, Any] = {
                    "primary_project": primary_proj,
                    "conversation_id": conv_id or None,
                    "conversation_scope": conv_scope,
                    "triggered": False,
                    "total_memory_tokens": 0,
                    "mounted_readonly": [],
                    "on_demand_mounted": [],
                    "compaction_auto_flushed": compaction_flushed,
                    "backfilled_turns": backfilled_turns,
                    "rolling_window_turns": int(rolling_window),
                    "rolling_window_evicted_messages": evicted_count,
                    "rolling_window_kept_messages": len(messages) if isinstance(messages, list) else 0,
                    "tier3_escalated": False,
                }
                orig_messages = messages
                u_idx = -1
                u_text = ""
                c_res = None
                can_escalate = False
                if isinstance(messages, list):
                    u_idx, u_text = _extract_last_user_text(messages)
                    raw_user_text = u_text
                    if u_idx >= 0 and u_text.strip():
                        t0 = time.perf_counter()
                        stage1_null_prob: Optional[float] = None
                        raw_native_null_prob: Optional[float] = None
                        unc_score: Optional[float] = None
                        unc_prob: Optional[float] = None
                        native_gate_ms = 0.0
                        native_gate_layer = -1
                        if gate_client is not None and gate_client.is_available:
                            p_ret = hub.get_retriever(primary_proj)
                            p_vecs = p_ret.atomic_vecs if p_ret is not None else None
                            probe = gate_client.probe_query(u_text, atomic_vecs=p_vecs)
                            if probe.available:
                                raw_native_null_prob = probe.null_prob
                                stage1_null_prob = (
                                    probe.effective_null_prob
                                    if probe.effective_null_prob is not None
                                    else probe.null_prob
                                )
                                unc_score = probe.uncertainty_score
                                unc_prob = probe.uncertainty_prob
                                native_gate_ms = round(probe.capture_ms, 2)
                                native_gate_layer = probe.query_layer
                        init_raw_k = 0 if adaptive_tier3_threshold > 0.0 else 1
                        c_res = hub.retrieve_for_turn(
                            query=u_text,
                            primary_project=primary_proj,
                            extra_readonly=extra_refs,
                            stage1_null_prob=stage1_null_prob,
                            top_k_primary_raw=init_raw_k,
                            conversation_id=conv_id or None,
                            conversation_scope=conv_scope,
                        )
                        ret_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        memory_meta = {
                            "primary_project": c_res.primary_project,
                            "conversation_id": conv_id or None,
                            "conversation_scope": conv_scope,
                            "triggered": c_res.triggered,
                            "total_memory_tokens": c_res.total_memory_tokens,
                            "mounted_readonly": c_res.mounted_readonly,
                            "on_demand_mounted": c_res.on_demand_mounted,
                            "retrieval_ms": ret_ms,
                            "native_gate_used": stage1_null_prob is not None,
                            "native_gate_null_prob": round(stage1_null_prob, 4)
                            if stage1_null_prob is not None
                            else None,
                            "native_gate_raw_null_prob": round(raw_native_null_prob, 4)
                            if raw_native_null_prob is not None
                            else None,
                            "uncertainty_score": unc_score,
                            "uncertainty_prob": unc_prob,
                            "native_gate_ms": native_gate_ms,
                            "native_gate_layer": native_gate_layer,
                            "reference_projects_hit": list(c_res.reference_results.keys()),
                            "compaction_auto_flushed": compaction_flushed,
                            "backfilled_turns": backfilled_turns,
                            "rolling_window_turns": int(rolling_window),
                            "rolling_window_evicted_messages": evicted_count,
                            "rolling_window_kept_messages": len(messages),
                            "tier3_escalated": False,
                        }
                        if c_res.triggered:
                            body["messages"] = _inject_memory_into_messages(
                                messages, u_idx, c_res.formatted_prompt
                            )
                            if adaptive_tier3_threshold > 0.0:
                                can_escalate = True
                        if verbose:
                            sys.stderr.write(
                                f"[MemoryProxy] proj={primary_proj} triggered={c_res.triggered} "
                                f"refs={list(c_res.reference_results.keys())} on_demand={c_res.on_demand_mounted} "
                                f"mem_tok={c_res.total_memory_tokens} ({ret_ms}ms)\n"
                            )

                body["model"] = base_model
                is_stream = bool(body.get("stream", False))
                esc_base_body = dict(body)
                if can_escalate:
                    body = dict(body)
                    body["logprobs"] = True
                    body["top_logprobs"] = max(int(body.get("top_logprobs") or 0), 20)
                fwd_bytes = json.dumps(body).encode("utf-8")

                def _build_escalated_bytes() -> bytes:
                    esc_res = hub.retrieve_for_turn(
                        query=u_text,
                        primary_project=primary_proj,
                        extra_readonly=extra_refs,
                        stage1_null_prob=0.0,
                        top_k_primary_raw=max(1, int(adaptive_tier3_raw_k)),
                        conversation_id=conv_id or None,
                        conversation_scope=conv_scope,
                    )
                    memory_meta["tier3_escalated"] = True
                    memory_meta["tier2a_memory_tokens"] = memory_meta["total_memory_tokens"]
                    memory_meta["total_memory_tokens"] = esc_res.total_memory_tokens
                    esc_body = dict(esc_base_body)
                    esc_body["messages"] = _inject_memory_into_messages(
                        orig_messages, u_idx, esc_res.formatted_prompt
                    )
                    if verbose:
                        sys.stderr.write(
                            f"[MemoryProxy] Adaptive Tier-3 Escalation on '{primary_proj}': "
                            f"H={memory_meta.get('tier2a_opening_entropy')} > {adaptive_tier3_threshold} "
                            f"(mem_tok {memory_meta['tier2a_memory_tokens']} -> {esc_res.total_memory_tokens})\n"
                        )
                    return json.dumps(esc_body).encode("utf-8")

                with inflight_lock:
                    inflight[0] += 1
                conn = _open_upstream()
                try:
                    conn.request(
                        "POST",
                        self.path,
                        body=fwd_bytes,
                        headers={
                            "Content-Type": "application/json",
                            "Content-Length": str(len(fwd_bytes)),
                        },
                    )
                    up_resp = conn.getresponse()

                    if is_stream:
                        buffered_chunks: List[bytes] = []
                        if can_escalate and up_resp.status == 200:
                            mon = TokenEntropyMonitor(
                                threshold=adaptive_tier3_threshold,
                                window_tokens=adaptive_tier3_window,
                            )
                            head_line_buf = b""
                            stream_eof = False
                            while not mon.window_complete:
                                chunk = (
                                    up_resp.read1(4096)
                                    if hasattr(up_resp, "read1")
                                    else up_resp.read(4096)
                                )
                                if not chunk:
                                    stream_eof = True
                                    break
                                buffered_chunks.append(chunk)
                                head_line_buf += chunk
                                while b"\n" in head_line_buf:
                                    line_b, head_line_buf = head_line_buf.split(b"\n", 1)
                                    lps = _extract_sse_logprobs(line_b)
                                    if lps:
                                        mon.feed_logprobs(lps)
                            if stream_eof and head_line_buf:
                                lps = _extract_sse_logprobs(head_line_buf)
                                if lps:
                                    mon.feed_logprobs(lps)
                            ev = mon.evaluate(final=stream_eof)
                            memory_meta["tier2a_opening_entropy"] = ev.mean_entropy
                            memory_meta["tier2a_peak_entropy"] = ev.max_entropy
                            memory_meta["tier2a_content_tokens_checked"] = ev.n_content_tokens
                            if ev.should_escalate:
                                conn.close()
                                buffered_chunks.clear()
                                esc_bytes = _build_escalated_bytes()
                                conn = _open_upstream()
                                conn.request(
                                    "POST",
                                    self.path,
                                    body=esc_bytes,
                                    headers={
                                        "Content-Type": "application/json",
                                        "Content-Length": str(len(esc_bytes)),
                                    },
                                )
                                up_resp = conn.getresponse()

                        self.send_response(up_resp.status)
                        self.send_header("Content-Type", up_resp.getheader("Content-Type", "text/event-stream"))
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("X-QML-Memory-Triggered", str(memory_meta["triggered"]).lower())
                        self.send_header("X-QML-Memory-Tokens", str(memory_meta["total_memory_tokens"]))
                        self.send_header("X-QML-Tier3-Escalated", str(memory_meta["tier3_escalated"]).lower())
                        self.end_headers()
                        sse_buf = b""
                        assistant_parts: List[str] = []
                        sse_tool_calls: Dict[int, Dict[str, Any]] = {}
                        for bchunk in buffered_chunks:
                            self.wfile.write(bchunk)
                            self.wfile.flush()
                            if writer is not None and up_resp.status == 200 and raw_user_text:
                                sse_buf += bchunk
                                while b"\n" in sse_buf:
                                    line_b, sse_buf = sse_buf.split(b"\n", 1)
                                    _accumulate_sse_delta(line_b, assistant_parts, sse_tool_calls)
                        while True:
                            chunk = up_resp.read(4096)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            if writer is not None and up_resp.status == 200 and raw_user_text:
                                sse_buf += chunk
                                while b"\n" in sse_buf:
                                    line_b, sse_buf = sse_buf.split(b"\n", 1)
                                    _accumulate_sse_delta(line_b, assistant_parts, sse_tool_calls)
                        if writer is not None and up_resp.status == 200 and raw_user_text:
                            if sse_buf:
                                _accumulate_sse_delta(sse_buf, assistant_parts, sse_tool_calls)
                            ordered_tcs = [sse_tool_calls[k] for k in sorted(sse_tool_calls)]
                            assistant_text = _combine_assistant_reply("".join(assistant_parts), ordered_tcs)
                            if assistant_text:
                                writer.record_turn(
                                    primary_proj, raw_user_text, assistant_text, conversation_id=conv_id
                                )
                    else:
                        resp_bytes = up_resp.read()
                        try:
                            resp_obj = json.loads(resp_bytes.decode("utf-8"))
                            if can_escalate and up_resp.status == 200 and isinstance(resp_obj, dict):
                                choices = resp_obj.get("choices") or []
                                lps = (
                                    (choices[0].get("logprobs") or {}).get("content") or []
                                    if choices
                                    else []
                                )
                                mon = TokenEntropyMonitor(
                                    threshold=adaptive_tier3_threshold,
                                    window_tokens=adaptive_tier3_window,
                                )
                                mon.feed_logprobs(lps)
                                ev = mon.evaluate(final=True)
                                memory_meta["tier2a_opening_entropy"] = ev.mean_entropy
                                memory_meta["tier2a_peak_entropy"] = ev.max_entropy
                                memory_meta["tier2a_content_tokens_checked"] = ev.n_content_tokens
                                if ev.should_escalate:
                                    conn.close()
                                    esc_bytes = _build_escalated_bytes()
                                    conn = _open_upstream()
                                    conn.request(
                                        "POST",
                                        self.path,
                                        body=esc_bytes,
                                        headers={
                                            "Content-Type": "application/json",
                                            "Content-Length": str(len(esc_bytes)),
                                        },
                                    )
                                    up_resp = conn.getresponse()
                                    resp_bytes = up_resp.read()
                                    resp_obj = json.loads(resp_bytes.decode("utf-8"))
                            if isinstance(resp_obj, dict):
                                if writer is not None and up_resp.status == 200 and raw_user_text:
                                    choices = resp_obj.get("choices") or []
                                    if choices:
                                        msg = choices[0].get("message") or {}
                                        a_clean = _combine_assistant_reply(
                                            str(msg.get("content") or ""),
                                            msg.get("tool_calls"),
                                        )
                                        if a_clean:
                                            memory_meta["autosave"] = writer.record_turn(
                                                primary_proj, raw_user_text, a_clean, conversation_id=conv_id
                                            )
                                resp_obj["qml_memory"] = memory_meta
                                resp_bytes = json.dumps(resp_obj).encode("utf-8")
                        except Exception:
                            pass
                        self.send_response(up_resp.status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(resp_bytes)))
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("X-QML-Memory-Triggered", str(memory_meta["triggered"]).lower())
                        self.send_header("X-QML-Memory-Tokens", str(memory_meta["total_memory_tokens"]))
                        self.send_header("X-QML-Tier3-Escalated", str(memory_meta["tier3_escalated"]).lower())
                        self.end_headers()
                        self.wfile.write(resp_bytes)
                except Exception as exc:
                    self._send_json(502, {"error": f"Upstream llama-server error: {exc}"})
                finally:
                    conn.close()
                    with inflight_lock:
                        inflight[0] = max(0, inflight[0] - 1)
                return

            self._send_json(404, {"error": f"Unknown POST endpoint: {self.path}"})

    return MemoryProxyHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-Compatible Multi-Project Memory Proxy")
    parser.add_argument(
        "--registry",
        type=str,
        default=str(REPO_ROOT / "experiments/results/cartridges_registry.json"),
    )
    parser.add_argument("--upstream", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--consolidator-url", type=str, default="")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--default-project", type=str, default="unme")
    parser.add_argument("--autosave-tokens", type=int, default=6000)
    parser.add_argument("--autosave-turns", type=int, default=8)
    parser.add_argument(
        "--rolling-window",
        type=int,
        default=0,
        help="Optional working-memory sliding window in user turns (0=disabled, send full history; e.g. 6=keep last 6 turns + long-term memory)",
    )
    parser.add_argument("--watch-interval", type=float, default=30.0)
    parser.add_argument("--disable-watcher", action="store_true")
    parser.add_argument("--disable-autosave", action="store_true")
    parser.add_argument("--disable-native-gate", action="store_true")
    parser.add_argument(
        "--uncertainty-probe",
        type=str,
        default="",
        help="Optional path to an ADR-003 ResidualUncertaintyProbe JSON file (768-dim q_hat probe)",
    )
    parser.add_argument(
        "--uncertainty-probe-weight",
        type=float,
        default=1.0,
        help="Weight in [0,1] for ResidualUncertaintyProbe vs native bank null_prob (default 1.0)",
    )
    parser.add_argument(
        "--adaptive-tier3-threshold",
        type=float,
        default=0.0,
        help="Optional ADR-003 opening-token entropy threshold for Tier-2A -> Tier-3 escalation (0=disabled, e.g. 0.50 for Qwen3.8)",
    )
    parser.add_argument(
        "--adaptive-tier3-window",
        type=int,
        default=12,
        help="Opening content tokens inspected before deciding Tier-3 escalation (default 12)",
    )
    args = parser.parse_args()

    hub = MultiProjectMemoryHub(args.registry)
    active_counter = [0]
    writer = LiveSessionWriter(
        hub=hub,
        upstream_url=args.upstream,
        consolidator_url=args.consolidator_url or None,
        flush_token_threshold=args.autosave_tokens,
        flush_turn_threshold=args.autosave_turns,
        enabled=not args.disable_autosave,
        is_upstream_busy=lambda: active_counter[0] > 0,
    )
    watcher = None if args.disable_watcher else WorkspaceWatcher(hub=hub, interval_sec=args.watch_interval, verbose=True)
    if watcher is not None:
        watcher.start()
    loaded_probe = (
        ResidualUncertaintyProbe.load(args.uncertainty_probe)
        if args.uncertainty_probe
        else None
    )
    gate_client = (
        None
        if args.disable_native_gate
        else NativeQmlGateClient(
            args.upstream,
            uncertainty_probe=loaded_probe,
            uncertainty_probe_weight=args.uncertainty_probe_weight,
        )
    )
    if gate_client is not None:
        gate_client.check_status()
    handler_cls = create_proxy_handler(
        hub=hub,
        upstream_url=args.upstream,
        default_project=args.default_project,
        writer=writer,
        gate_client=gate_client,
        watcher=watcher,
        active_counter=active_counter,
        rolling_window=max(0, int(args.rolling_window)),
        adaptive_tier3_threshold=max(0.0, float(args.adaptive_tier3_threshold)),
        adaptive_tier3_window=max(1, int(args.adaptive_tier3_window)),
        verbose=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    rw_label = f"ON (last {args.rolling_window} turns)" if args.rolling_window > 0 else "OFF (full history)"
    t3_label = (
        f"ON (H>{args.adaptive_tier3_threshold:.2f}, win={args.adaptive_tier3_window})"
        if args.adaptive_tier3_threshold > 0.0
        else "OFF (static)"
    )
    print(
        f"[MemoryProxy] Listening on http://{args.host}:{args.port} -> upstream {args.upstream}\n"
        f"[MemoryProxy] Default project: {args.default_project} | Registered: {list(hub.entries.keys())}\n"
        f"[MemoryProxy] Auto-save: {'ON' if writer.enabled else 'OFF'} "
        f"(every {args.autosave_turns} turns or {args.autosave_tokens} tokens, past-chat backfill ON) | "
        f"Rolling Window: {rw_label} | Adaptive Tier-3: {t3_label} | "
        f"Native C++ Gate: {'ON' if (gate_client and gate_client.is_available) else 'FALLBACK (Dual E5+Entity)'} "
        f"(Probe: {'ON' if loaded_probe is not None else 'OFF'}) | "
        f"Tier-2B Watcher: {'ON' if watcher is not None else 'OFF'}\n"
        f"[MemoryProxy] Paseo / OpenAI base URL: http://{args.host}:{args.port}/v1",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[MemoryProxy] Shutting down...", flush=True)
    finally:
        if watcher is not None:
            watcher.stop()
        if writer.enabled:
            pending = writer.flush_all(sync=True)
            if pending:
                print(f"[MemoryProxy] Final shutdown flush complete: {pending}", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
