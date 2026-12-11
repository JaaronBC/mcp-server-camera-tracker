"""Readable execution trace: which skills the agents used, which MCP tools were
called, and where an LLM interpreted a tool result or chose the next step.

Every process (main.py orchestrator, server.py MCP server, dashboard) appends
one JSON object per line to the same file, `captures/execution_trace.jsonl`
by default. `python -m scripts.show_trace` renders it as a timeline.

Event kinds:
  skill_loaded        an agent's system prompt was built (with or without a skill file)
  mcp_call            the orchestrator called an MCP tool (client side, with result summary)
  mcp_tool            the MCP server executed a tool (server side, links to the mcp_call)
  llm_interpretation  an LLM read a tool result / evidence and said what it means
  llm_decision        an LLM chose what happens next (assessment, action, tool request)

Settings: EXECUTION_TRACE_ENABLED (default on), EXECUTION_TRACE_PATH.
Writing never raises: tracing must not break the pipeline.
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from . import latency_instrumentation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACE_PATH = PROJECT_ROOT / "captures" / "execution_trace.jsonl"
# Client-side call id, sent to the server in the MCP request `_meta` so the
# server-side events can be linked to the call that caused them.
TRACE_META_KEY = "trace_call_id"
_MAX_TEXT = 300
_MAX_ITEMS = 8

_current_call_id: ContextVar[str | None] = ContextVar("execution_trace_call_id", default=None)
_current_tool: ContextVar[str | None] = ContextVar("execution_trace_tool", default=None)
_process_role: str | None = None
_logged_skills: set[tuple[str, str, bool]] = set()


def is_enabled() -> bool:
    value = os.getenv("EXECUTION_TRACE_ENABLED", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}


def trace_path() -> Path:
    configured = os.getenv("EXECUTION_TRACE_PATH", "").strip()
    return Path(configured).expanduser().resolve() if configured else DEFAULT_TRACE_PATH


def set_process_role(role: str) -> None:
    """Name this process in the trace (orchestrator, mcp_server, dashboard)."""
    global _process_role
    _process_role = role


def _role() -> str:
    if _process_role:
        return _process_role
    script = Path(sys.argv[0]).stem if sys.argv and sys.argv[0] else "python"
    return {"main": "orchestrator", "server": "mcp_server"}.get(script, script)


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def summarize(value: Any, depth: int = 0) -> Any:
    """Shorten a value for the trace: long strings cut, long lists trimmed, images dropped."""
    if isinstance(value, str):
        if value.startswith("data:image"):
            return "<image data>"
        return value if len(value) <= _MAX_TEXT else value[:_MAX_TEXT] + "…"
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if depth >= 3:
        return f"<{type(value).__name__}>"
    if isinstance(value, dict):
        items = list(value.items())
        out = {str(k): summarize(v, depth + 1) for k, v in items[:_MAX_ITEMS * 2]}
        if len(items) > _MAX_ITEMS * 2:
            out["…"] = f"{len(items) - _MAX_ITEMS * 2} more keys"
        return out
    if isinstance(value, (list, tuple, set)):
        values = list(value)
        out_list = [summarize(v, depth + 1) for v in values[:_MAX_ITEMS]]
        if len(values) > _MAX_ITEMS:
            out_list.append(f"… {len(values) - _MAX_ITEMS} more")
        return out_list
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return summarize(to_dict(), depth + 1)
        except Exception:
            pass
    return summarize(str(value), depth + 1)


def record(kind: str, **fields: Any) -> None:
    """Append one trace event. Never raises."""
    if not is_enabled():
        return
    try:
        context = latency_instrumentation.get_context()
        event: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "process": _role(),
            "pid": os.getpid(),
            "kind": kind,
        }
        for key in ("cycle_id", "track_id"):
            if context.get(key) is not None:
                event[key] = context[key]
        if _current_call_id.get() is not None:
            event["call_id"] = _current_call_id.get()
        if _current_tool.get() is not None:
            event["inside_tool"] = _current_tool.get()
        event.update({key: summarize(value) for key, value in fields.items() if value is not None})
        path = trace_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, default=str) + "\n"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
    except Exception:
        return


def record_skill(agent: str, *, skill_path: Path | None, enabled: bool, applied: bool, reason: str) -> None:
    """Log which skill an agent's prompt was built with (once per process per outcome)."""
    key = (agent, str(skill_path), applied)
    if key in _logged_skills:
        return
    _logged_skills.add(key)
    skill = skill_path.parent.name if skill_path is not None else None
    record(
        "skill_loaded",
        agent=agent,
        skill=skill,
        skill_file=(str(skill_path.relative_to(PROJECT_ROOT)) if skill_path and skill_path.is_relative_to(PROJECT_ROOT) else skill_path),
        enabled=enabled,
        applied=applied,
        reason=reason,
    )


def mcp_result_summary(result: Any) -> dict[str, Any]:
    """Status and a short preview of an MCP CallToolResult."""
    summary: dict[str, Any] = {"is_error": bool(getattr(result, "is_error", False))}
    preview = None
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            try:
                decoded = json.loads(text)
            except ValueError:
                preview = text
            else:
                preview = _key_fields(decoded) if isinstance(decoded, dict) else decoded
            break
    if preview is None and isinstance(getattr(result, "structured_content", None), dict):
        preview = _key_fields(result.structured_content)
    summary["preview"] = summarize(preview)
    return summary


def _key_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """The fields that say what a tool result means, if present; else the first few keys."""
    keys = (
        "available", "status", "error", "state", "verification_status", "cycle_id",
        "track_count", "success_count", "error_count", "detections", "dashboard_running",
        "valid", "ready", "running",
    )
    picked = {key: payload[key] for key in keys if key in payload}
    cycle = payload.get("cycle")
    if isinstance(cycle, dict):  # run_reasoning_cycle_and_log
        for key in ("evaluated_tracks", "success_count", "error_count"):
            if key in cycle:
                picked[key] = cycle[key]
    if "detections" in picked and isinstance(picked["detections"], list):
        picked["detections"] = f"{len(picked['detections'])} detections"
    if not picked:
        picked = dict(list(payload.items())[:5])
    return picked


def instrument_client_session(session: Any) -> Any:
    """Wrap `session.call_tool` so every MCP call from this process is traced."""
    original = session.call_tool
    if getattr(original, "_execution_traced", False):
        return session

    async def traced_call_tool(name: str, arguments: dict[str, Any] | None = None, *args: Any, **kwargs: Any) -> Any:
        call_id = new_id("call")
        meta = dict(kwargs.get("meta") or {})
        meta[TRACE_META_KEY] = call_id
        kwargs["meta"] = meta
        started = time.perf_counter()
        token = _current_call_id.set(call_id)
        try:
            result = await original(name, arguments, *args, **kwargs)
        except BaseException as error:
            record(
                "mcp_call",
                tool=name,
                arguments=arguments,
                status="exception",
                error=f"{type(error).__name__}: {error}",
                duration_ms=round((time.perf_counter() - started) * 1000, 1),
            )
            raise
        finally:
            _current_call_id.reset(token)
        summary = mcp_result_summary(result)
        record(
            "mcp_call",
            call_id=call_id,
            tool=name,
            arguments=arguments,
            status="error" if summary["is_error"] else "ok",
            result=summary["preview"],
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        return result

    traced_call_tool._execution_traced = True  # type: ignore[attr-defined]
    session.call_tool = traced_call_tool
    return session


class ServerToolScope:
    """Server side: marks events raised while a tool runs with the tool and caller's call id."""

    def __init__(self, name: str, arguments: dict[str, Any] | None, client_call_id: str | None) -> None:
        self.name = name
        self.arguments = arguments
        self.client_call_id = client_call_id
        self._tokens: tuple[Any, Any] | None = None
        self._started = 0.0

    def __enter__(self) -> "ServerToolScope":
        self._started = time.perf_counter()
        self._tokens = (_current_call_id.set(self.client_call_id), _current_tool.set(self.name))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        record(
            "mcp_tool",
            tool=self.name,
            arguments=self.arguments,
            status="exception" if exc is not None else "ok",
            error=(f"{exc_type.__name__}: {exc}" if exc is not None else None),
            duration_ms=round((time.perf_counter() - self._started) * 1000, 1),
        )
        if self._tokens is not None:
            _current_call_id.reset(self._tokens[0])
            _current_tool.reset(self._tokens[1])


def client_call_id_from_context(context: Any) -> str | None:
    """The orchestrator's call id from the request `_meta`, if the client sent one."""
    try:
        meta = context.request_context.meta
    except Exception:
        return None
    if isinstance(meta, dict):
        value = meta.get(TRACE_META_KEY)
    else:
        value = getattr(meta, TRACE_META_KEY, None)
        extra = getattr(meta, "model_extra", None)
        if value is None and isinstance(extra, dict):
            value = extra.get(TRACE_META_KEY)
    return value if isinstance(value, str) else None
