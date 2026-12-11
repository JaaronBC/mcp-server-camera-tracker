"""Render the execution trace (captures/execution_trace.jsonl) as a readable activity log.

    python -m scripts.show_trace                     # last 10 minutes, as text
    python -m scripts.show_trace --minutes 2 --track 3
    python -m scripts.show_trace --hide detect_objects,dashboard_health_status
    python -m scripts.show_trace --markdown captures/trace_report.md

Each MCP call made by the orchestrator is shown with what happened inside the
server while it ran (skills loaded, LLM interpretations and decisions),
followed by events from the dashboard's own tracking agent.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.execution_trace import trace_path  # noqa: E402

LABELS = {
    "skill_loaded": "SKILL",
    "mcp_call": "MCP CALL",
    "mcp_tool": "TOOL RUN",
    "llm_interpretation": "LLM INTERPRETS",
    "llm_decision": "LLM DECIDES",
}


def load(path: Path) -> list[dict[str, Any]]:
    events = []
    if not path.is_file():
        return events
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and "kind" in event:
            events.append(event)
    return events


def clock(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S.%f")[:-3]


def short(value: Any, limit: int = 140) -> str:
    if isinstance(value, dict):
        text = ", ".join(f"{k}={short(v, 40)}" for k, v in value.items())
    elif isinstance(value, list):
        text = "[" + ", ".join(short(v, 40) for v in value) + "]"
    else:
        text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe(event: dict[str, Any]) -> list[str]:
    """One headline plus detail lines for an event."""
    kind = event["kind"]
    if kind == "skill_loaded":
        state = "applied" if event.get("applied") else "NOT applied"
        return [
            f"{event.get('agent')}: skill '{event.get('skill')}' {state}",
            f"why: {event.get('reason')}  ({event.get('skill_file')})",
        ]
    if kind in ("mcp_call", "mcp_tool"):
        args = event.get("arguments") or {}
        head = f"{event.get('tool')}({short(args, 90)})  {event.get('status')}  {event.get('duration_ms')} ms"
        lines = [head]
        if event.get("result") is not None:
            lines.append(f"result: {short(event['result'])}")
        if event.get("error"):
            lines.append(f"error: {event['error']}")
        return lines
    who = f"{event.get('agent')} [{event.get('model') or '?'}]"
    if event.get("source") and event.get("source") != "llm":
        who += f" ({event['source']})"
    lines = [who, f"read: {short(event.get('interpreted'))}"]
    if kind == "llm_interpretation":
        if event.get("conclusion") is not None:
            lines.append(f"concluded: {short(event['conclusion'])}")
        if event.get("tool_result") is not None:
            lines.append(f"tool result: {short(event['tool_result'])}")
    else:
        if event.get("decision") is not None:
            lines.append(f"decided: {short(event['decision'])}")
        if event.get("rationale") or event.get("reason"):
            lines.append(f"because: {short(event.get('rationale') or event.get('reason'))}")
    if event.get("next_step"):
        lines.append(f"next step: {short(event['next_step'])}")
    return lines


def build_entries(events: list[dict[str, Any]], hidden_tools: set[str]) -> list[tuple[float, dict, list[dict]]]:
    """Top-level entries (start time, event, nested events). Server-side events
    carrying a client call id are nested under that client call."""
    calls = {e["call_id"]: e for e in events if e["kind"] == "mcp_call" and e.get("call_id")}
    nested: dict[str, list[dict]] = {call_id: [] for call_id in calls}
    entries = []
    for event in events:
        call_id = event.get("call_id")
        if event["kind"] != "mcp_call" and call_id in calls:
            if event["kind"] != "mcp_tool":  # server timing duplicates the client call
                nested[call_id].append(event)
            continue
        if event["kind"] in ("mcp_call", "mcp_tool") and event.get("tool") in hidden_tools:
            continue
        start = event["ts"] - (event.get("duration_ms") or 0) / 1000 if event["kind"] == "mcp_call" else event["ts"]
        entries.append((start, event, nested.get(call_id, []) if event["kind"] == "mcp_call" else []))
    entries.sort(key=lambda entry: entry[0])
    return entries


def render_text(entries, out) -> None:
    for start, event, children in entries:
        lines = describe(event)
        out.write(f"{clock(start)}  {event['process']:<12} {LABELS[event['kind']]:<15} {lines[0]}\n")
        for detail in lines[1:]:
            out.write(f"{'':<42}{detail}\n")
        for index, child in enumerate(children):
            branch = "└─" if index == len(children) - 1 else "├─"
            child_lines = describe(child)
            out.write(f"{'':<14}{child['process']:<12}  {branch} {LABELS[child['kind']]:<15} {child_lines[0]}\n")
            pad = "   " if index == len(children) - 1 else "│  "
            for detail in child_lines[1:]:
                out.write(f"{'':<28}{pad}{'':<16}{detail}\n")


def render_markdown(entries, events, out) -> None:
    out.write("# Execution trace\n\n")
    write_summary(events, out, markdown=True)
    out.write("\n## Timeline\n\n| Time | Process | Step | What happened |\n|---|---|---|---|\n")
    for start, event, children in entries:
        out.write(row(start, event, ""))
        for child in children:
            out.write(row(child["ts"], child, "↳ "))


def row(ts: float, event: dict, prefix: str) -> str:
    text = "<br>".join(line.replace("|", "\\|") for line in describe(event))
    return f"| {clock(ts)} | {event['process']} | {prefix}{LABELS[event['kind']]} | {text} |\n"


def write_summary(events: list[dict[str, Any]], out, markdown: bool = False) -> None:
    skills = {
        (e.get("agent"), e.get("skill"), bool(e.get("applied"))) for e in events if e["kind"] == "skill_loaded"
    }
    tools = Counter(e.get("tool") for e in events if e["kind"] == "mcp_call")
    interpretations = Counter(e.get("agent") for e in events if e["kind"] == "llm_interpretation")
    decisions = Counter(e.get("agent") for e in events if e["kind"] == "llm_decision")
    bullet = "- " if markdown else "  "
    out.write(("## Summary\n\n" if markdown else "SUMMARY\n"))
    out.write(f"{bullet}Skills: " + (", ".join(
        f"{agent} → {skill} ({'applied' if applied else 'not applied'})" for agent, skill, applied in sorted(skills, key=str)
    ) or "none recorded") + "\n")
    out.write(f"{bullet}MCP tools called: " + (", ".join(f"{t} ×{n}" for t, n in tools.most_common()) or "none") + "\n")
    out.write(f"{bullet}LLM interpretations: " + (", ".join(f"{a} ×{n}" for a, n in interpretations.items()) or "none") + "\n")
    out.write(f"{bullet}LLM decisions: " + (", ".join(f"{a} ×{n}" for a, n in decisions.items()) or "none") + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, default=None, help="trace file (default: EXECUTION_TRACE_PATH or captures/execution_trace.jsonl)")
    parser.add_argument("--minutes", type=float, default=10.0, help="only the last N minutes (0 = everything)")
    parser.add_argument("--track", help="only events for this track id (plus the calls around them)")
    parser.add_argument("--hide", default="", help="comma-separated tool names to leave out, e.g. detect_objects")
    parser.add_argument("--markdown", type=Path, help="also write a Markdown report to this path")
    args = parser.parse_args(argv)
    try:  # Windows consoles default to a code page without the tree characters.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    path = args.file or trace_path()
    events = load(path)
    if args.minutes > 0:
        cutoff = time.time() - args.minutes * 60
        events = [e for e in events if e["ts"] >= cutoff]
    if args.track:
        call_ids = {e.get("call_id") for e in events if str(e.get("track_id")) == args.track}
        events = [e for e in events if str(e.get("track_id")) == args.track or (e.get("call_id") in call_ids and e.get("call_id"))]
    if not events:
        print(f"No trace events in {path} for that filter. Run main.py first (EXECUTION_TRACE_ENABLED is on by default).")
        return

    hidden = {name.strip() for name in args.hide.split(",") if name.strip()}
    entries = build_entries(events, hidden)
    out = sys.stdout
    write_summary(events, out)
    out.write("\nTIMELINE\n")
    render_text(entries, out)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        with args.markdown.open("w", encoding="utf-8") as handle:
            render_markdown(entries, events, handle)
        print(f"\nMarkdown report written to {args.markdown}")


if __name__ == "__main__":
    main()
