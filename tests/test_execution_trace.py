from __future__ import annotations

import asyncio
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agents import execution_trace
from agents.reasoning.tools import _shared
from scripts import show_trace


class _TraceFileTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "trace.jsonl"
        self._env = patch.dict(os.environ, {"EXECUTION_TRACE_PATH": str(self.path), "EXECUTION_TRACE_ENABLED": "1"})
        self._env.start()
        execution_trace._logged_skills.clear()

    def tearDown(self) -> None:
        self._env.stop()
        self._tmp.cleanup()

    def events(self) -> list[dict]:
        if not self.path.is_file():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]


class TestRecording(_TraceFileTestCase):
    def test_event_is_written_with_kind_process_and_shortened_values(self) -> None:
        execution_trace.record("llm_decision", agent="a", rationale="x" * 1000, image="data:image/png;base64,AAAA")
        (event,) = self.events()
        self.assertEqual(event["kind"], "llm_decision")
        self.assertIn("process", event)
        self.assertLess(len(event["rationale"]), 400)
        self.assertEqual(event["image"], "<image data>")

    def test_disabled_trace_writes_nothing(self) -> None:
        with patch.dict(os.environ, {"EXECUTION_TRACE_ENABLED": "0"}):
            execution_trace.record("llm_decision", agent="a")
        self.assertEqual(self.events(), [])

    def test_skill_is_logged_once_per_outcome(self) -> None:
        skill = execution_trace.PROJECT_ROOT / "skills" / "independent-track-verification" / "runtime.md"
        for _ in range(3):
            execution_trace.record_skill("verifier", skill_path=skill, enabled=True, applied=True, reason="ok")
        execution_trace.record_skill("verifier", skill_path=skill, enabled=False, applied=False, reason="off")
        events = self.events()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["skill"], "independent-track-verification")


class TestMcpLinking(_TraceFileTestCase):
    def test_client_call_is_traced_and_its_id_reaches_the_server(self) -> None:
        seen_meta = {}

        class _Session:
            async def call_tool(self, name, arguments=None, **kwargs):
                seen_meta.update(kwargs.get("meta") or {})
                # What the server does while running the tool:
                context = SimpleNamespace(request_context=SimpleNamespace(meta=kwargs.get("meta")))
                call_id = execution_trace.client_call_id_from_context(context)
                with execution_trace.ServerToolScope(name, arguments, call_id):
                    execution_trace.record("llm_decision", agent="reasoning_agent", next_step="none")
                text = json.dumps({"available": True, "detections": [1, 2, 3]})
                return SimpleNamespace(content=[SimpleNamespace(text=text)], is_error=False)

        session = execution_trace.instrument_client_session(_Session())
        asyncio.run(session.call_tool("detect_objects", {"address": ["127.0.0.1", 5005]}))

        by_kind = {event["kind"]: event for event in self.events()}
        call_id = seen_meta[execution_trace.TRACE_META_KEY]
        self.assertEqual(by_kind["mcp_call"]["call_id"], call_id)
        self.assertEqual(by_kind["mcp_call"]["result"], {"available": True, "detections": "3 detections"})
        self.assertEqual(by_kind["llm_decision"]["call_id"], call_id)
        self.assertEqual(by_kind["llm_decision"]["inside_tool"], "detect_objects")
        self.assertEqual(by_kind["mcp_tool"]["call_id"], call_id)


class TestReasoningCycleEvents(_TraceFileTestCase):
    def test_observation_interpretation_and_reasoning_decision_are_traced(self) -> None:
        radar_path = Path(self._tmp.name) / "radar.json"
        now = time.time()
        radar_path.write_text(json.dumps({"tracks": [
            {"track_id": "7", "timestamp": now - 1, "ground_position": {"x": 1.0, "z": 5.0}},
            {"track_id": "7", "timestamp": now, "ground_position": {"x": 1.5, "z": 5.0}},
        ]}), encoding="utf-8")
        failed = (None, {"status": "error", "model": "test-model", "error_code": "timeout"})
        _shared._reset_reasoning_state()
        with patch.object(_shared, "RADAR_STATE_PATH", radar_path), \
                patch.object(_shared, "_call_observation_agent_with_retry", return_value=failed), \
                patch.object(_shared, "_call_reasoning_agent_with_retry", return_value=failed):
            result = _shared.simulate_reasoning_assessment("7")
        self.assertTrue(result["available"])

        events = {event["kind"]: event for event in self.events()}
        interpretation, decision = events["llm_interpretation"], events["llm_decision"]
        self.assertEqual(interpretation["agent"], "observation_agent")
        self.assertIn("fallback", interpretation["source"])
        self.assertEqual(decision["agent"], "reasoning_agent")
        self.assertEqual(decision["track_id"], "7")
        self.assertIn("next_step", decision)


class TestShowTrace(unittest.TestCase):
    def test_server_events_are_nested_under_the_client_call(self) -> None:
        now = time.time()
        events = [
            {"ts": now, "process": "mcp_server", "kind": "skill_loaded", "call_id": "c1", "agent": "v",
             "skill": "independent-track-verification", "applied": True, "reason": "ok"},
            {"ts": now + 0.1, "process": "mcp_server", "kind": "llm_decision", "call_id": "c1",
             "agent": "reasoning_agent", "model": "m", "decision": "normal", "next_step": "none"},
            {"ts": now + 0.2, "process": "mcp_server", "kind": "mcp_tool", "call_id": "c1", "tool": "t", "status": "ok"},
            {"ts": now + 0.3, "process": "orchestrator", "kind": "mcp_call", "call_id": "c1", "tool": "t",
             "arguments": {}, "status": "ok", "duration_ms": 400},
            {"ts": now + 1, "process": "dashboard", "kind": "llm_decision", "agent": "tracking_agent",
             "model": "m", "next_step": "call MCP tool get_identity_snapshot"},
        ]
        entries = show_trace.build_entries(events, hidden_tools=set())
        self.assertEqual([entry[1]["kind"] for entry in entries], ["mcp_call", "llm_decision"])
        self.assertEqual([child["kind"] for child in entries[0][2]], ["skill_loaded", "llm_decision"])
        out = io.StringIO()
        show_trace.render_text(entries, out)
        text = out.getvalue()
        self.assertIn("MCP CALL", text)
        self.assertIn("├─ SKILL", text)
        self.assertIn("└─ LLM DECIDES", text)
        self.assertIn("next step: call MCP tool get_identity_snapshot", text)


if __name__ == "__main__":
    unittest.main()
