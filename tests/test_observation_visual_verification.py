from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from camera_tracker.agents.observation import agent_observation as observation_module
from camera_tracker.agents.tracking import agent_tracking as tracking_module
from camera_tracker.agents.observation.agent_observation import (
    ObservationVisualVerificationError,
    ObservationVisualVerificationRequest,
    invoke_visual_verification_llm_response,
    verify_tracking_evidence_for_observation,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _valid_envelope_payload(
    *,
    message_id: str,
    frame_reference: str,
    detection_reference: str,
    include_identity_claim: bool = False,
) -> dict:
    tracking_claims = {
        "claimed_resolved_track_id": "track-1",
        "association_status": "accepted",
        "possible_id_switch": False,
        "visibility_status": "unknown",
        "claim_reasons": ["vlm_association_accepted"],
    }
    if include_identity_claim:
        tracking_claims["identity_claim"] = {
            "claim_id": "idclaim-test-1",
            "claim_kind": "tracking_identity_proposal",
            "claim_status": "usable",
            "claim_usable": True,
            "claim_unusable_reasons": [],
            "detection_id": "det-1",
            "detection_reference": detection_reference,
            "proposed_app_identity_id": "app-1",
            "alternative_app_identity_ids": ["app-2"],
            "identity_evidence_refs": ["identity_snapshot:gen:12:ver:21"],
            "identity_snapshot_generation": 12,
            "identity_snapshot_version": 21,
            "identity_resolution_status": "identity_proposed",
            "provenance": {
                "source_agent": "visual_tracking",
                "source_contract": "VisualAssociationUpdate",
                "mutation_authorized": False,
            },
        }

    return {
        "schema_version": "1.0",
        "message_id": message_id,
        "track_id": "track-1",
        "timestamp": 1000.0,
        "frame_id": "frame-1",
        "detection_id": "det-1",
        "pixel_bbox": {"x1": 10.0, "y1": 20.0, "x2": 30.0, "y2": 40.0},
        "pixel_center": {"x": 20.0, "y": 40.0},
        "relative_depth": 0.3,
        "ground_position": {"x": 1.0, "z": 2.0, "unit": "meters"},
        "tracking_confidence": None,
        "quality_flags": ["position_kind:calibrated_ground_plane"],
        "track_history": [
            {
                "observation_id": "obs-a",
                "track_id": "track-1",
                "timestamp": 998.0,
                "source": "tracking_frame",
                "pixel_x": 19.0,
                "pixel_y": 39.0,
                "ground_point": {"x": 0.9, "z": 1.9, "unit": "meters"},
                "confidence": 0.7,
                "quality_flags": ["position_kind:calibrated_ground_plane"],
            },
            {
                "observation_id": "obs-b",
                "track_id": "track-1",
                "timestamp": 1000.0,
                "source": "tracking_frame",
                "pixel_x": 20.0,
                "pixel_y": 40.0,
                "ground_point": {"x": 1.0, "z": 2.0, "unit": "meters"},
                "confidence": 0.8,
                "quality_flags": ["position_kind:calibrated_ground_plane"],
            },
        ],
        "tracking_claims": tracking_claims,
        "frame_reference": frame_reference,
        "source_evidence_refs": [frame_reference, detection_reference],
        "uncertainty": [],
    }


class TestObservationVisualVerification(unittest.TestCase):
    async def _async_return(self, payload: dict) -> dict:
        await asyncio.sleep(0)
        return payload

    def _build_valid_store(
        self,
        root: Path,
        *,
        message_id: str = "msg-1",
        include_identity_claim: bool = False,
    ) -> tuple[Path, str, str]:
        evidence_root = root / "tracking_evidence"
        refs_dir = evidence_root / "refs"
        frames_dir = evidence_root / "frames"
        envelopes_dir = evidence_root / "envelopes"
        frames_dir.mkdir(parents=True, exist_ok=True)

        frame_id = "frame-abc"
        frame_reference = f"evidence://frame/{frame_id}"
        frame_path = frames_dir / f"{frame_id}.jpg"
        frame_path.write_bytes(b"fake-jpeg-bytes")

        _write_json(
            refs_dir / f"{frame_id}.json",
            {
                "kind": "frame",
                "id": frame_id,
                "reference": frame_reference,
                "timestamp": 1000.0,
                "created_at": 1000.0,
                "expires_at": 2000.0,
                "status": "available",
                "frame_path": str(frame_path),
                "width": 32,
                "height": 24,
            },
        )

        det_ref_id = "detref-abc"
        detection_reference = f"evidence://detection/{det_ref_id}"
        _write_json(
            refs_dir / f"{det_ref_id}.json",
            {
                "kind": "detection",
                "id": det_ref_id,
                "reference": detection_reference,
                "timestamp": 1000.0,
                "created_at": 1000.0,
                "expires_at": 2000.0,
                "track_id": "track-1",
                "detection_id": "det-1",
                "frame_reference": frame_reference,
                "pixel_bbox": {"x1": 10.0, "y1": 20.0, "x2": 30.0, "y2": 40.0},
            },
        )

        _write_json(
            envelopes_dir / f"{message_id}.json",
            {
                "message_id": message_id,
                "stored_at": 1001.0,
                "validation": {
                    "valid": True,
                    "errors": [],
                    "warnings": [],
                    "message_id": message_id,
                    "track_id": "track-1",
                },
                "envelope": _valid_envelope_payload(
                    message_id=message_id,
                    frame_reference=frame_reference,
                    detection_reference=detection_reference,
                    include_identity_claim=include_identity_claim,
                ),
            },
        )

        return evidence_root, frame_reference, detection_reference

    def _payload(self, *, status: str, identity_consistency: str) -> dict:
        return {
            "verification_status": status,
            "visibility_status": "visible",
            "identity_consistency": identity_consistency,
            "possible_id_switch": identity_consistency == "inconsistent",
            "confidence": 0.82,
            "uncertainty": [],
            "limitations": [],
            "supporting_evidence_refs": ["evidence://frame/frame-abc"],
            "contradicting_evidence_refs": [],
            "recommended_follow_up": None,
            "visual_content_inspected": True,
        }

    def test_supported_visual_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-supported")
            result = verify_tracking_evidence_for_observation(
                ObservationVisualVerificationRequest(message_id="msg-supported", now_timestamp=1001.0),
                evidence_root_dir=evidence_root,
                invoke_fn=lambda **_kwargs: self._async_return(
                    self._payload(status="supported", identity_consistency="consistent")
                ),
                model="qwen-3.8-27b",
                retry_limit=0,
            )

        self.assertEqual(result.envelope.verification_status, "supported")
        self.assertEqual(result.envelope.identity_consistency, "consistent")
        self.assertTrue(result.validation["valid"])
        self.assertTrue(result.envelope.visual_content_inspected)

    def test_contradicted_visual_verification(self) -> None:
        payload = self._payload(status="contradicted", identity_consistency="inconsistent")
        payload["supporting_evidence_refs"] = []
        payload["contradicting_evidence_refs"] = ["evidence://frame/frame-abc"]

        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-contradicted")
            result = verify_tracking_evidence_for_observation(
                ObservationVisualVerificationRequest(message_id="msg-contradicted", now_timestamp=1001.0),
                evidence_root_dir=evidence_root,
                invoke_fn=lambda **_kwargs: self._async_return(payload),
                model="qwen-3.8-27b",
                retry_limit=0,
            )

        self.assertEqual(result.envelope.verification_status, "contradicted")
        self.assertEqual(result.envelope.identity_consistency, "inconsistent")

    def test_visual_defaults_use_visual_specific_timeout_and_output_tokens(self) -> None:
        captured_kwargs: dict[str, Any] = {}

        async def _invoke_capture(**kwargs: Any) -> dict[str, Any]:
            captured_kwargs.update(kwargs)
            return self._payload(status="supported", identity_consistency="consistent")

        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-defaults")
            with patch.dict(
                os.environ,
                {
                    "OBSERVATION_VISUAL_VERIFICATION_TIMEOUT_SECONDS": "8.0",
                    "OBSERVATION_VISUAL_MAX_OUTPUT_TOKENS": "896",
                },
                clear=False,
            ):
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-defaults", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_invoke_capture,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        self.assertEqual(captured_kwargs.get("timeout_seconds"), 8.0)
        self.assertEqual(captured_kwargs.get("max_output_tokens"), 896)

    def test_inconclusive_visual_verification(self) -> None:
        payload = self._payload(status="inconclusive", identity_consistency="unknown")
        payload["visibility_status"] = "occluded"
        payload["supporting_evidence_refs"] = []
        payload["contradicting_evidence_refs"] = []

        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-inconclusive")
            result = verify_tracking_evidence_for_observation(
                ObservationVisualVerificationRequest(message_id="msg-inconclusive", now_timestamp=1001.0),
                evidence_root_dir=evidence_root,
                invoke_fn=lambda **_kwargs: self._async_return(payload),
                model="qwen-3.8-27b",
                retry_limit=0,
            )

        self.assertEqual(result.envelope.verification_status, "inconclusive")
        self.assertEqual(result.envelope.visibility_status, "occluded")
        self.assertTrue(result.validation["valid"])

    def test_identity_claim_verification_enabled_binds_claim_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, detection_reference = self._build_valid_store(
                Path(temp_dir),
                message_id="msg-identity-claim-valid",
                include_identity_claim=True,
            )
            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_IDENTITY_CLAIM_VERIFICATION_ENABLED": "1",
                    "TRACKING_IDENTITY_EVIDENCE_ENABLED": "1",
                },
                clear=False,
            ):
                result = verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(
                        message_id="msg-identity-claim-valid",
                        now_timestamp=1001.0,
                    ),
                    evidence_root_dir=evidence_root,
                    invoke_fn=lambda **_kwargs: self._async_return(
                        self._payload(status="supported", identity_consistency="consistent")
                    ),
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        self.assertTrue(result.validation["valid"])
        self.assertEqual(result.envelope.identity_claim_id, "idclaim-test-1")
        self.assertEqual(result.envelope.referenced_detection_reference, detection_reference)
        self.assertEqual(result.envelope.referenced_proposed_app_identity_id, "app-1")
        self.assertEqual(result.envelope.referenced_identity_snapshot_generation, 12)
        self.assertEqual(result.envelope.referenced_identity_snapshot_version, 21)

    def test_identity_claim_verification_enabled_rejects_unusable_claim(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(
                Path(temp_dir),
                message_id="msg-identity-claim-missing",
                include_identity_claim=False,
            )
            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_IDENTITY_CLAIM_VERIFICATION_ENABLED": "1",
                    "TRACKING_IDENTITY_EVIDENCE_ENABLED": "1",
                },
                clear=False,
            ):
                with self.assertRaises(ObservationVisualVerificationError) as raised:
                    verify_tracking_evidence_for_observation(
                        ObservationVisualVerificationRequest(
                            message_id="msg-identity-claim-missing",
                            now_timestamp=1001.0,
                        ),
                        evidence_root_dir=evidence_root,
                        invoke_fn=lambda **_kwargs: self._async_return(
                            self._payload(status="supported", identity_consistency="consistent")
                        ),
                        model="qwen-3.8-27b",
                        retry_limit=0,
                    )

        self.assertEqual(raised.exception.code, "identity_claim_unusable")

    def test_identity_claim_verification_rejects_feature_flag_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(
                Path(temp_dir),
                message_id="msg-identity-flag-mismatch",
                include_identity_claim=True,
            )
            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_IDENTITY_CLAIM_VERIFICATION_ENABLED": "1",
                    "TRACKING_IDENTITY_EVIDENCE_ENABLED": "0",
                },
                clear=False,
            ):
                with self.assertRaises(ObservationVisualVerificationError) as raised:
                    verify_tracking_evidence_for_observation(
                        ObservationVisualVerificationRequest(
                            message_id="msg-identity-flag-mismatch",
                            now_timestamp=1001.0,
                        ),
                        evidence_root_dir=evidence_root,
                        invoke_fn=lambda **_kwargs: self._async_return(
                            self._payload(status="supported", identity_consistency="consistent")
                        ),
                        model="qwen-3.8-27b",
                        retry_limit=0,
                    )

        self.assertEqual(raised.exception.code, "identity_claim_flag_mismatch")

    def test_visual_verification_age_validation_rejects_stale_and_accepts_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-age-check")

            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_VISUAL_MAX_VERIFICATION_AGE_SECONDS": "5",
                },
                clear=False,
            ):
                with patch("camera_tracker.agents.observation.agent_observation.time.time", return_value=1004.0):
                    fresh = verify_tracking_evidence_for_observation(
                        ObservationVisualVerificationRequest(message_id="msg-age-check"),
                        evidence_root_dir=evidence_root,
                        invoke_fn=lambda **_kwargs: self._async_return(
                            self._payload(status="supported", identity_consistency="consistent")
                        ),
                        model="qwen-3.8-27b",
                        retry_limit=0,
                    )

                self.assertTrue(fresh.validation["valid"])

                with patch("camera_tracker.agents.observation.agent_observation.time.time", return_value=1007.0):
                    with self.assertRaises(ObservationVisualVerificationError) as stale_raised:
                        verify_tracking_evidence_for_observation(
                            ObservationVisualVerificationRequest(message_id="msg-age-check"),
                            evidence_root_dir=evidence_root,
                            invoke_fn=lambda **_kwargs: self._async_return(
                                self._payload(status="supported", identity_consistency="consistent")
                            ),
                            model="qwen-3.8-27b",
                            retry_limit=0,
                        )

        self.assertEqual(stale_raised.exception.code, "coordinator_validation_rejected")
        validation_payload = stale_raised.exception.details.get("validation", {})
        self.assertIn("stale_verification", validation_payload.get("errors", []))

    def test_verification_status_is_taken_from_llm_payload_directly(self) -> None:
        payload = self._payload(status="contradicted", identity_consistency="consistent")
        payload["possible_id_switch"] = False
        payload["supporting_evidence_refs"] = []
        payload["contradicting_evidence_refs"] = ["evidence://frame/frame-abc"]

        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-explicit-verdict")
            result = verify_tracking_evidence_for_observation(
                ObservationVisualVerificationRequest(message_id="msg-explicit-verdict", now_timestamp=1001.0),
                evidence_root_dir=evidence_root,
                invoke_fn=lambda **_kwargs: self._async_return(payload),
                model="qwen-3.8-27b",
                retry_limit=0,
            )

        self.assertEqual(result.envelope.verification_status, "contradicted")
        self.assertEqual(result.envelope.identity_consistency, "consistent")

    def test_visual_skill_loader_disabled_by_default_uses_default_prompt(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        captured_prompt: dict[str, str] = {}

        async def _capture_prompt(**kwargs):
            captured_prompt["value"] = kwargs["system_prompt"]
            return self._payload(status="supported", identity_consistency="consistent")

        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-skill-disabled")
            with patch.dict("os.environ", {"OBSERVATION_VISUAL_SKILL_ENABLED": "0"}, clear=False):
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-skill-disabled", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_capture_prompt,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        self.assertEqual(
            captured_prompt.get("value"),
            observation_module.DEFAULT_OBSERVATION_VISUAL_SYSTEM_PROMPT,
        )

    def test_visual_skill_loader_enabled_appends_skill_text(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        captured_prompt: dict[str, str] = {}
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            skill_path = temp_path / "skill.md"
            skill_path.write_text("# Skill\n\nUnique skill marker.", encoding="utf-8")
            evidence_root, _, _ = self._build_valid_store(temp_path, message_id="msg-skill-enabled")

            async def _capture_prompt(**kwargs):
                captured_prompt["value"] = kwargs["system_prompt"]
                return self._payload(status="supported", identity_consistency="consistent")

            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_VISUAL_SKILL_ENABLED": "1",
                    "OBSERVATION_VISUAL_SKILL_PATH": str(skill_path),
                },
                clear=False,
            ):
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-skill-enabled", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_capture_prompt,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        selected_prompt = captured_prompt.get("value", "")
        self.assertIn(observation_module.DEFAULT_OBSERVATION_VISUAL_SYSTEM_PROMPT, selected_prompt)
        self.assertIn("Unique skill marker.", selected_prompt)

    def test_visual_skill_loader_explicit_prompt_override_takes_precedence(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        captured_prompt: dict[str, str] = {}
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            skill_path = temp_path / "skill.md"
            skill_path.write_text("# Skill\n\nThis should not be used when override is provided.", encoding="utf-8")
            evidence_root, _, _ = self._build_valid_store(temp_path, message_id="msg-skill-override")

            async def _capture_prompt(**kwargs):
                captured_prompt["value"] = kwargs["system_prompt"]
                return self._payload(status="supported", identity_consistency="consistent")

            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_VISUAL_SKILL_ENABLED": "1",
                    "OBSERVATION_VISUAL_SKILL_PATH": str(skill_path),
                },
                clear=False,
            ):
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-skill-override", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_capture_prompt,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                    system_prompt="OVERRIDE_VISUAL_PROMPT",
                )

        self.assertEqual(captured_prompt.get("value"), "OVERRIDE_VISUAL_PROMPT")

    def test_visual_skill_loader_missing_file_falls_back_to_default_prompt(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        captured_prompt: dict[str, str] = {}
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            missing_path = temp_path / "missing-skill.md"
            evidence_root, _, _ = self._build_valid_store(temp_path, message_id="msg-skill-missing")

            async def _capture_prompt(**kwargs):
                captured_prompt["value"] = kwargs["system_prompt"]
                return self._payload(status="supported", identity_consistency="consistent")

            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_VISUAL_SKILL_ENABLED": "1",
                    "OBSERVATION_VISUAL_SKILL_PATH": str(missing_path),
                },
                clear=False,
            ):
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-skill-missing", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_capture_prompt,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        self.assertEqual(
            captured_prompt.get("value"),
            observation_module.DEFAULT_OBSERVATION_VISUAL_SYSTEM_PROMPT,
        )

    def test_visual_skill_loader_empty_file_falls_back_to_default_prompt(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        captured_prompt: dict[str, str] = {}
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            empty_skill_path = temp_path / "empty-skill.md"
            empty_skill_path.write_text("\n\n", encoding="utf-8")
            evidence_root, _, _ = self._build_valid_store(temp_path, message_id="msg-skill-empty")

            async def _capture_prompt(**kwargs):
                captured_prompt["value"] = kwargs["system_prompt"]
                return self._payload(status="supported", identity_consistency="consistent")

            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_VISUAL_SKILL_ENABLED": "1",
                    "OBSERVATION_VISUAL_SKILL_PATH": str(empty_skill_path),
                },
                clear=False,
            ):
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-skill-empty", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_capture_prompt,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        self.assertEqual(
            captured_prompt.get("value"),
            observation_module.DEFAULT_OBSERVATION_VISUAL_SYSTEM_PROMPT,
        )

    def test_visual_skill_loader_invalid_file_falls_back_to_default_prompt(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        captured_prompt: dict[str, str] = {}
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            invalid_skill_path = temp_path / "invalid-skill.md"
            invalid_skill_path.write_bytes(b"\xff\xfe\xfa")
            evidence_root, _, _ = self._build_valid_store(temp_path, message_id="msg-skill-invalid")

            async def _capture_prompt(**kwargs):
                captured_prompt["value"] = kwargs["system_prompt"]
                return self._payload(status="supported", identity_consistency="consistent")

            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_VISUAL_SKILL_ENABLED": "1",
                    "OBSERVATION_VISUAL_SKILL_PATH": str(invalid_skill_path),
                },
                clear=False,
            ):
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-skill-invalid", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_capture_prompt,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        self.assertEqual(
            captured_prompt.get("value"),
            observation_module.DEFAULT_OBSERVATION_VISUAL_SYSTEM_PROMPT,
        )

    def test_visual_skill_loader_retains_default_json_schema_instructions(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        captured_prompt: dict[str, str] = {}
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            skill_path = temp_path / "skill.md"
            skill_path.write_text("# Skill\n\nSchema retention marker.", encoding="utf-8")
            evidence_root, _, _ = self._build_valid_store(temp_path, message_id="msg-skill-schema")

            async def _capture_prompt(**kwargs):
                captured_prompt["value"] = kwargs["system_prompt"]
                return self._payload(status="supported", identity_consistency="consistent")

            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_VISUAL_SKILL_ENABLED": "1",
                    "OBSERVATION_VISUAL_SKILL_PATH": str(skill_path),
                },
                clear=False,
            ):
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-skill-schema", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_capture_prompt,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        selected_prompt = captured_prompt.get("value", "")
        self.assertIn("Never invent evidence and return strict JSON only with keys:", selected_prompt)
        self.assertIn("visual_content_inspected.", selected_prompt)
        self.assertIn("Schema retention marker.", selected_prompt)

    def test_visual_skill_loader_does_not_change_provider_invocation_count(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        call_counter = {"count": 0}
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            skill_path = temp_path / "skill.md"
            skill_path.write_text("# Skill\n\nInvocation count marker.", encoding="utf-8")
            evidence_root, _, _ = self._build_valid_store(temp_path, message_id="msg-skill-call-count")

            async def _capture_prompt(**_kwargs):
                call_counter["count"] += 1
                return self._payload(status="supported", identity_consistency="consistent")

            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_VISUAL_SKILL_ENABLED": "1",
                    "OBSERVATION_VISUAL_SKILL_PATH": str(skill_path),
                },
                clear=False,
            ):
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-skill-call-count", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_capture_prompt,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        self.assertEqual(call_counter["count"], 1)

    def test_visual_skill_loader_resolves_default_path_relative_to_project_root(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            resolved = observation_module._resolve_observation_visual_skill_path()

        expected = (
            observation_module.PROJECT_ROOT
            / "skills"
            / "independent-track-verification"
            / "runtime.md"
        )
        self.assertEqual(resolved, expected)

    def test_tracking_and_observation_skill_flags_are_independently_enabled(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        tracking_module._reset_tracking_skill_prompt_cache_for_tests()
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            tracking_skill_path = temp_path / "tracking-runtime.md"
            observation_skill_path = temp_path / "observation-runtime.md"
            tracking_skill_path.write_text("TRACKING_SKILL_MARKER", encoding="utf-8")
            observation_skill_path.write_text("OBSERVATION_SKILL_MARKER", encoding="utf-8")

            with patch.dict(
                "os.environ",
                {
                    "TRACKING_SKILL_ENABLED": "1",
                    "TRACKING_SKILL_PATH": str(tracking_skill_path),
                    "OBSERVATION_VISUAL_SKILL_ENABLED": "1",
                    "OBSERVATION_VISUAL_SKILL_PATH": str(observation_skill_path),
                },
                clear=False,
            ):
                tracking_prompt = tracking_module.load_tracking_agent_skill()
                observation_prompt = observation_module._resolve_observation_visual_system_prompt()

        self.assertIn("TRACKING_SKILL_MARKER", tracking_prompt)
        self.assertIn("OBSERVATION_SKILL_MARKER", observation_prompt)

    def test_observation_text_skill_disabled_uses_default_prompt(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        captured_prompt: dict[str, str] = {}

        async def _capture_invoke(**kwargs):
            captured_prompt["value"] = kwargs["system_prompt"]
            return {"summary": "ok"}

        with patch.dict("os.environ", {"OBSERVATION_TEXT_SKILL_ENABLED": "0"}, clear=False):
            payload, meta = observation_module.call_observation_agent_with_retry(
                user_payload={"track_id": "track-1"},
                invoke_fn=_capture_invoke,
                model="gpt-oss-120b",
                retry_limit=0,
            )

        self.assertIsInstance(payload, dict)
        self.assertEqual(meta.get("status"), "ok")
        self.assertEqual(captured_prompt.get("value"), observation_module.DEFAULT_OBSERVATION_SYSTEM_PROMPT)

    def test_observation_text_skill_enabled_appends_text_contract_section(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        captured_prompt: dict[str, str] = {}

        async def _capture_invoke(**kwargs):
            captured_prompt["value"] = kwargs["system_prompt"]
            return {"summary": "ok"}

        with tempfile.TemporaryDirectory() as temp_dir:
            skill_path = Path(temp_dir) / "observation-response-contract.md"
            skill_path.write_text(
                "# Skill\n\n## Text Contract\nTEXT_CONTRACT_MARKER\n\n## Visual Contract\nVISUAL_CONTRACT_MARKER\n",
                encoding="utf-8",
            )

            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_TEXT_SKILL_ENABLED": "1",
                    "OBSERVATION_TEXT_SKILL_PATH": str(skill_path),
                },
                clear=False,
            ):
                payload, meta = observation_module.call_observation_agent_with_retry(
                    user_payload={"track_id": "track-1"},
                    invoke_fn=_capture_invoke,
                    model="gpt-oss-120b",
                    retry_limit=0,
                )

        self.assertIsInstance(payload, dict)
        self.assertEqual(meta.get("status"), "ok")
        selected_prompt = captured_prompt.get("value", "")
        self.assertIn("TEXT_CONTRACT_MARKER", selected_prompt)
        self.assertNotIn("VISUAL_CONTRACT_MARKER", selected_prompt)

    def test_observation_visual_response_contract_section_is_visual_only(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        with tempfile.TemporaryDirectory() as temp_dir:
            skill_path = Path(temp_dir) / "observation-response-contract.md"
            skill_path.write_text(
                "# Skill\n\n## Text Contract\nTEXT_CONTRACT_MARKER\n\n## Visual Contract\nVISUAL_CONTRACT_MARKER\n",
                encoding="utf-8",
            )

            with patch.dict(
                "os.environ",
                {
                    "OBSERVATION_VISUAL_SKILL_ENABLED": "0",
                    "OBSERVATION_VISUAL_RESPONSE_CONTRACT_SKILL_ENABLED": "1",
                    "OBSERVATION_VISUAL_RESPONSE_CONTRACT_SKILL_PATH": str(skill_path),
                },
                clear=False,
            ):
                selected_prompt = observation_module._resolve_observation_visual_system_prompt()

        self.assertIn("VISUAL_CONTRACT_MARKER", selected_prompt)
        self.assertNotIn("TEXT_CONTRACT_MARKER", selected_prompt)

    def test_observation_text_skill_loader_caches_file_reads(self) -> None:
        observation_module._reset_observation_skill_prompt_cache_for_tests()
        call_count = {"value": 0}

        def _counted_load(path: Path):
            call_count["value"] += 1
            return "# Skill\n\n## Text Contract\nCACHE_TEXT_MARKER", None

        with patch.object(
            observation_module,
            "_load_skill_text_with_reason",
            side_effect=_counted_load,
        ), patch.dict(
            "os.environ",
            {
                "OBSERVATION_TEXT_SKILL_ENABLED": "1",
                "OBSERVATION_TEXT_SKILL_PATH": "/tmp/test-observation-text-skill.md",
            },
            clear=False,
        ):
            first = observation_module._resolve_observation_text_system_prompt()
            second = observation_module._resolve_observation_text_system_prompt()

        self.assertEqual(call_count["value"], 1)
        self.assertEqual(first, second)
        self.assertEqual(first.count("CACHE_TEXT_MARKER"), 1)

    def test_follow_up_issue_visual_content_inspected_non_boolean_is_coerced(self) -> None:
        """Follow-up issue: non-boolean visual_content_inspected is currently coerced by runtime parsing."""
        payload = self._payload(status="supported", identity_consistency="consistent")
        payload["visual_content_inspected"] = None

        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-inspect-coercion")
            result = verify_tracking_evidence_for_observation(
                ObservationVisualVerificationRequest(message_id="msg-inspect-coercion", now_timestamp=1001.0),
                evidence_root_dir=evidence_root,
                invoke_fn=lambda **_kwargs: self._async_return(payload),
                model="qwen-3.8-27b",
                retry_limit=0,
            )

        self.assertTrue(result.envelope.visual_content_inspected)

    def test_missing_or_expired_evidence_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root = Path(temp_dir) / "tracking_evidence"
            with self.assertRaises(ObservationVisualVerificationError) as missing_error:
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="missing", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=lambda **_kwargs: self._async_return(
                        self._payload(status="supported", identity_consistency="consistent")
                    ),
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

            evidence_root, frame_reference, _ = self._build_valid_store(Path(temp_dir), message_id="msg-expired")
            frame_id = frame_reference.split("/")[-1]
            _write_json(
                evidence_root / "refs" / f"{frame_id}.json",
                {
                    "kind": "frame",
                    "id": frame_id,
                    "reference": frame_reference,
                    "timestamp": 1000.0,
                    "created_at": 1000.0,
                    "expires_at": 1000.5,
                    "status": "available",
                    "frame_path": str(evidence_root / "frames" / f"{frame_id}.jpg"),
                },
            )

            with self.assertRaises(ObservationVisualVerificationError) as expired_error:
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-expired", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=lambda **_kwargs: self._async_return(
                        self._payload(status="supported", identity_consistency="consistent")
                    ),
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        self.assertEqual(missing_error.exception.code, "evidence_unavailable")
        self.assertEqual(expired_error.exception.code, "evidence_unavailable")

    def test_unsupported_vision_model_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-unsupported")
            with self.assertRaises(ObservationVisualVerificationError) as context:
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-unsupported", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=lambda **_kwargs: self._async_return(
                        self._payload(status="supported", identity_consistency="consistent")
                    ),
                    model="gpt-oss-120b",
                    retry_limit=0,
                )

        self.assertEqual(context.exception.code, "unsupported_vision_model")

    def test_malformed_response_and_provider_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-bad")

            async def _bad_payload(**_kwargs):
                return {"verification_status": "supported"}

            with self.assertRaises(ObservationVisualVerificationError) as malformed_error:
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-bad", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_bad_payload,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

            async def _raise_provider(**_kwargs):
                raise RuntimeError("provider down")

            with self.assertRaises(ObservationVisualVerificationError) as provider_error:
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-bad", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=_raise_provider,
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        self.assertEqual(malformed_error.exception.code, "malformed_verification_response")
        self.assertEqual(provider_error.exception.code, "provider_failure")

    def test_validation_rejection_is_raised(self) -> None:
        payload = self._payload(status="supported", identity_consistency="consistent")
        payload["supporting_evidence_refs"] = ["unknown://ref"]

        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root, _, _ = self._build_valid_store(Path(temp_dir), message_id="msg-reject")
            with self.assertRaises(ObservationVisualVerificationError) as context:
                verify_tracking_evidence_for_observation(
                    ObservationVisualVerificationRequest(message_id="msg-reject", now_timestamp=1001.0),
                    evidence_root_dir=evidence_root,
                    invoke_fn=lambda **_kwargs: self._async_return(payload),
                    model="qwen-3.8-27b",
                    retry_limit=0,
                )

        self.assertEqual(context.exception.code, "coordinator_validation_rejected")

    def test_provider_timeout_is_enforced_in_visual_invoke(self) -> None:
        class _SlowCompletions:
            async def create(self, *args, **kwargs):
                await asyncio.sleep(0.05)
                return None

        class _SlowChat:
            def __init__(self) -> None:
                self.completions = _SlowCompletions()

        class _SlowClient:
            def __init__(self) -> None:
                self.chat = _SlowChat()

            def close(self):
                return None

        from unittest.mock import patch

        with patch("camera_tracker.agents.observation.agent_observation._create_openai_client", return_value=_SlowClient()):
            with self.assertRaises(TimeoutError):
                asyncio.run(
                    invoke_visual_verification_llm_response(
                        model="qwen-3.8-27b",
                        system_prompt="prompt",
                        user_payload={"message_id": "msg-1"},
                        image_data_url="data:image/jpeg;base64,abc",
                        timeout_seconds=0.01,
                    )
                )

    def test_visual_invoke_default_omits_optional_request_args(self) -> None:
        captured_kwargs: dict = {}

        class _Completions:
            async def create(self, **kwargs):
                captured_kwargs.update(kwargs)

                class _Message:
                    content = json.dumps(
                        {
                            "verification_status": "supported",
                            "visibility_status": "visible",
                            "identity_consistency": "consistent",
                            "possible_id_switch": False,
                            "confidence": 0.91,
                            "uncertainty": [],
                            "limitations": [],
                            "supporting_evidence_refs": [],
                            "contradicting_evidence_refs": [],
                            "recommended_follow_up": None,
                            "visual_content_inspected": True,
                        }
                    )

                class _Choice:
                    message = _Message()

                class _Response:
                    choices = [_Choice()]

                return _Response()

        class _Chat:
            def __init__(self) -> None:
                self.completions = _Completions()

        class _Client:
            def __init__(self) -> None:
                self.chat = _Chat()

            def close(self):
                return None

        from unittest.mock import patch

        with patch("camera_tracker.agents.observation.agent_observation._create_openai_client", return_value=_Client()):
            payload = asyncio.run(
                invoke_visual_verification_llm_response(
                    model="qwen-3.8-27b",
                    system_prompt="prompt",
                    user_payload={"message_id": "msg-1"},
                    image_data_url="data:image/jpeg;base64,abc",
                    timeout_seconds=0.05,
                )
            )

        self.assertEqual(payload["verification_status"], "supported")
        self.assertEqual(
            captured_kwargs.get("max_tokens"),
            observation_module.DEFAULT_OBSERVATION_VISUAL_MAX_OUTPUT_TOKENS,
        )
        self.assertNotIn("reasoning_effort", captured_kwargs)

    def test_visual_invoke_forwards_optional_request_args(self) -> None:
        captured_kwargs: dict = {}

        class _Completions:
            async def create(self, **kwargs):
                captured_kwargs.update(kwargs)

                class _Message:
                    content = json.dumps(
                        {
                            "verification_status": "supported",
                            "visibility_status": "visible",
                            "identity_consistency": "consistent",
                            "possible_id_switch": False,
                            "confidence": 0.91,
                            "uncertainty": [],
                            "limitations": [],
                            "supporting_evidence_refs": [],
                            "contradicting_evidence_refs": [],
                            "recommended_follow_up": None,
                            "visual_content_inspected": True,
                        }
                    )

                class _Choice:
                    message = _Message()

                class _Response:
                    choices = [_Choice()]

                return _Response()

        class _Chat:
            def __init__(self) -> None:
                self.completions = _Completions()

        class _Client:
            def __init__(self) -> None:
                self.chat = _Chat()

            def close(self):
                return None

        from unittest.mock import patch

        with patch("camera_tracker.agents.observation.agent_observation._create_openai_client", return_value=_Client()):
            payload = asyncio.run(
                invoke_visual_verification_llm_response(
                    model="qwen-3.8-27b",
                    system_prompt="prompt",
                    user_payload={"message_id": "msg-1"},
                    image_data_url="data:image/jpeg;base64,abc",
                    timeout_seconds=0.05,
                    max_output_tokens=768,
                    reasoning_effort="none",
                )
            )

        self.assertEqual(payload["verification_status"], "supported")
        self.assertEqual(captured_kwargs.get("max_tokens"), 768)
        self.assertEqual(captured_kwargs.get("reasoning_effort"), "none")


if __name__ == "__main__":
    unittest.main()
