from __future__ import annotations

import unittest

from scripts.hybrid_prediction_reasoning_simulation import (
    HybridSimulationEngine,
    ObjectSpec,
    SimulationRenderer,
    Vec2,
)


class TestHybridPredictionReasoningSimulation(unittest.TestCase):
    def test_state_progression_observed_then_estimated_then_unknown(self) -> None:
        spec = ObjectSpec(
            object_id="obj-test",
            initial_position=Vec2(0.0, 0.0),
            velocity=Vec2(1.0, 0.0),
            occlusion_windows=((2, 5),),
            invalid_reasoning_frames=(),
        )
        engine = HybridSimulationEngine(
            specs=[spec],
            frame_count=8,
            max_estimate_age_frames=2,
            observation_noise_amplitude=0.0,
        )

        states = []
        while True:
            step = engine.step()
            if step is None:
                break
            states.append(step[0])

        self.assertEqual(len(states), 8)
        self.assertEqual(states[0].representation_state, "observed")
        self.assertEqual(states[1].representation_state, "observed")
        self.assertEqual(states[2].representation_state, "estimated")
        self.assertEqual(states[3].representation_state, "estimated")
        self.assertEqual(states[4].representation_state, "unknown")
        self.assertEqual(states[5].representation_state, "unknown")
        self.assertEqual(states[6].representation_state, "observed")
        self.assertEqual(states[7].representation_state, "observed")

    def test_deterministic_prediction_matches_constant_velocity_without_noise(self) -> None:
        spec = ObjectSpec(
            object_id="obj-pred",
            initial_position=Vec2(0.0, 0.0),
            velocity=Vec2(2.0, 0.0),
            occlusion_windows=((3, 3),),
            invalid_reasoning_frames=(),
        )
        engine = HybridSimulationEngine(
            specs=[spec],
            frame_count=5,
            max_estimate_age_frames=4,
            observation_noise_amplitude=0.0,
        )

        frame2 = engine.step()
        self.assertIsNotNone(frame2)
        frame2 = engine.step()
        self.assertIsNotNone(frame2)
        frame2 = engine.step()
        self.assertIsNotNone(frame2)
        frame3 = engine.step()
        self.assertIsNotNone(frame3)
        state = frame3[0]

        self.assertEqual(state.frame_index, 3)
        self.assertEqual(state.representation_state, "estimated")
        self.assertIsNotNone(state.estimate)
        self.assertAlmostEqual(state.estimate.position.x, 6.0, places=5)
        self.assertAlmostEqual(state.estimate.position.y, 0.0, places=5)

    def test_invalid_reasoning_response_is_normalized_to_safe_unknown(self) -> None:
        spec = ObjectSpec(
            object_id="obj-invalid",
            initial_position=Vec2(0.0, 0.0),
            velocity=Vec2(1.0, 1.0),
            occlusion_windows=(),
            invalid_reasoning_frames=(0,),
        )
        engine = HybridSimulationEngine(
            specs=[spec],
            frame_count=1,
            max_estimate_age_frames=2,
            observation_noise_amplitude=0.0,
        )

        step = engine.step()
        self.assertIsNotNone(step)
        state = step[0]

        self.assertFalse(state.reasoning.valid)
        self.assertEqual(state.reasoning.state, "unknown")
        self.assertIn("invalid_agent_response", state.reasoning.explanation)

    def test_renderer_returns_frame_with_expected_dimensions(self) -> None:
        spec = ObjectSpec(
            object_id="obj-render",
            initial_position=Vec2(10.0, 10.0),
            velocity=Vec2(0.0, 0.0),
            occlusion_windows=(),
            invalid_reasoning_frames=(),
        )
        engine = HybridSimulationEngine(
            specs=[spec],
            frame_count=1,
            max_estimate_age_frames=2,
            observation_noise_amplitude=0.0,
        )
        step = engine.step()
        self.assertIsNotNone(step)
        renderer = SimulationRenderer(width=640, height=360)
        frame = renderer.render(frame_index=0, step_states=step)

        self.assertEqual(frame.shape, (360, 640, 3))

    def test_llm_mode_without_explicit_approval_falls_back_to_mock(self) -> None:
        spec = ObjectSpec(
            object_id="obj-llm-gate",
            initial_position=Vec2(4.0, 3.0),
            velocity=Vec2(0.3, 0.1),
            occlusion_windows=(),
            invalid_reasoning_frames=(),
        )
        engine = HybridSimulationEngine(
            specs=[spec],
            frame_count=1,
            max_estimate_age_frames=2,
            observation_noise_amplitude=0.0,
            reasoning_mode="llm",
            allow_paid_provider_requests=False,
        )

        step = engine.step()
        self.assertIsNotNone(step)
        state = step[0]
        runtime = engine.reasoning_runtime_summary()

        self.assertTrue(state.reasoning.valid)
        self.assertEqual(runtime["llm_call_attempted_count"], 0)
        self.assertEqual(runtime["llm_fallback_count"], 1)
        self.assertIn("paid provider requests are disabled", state.reasoning.explanation)

    def test_llm_mode_uses_injected_llm_interpreter_when_approved(self) -> None:
        spec = ObjectSpec(
            object_id="obj-llm-ok",
            initial_position=Vec2(1.0, 1.0),
            velocity=Vec2(0.1, 0.1),
            occlusion_windows=(),
            invalid_reasoning_frames=(),
        )

        called = {"count": 0}

        def fake_llm_invoke(**_kwargs):
            called["count"] += 1
            return {
                "state": "observed",
                "confidence": 0.91,
                "explanation": "LLM interpreted synthetic evidence as directly observed.",
                "uncertainty": ["sensor_noise_synthetic"],
                "limitations": ["synthetic_scene_only"],
            }, {"status": "ok"}

        engine = HybridSimulationEngine(
            specs=[spec],
            frame_count=1,
            max_estimate_age_frames=2,
            observation_noise_amplitude=0.0,
            reasoning_mode="llm",
            allow_paid_provider_requests=True,
            llm_invoke_fn=fake_llm_invoke,
        )

        step = engine.step()
        self.assertIsNotNone(step)
        state = step[0]
        runtime = engine.reasoning_runtime_summary()

        self.assertEqual(called["count"], 1)
        self.assertTrue(state.reasoning.valid)
        self.assertEqual(state.reasoning.state, "observed")
        self.assertEqual(runtime["llm_call_attempted_count"], 1)
        self.assertEqual(runtime["llm_call_succeeded_count"], 1)
        self.assertEqual(runtime["llm_fallback_count"], 0)

    def test_llm_mode_provider_failure_falls_back_to_mock(self) -> None:
        spec = ObjectSpec(
            object_id="obj-llm-fail",
            initial_position=Vec2(2.0, 2.0),
            velocity=Vec2(0.2, 0.0),
            occlusion_windows=((0, 0),),
            invalid_reasoning_frames=(),
        )

        def failing_llm_invoke(**_kwargs):
            raise RuntimeError("provider unavailable")

        engine = HybridSimulationEngine(
            specs=[spec],
            frame_count=1,
            max_estimate_age_frames=2,
            observation_noise_amplitude=0.0,
            reasoning_mode="llm",
            allow_paid_provider_requests=True,
            llm_invoke_fn=failing_llm_invoke,
        )

        step = engine.step()
        self.assertIsNotNone(step)
        state = step[0]
        runtime = engine.reasoning_runtime_summary()

        self.assertTrue(state.reasoning.valid)
        self.assertEqual(state.reasoning.state, "unknown")
        self.assertIn("LLM request failed", state.reasoning.explanation)
        self.assertEqual(runtime["llm_call_attempted_count"], 1)
        self.assertEqual(runtime["llm_call_failed_count"], 1)
        self.assertEqual(runtime["llm_fallback_count"], 1)


if __name__ == "__main__":
    unittest.main()