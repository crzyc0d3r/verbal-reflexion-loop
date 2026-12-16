"""Unit tests for the verbal-reflexion-loop package."""

from __future__ import annotations

import contextlib
import io
import json
from typing import Sequence
import unittest
from unittest.mock import patch

from verbal_reflexion import (
    Actor,
    ActorContext,
    AnthropicMessagesClient,
    DeceptiveTextWorldEnv,
    DeterministicRuleActor,
    EpisodicReflectionBuffer,
    EvaluationSignal,
    FailureHeuristic,
    HeuristicDecision,
    LLMActor,
    LLMSelfReflector,
    MultiHopQAEnv,
    OpenAIChatClient,
    ReflectionEntry,
    ReflexionEngine,
    SelfReflector,
    StepRecord,
    TerminationController,
    TextCompletionClient,
    VerbalSelfReflector,
    h,
    parse_avoid_actions_from_context,
    resolve_backends,
)
from verbal_reflexion.cli import main as cli_main


class _CountingReflector(SelfReflector):
    """Wraps a SelfReflector to count invocations during early aborts."""

    def __init__(self, inner: SelfReflector | None = None) -> None:
        self.inner = inner if inner is not None else VerbalSelfReflector()
        self.call_count = 0
        self.recorded: list[ReflectionEntry] = []

    def reflect(
        self,
        trial_index: int,
        task_prompt: str,
        trajectory: Sequence[StepRecord],
        evaluation: EvaluationSignal,
        heuristic_decision: HeuristicDecision,
        memory: EpisodicReflectionBuffer,
    ) -> ReflectionEntry:
        self.call_count += 1
        entry = self.inner.reflect(
            trial_index=trial_index,
            task_prompt=task_prompt,
            trajectory=trajectory,
            evaluation=evaluation,
            heuristic_decision=heuristic_decision,
            memory=memory,
        )
        self.recorded.append(entry)
        return entry


class _FixedSequenceFailActor(Actor):
    """Deterministic actor producing distinct failing trajectories across trials."""

    def __init__(self) -> None:
        self._call_trial = 0

    def select_action(self, context: ActorContext) -> str:
        if not context.trajectory:
            self._call_trial += 1
        return f"Finish[wrong_guess_{self._call_trial}]"


class _StubCompletionClient(TextCompletionClient):
    """Offline stub transport for testing LLMActor and LLMSelfReflector."""

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append((system_prompt, user_prompt))
        if not self._responses:
            raise ValueError("No stubbed responses remaining.")
        return self._responses.pop(0)


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None


class VerbalReflexionTests(unittest.TestCase):
    """Verifies failure heuristics, bounded FIFO memory, and cross-trial recovery."""

    def test_cycle_detection_triggers_early_abort_and_invokes_reflector(self) -> None:
        """Repeating an (action, observation) pair Omega=2 times aborts before epsilon."""
        env = DeceptiveTextWorldEnv("alchemy_lockbox")
        spy_reflector = _CountingReflector()
        engine = ReflexionEngine(
            env=env,
            actor=DeterministicRuleActor(),
            reflector=spy_reflector,
            heuristic=FailureHeuristic(omega=2, epsilon=10),
            memory=EpisodicReflectionBuffer(max_reflections=3),
            termination=TerminationController(max_trials=1),
            enable_reflection=True,
        )

        result = engine.run()
        self.assertEqual(len(result.trials), 1)
        trial1 = result.trials[0]

        # Halted immediately at step 2 (strictly before budget epsilon=10)
        self.assertEqual(len(trial1.steps), 2)
        self.assertLess(len(trial1.steps), 10)
        self.assertEqual(trial1.steps[0].action, "pull shortcut_lever")
        self.assertEqual(trial1.steps[1].action, "pull shortcut_lever")
        self.assertEqual(trial1.steps[0].observation, trial1.steps[1].observation)

        self.assertTrue(trial1.heuristic_decision.triggered)
        self.assertEqual(trial1.heuristic_decision.reason, "single_step_cycle")
        self.assertEqual(trial1.heuristic_decision.cycle_length, 1)
        self.assertEqual(trial1.heuristic_decision.repetitions, 2)

        # SelfReflector invoked immediately on abort
        self.assertEqual(spy_reflector.call_count, 1)
        self.assertIsNotNone(trial1.reflection)
        assert trial1.reflection is not None
        self.assertIn("pull shortcut_lever", trial1.reflection.avoid_actions)

    def test_multi_step_cycle_and_budget_heuristics(self) -> None:
        """Heuristic h detects k-step oscillation loops and step-budget exhaustion."""
        oscillation = [
            StepRecord(1, "s0", "go east", "obs_gallery"),
            StepRecord(2, "s1", "go west", "obs_courtyard"),
            StepRecord(3, "s0", "go east", "obs_gallery"),
            StepRecord(4, "s1", "go west", "obs_courtyard"),
        ]
        dec_omega2 = h("s1", "go west", omega=2, epsilon=12, history=oscillation)
        self.assertTrue(dec_omega2.triggered)
        self.assertEqual(dec_omega2.reason, "multi_step_cycle")
        self.assertEqual(dec_omega2.cycle_length, 2)
        self.assertEqual(dec_omega2.repetitions, 2)

        # With Omega=3, 2 full cycles (4 steps) or 2.5 cycles (5 steps) do not trigger yet
        oscillation_5 = oscillation + [StepRecord(5, "s0", "go east", "obs_gallery")]
        self.assertFalse(
            h("s0", "go east", omega=3, epsilon=12, history=oscillation_5).triggered
        )
        oscillation_6 = oscillation_5 + [
            StepRecord(6, "s1", "go west", "obs_courtyard")
        ]
        dec_omega3 = h("s1", "go west", omega=3, epsilon=12, history=oscillation_6)
        self.assertTrue(dec_omega3.triggered)
        self.assertEqual(dec_omega3.reason, "multi_step_cycle")
        self.assertEqual(dec_omega3.cycle_length, 2)
        self.assertEqual(dec_omega3.repetitions, 3)

        # Step budget epsilon exhaustion without any cycle
        distinct_steps = [
            StepRecord(i, f"s{i}", f"act_{i}", f"obs_{i}") for i in range(1, 5)
        ]
        budget_dec = h("s4", "act_4", omega=2, epsilon=4, history=distinct_steps)
        self.assertTrue(budget_dec.triggered)
        self.assertEqual(budget_dec.reason, "step_budget_exceeded")

        with self.assertRaises(ValueError):
            h("s0", "act", omega=1, epsilon=5, history=[])
        with self.assertRaises(ValueError):
            h("s0", "act", omega=2, epsilon=0, history=[])

    def test_bounded_memory_fifo_eviction_across_five_failing_trials(self) -> None:
        """Running 5 failing trials with max_reflections=3 retains strictly trials [3, 4, 5]."""
        env = MultiHopQAEnv("observatory_architect")
        buffer = EpisodicReflectionBuffer(max_reflections=3)
        engine = ReflexionEngine(
            env=env,
            actor=_FixedSequenceFailActor(),
            heuristic=FailureHeuristic(omega=2, epsilon=8),
            memory=buffer,
            termination=TerminationController(max_trials=5, stagnation_patience=None),
            enable_reflection=True,
        )

        result = engine.run()
        self.assertFalse(result.solved)
        self.assertEqual(len(result.trials), 5)
        self.assertEqual(result.stop_reason, "max_trials_reached")

        self.assertEqual(buffer.total_added, 5)
        self.assertEqual(buffer.evicted_count, 2)
        self.assertEqual(len(buffer), 3)
        self.assertEqual(buffer.trial_indices(), [3, 4, 5])
        self.assertEqual(
            [entry.trial_index for entry in result.active_reflections], [3, 4, 5]
        )

        formatted = buffer.format_context()
        self.assertNotIn("[Trial 1 Critique", formatted)
        self.assertNotIn("[Trial 2 Critique", formatted)
        self.assertIn("[Trial 3 Critique", formatted)
        self.assertIn("[Trial 4 Critique", formatted)
        self.assertIn("[Trial 5 Critique", formatted)

        retained_avoid = parse_avoid_actions_from_context(formatted)
        self.assertEqual(
            retained_avoid,
            (
                "Finish[wrong_guess_3]",
                "Finish[wrong_guess_4]",
                "Finish[wrong_guess_5]",
            ),
        )

    def test_cross_trial_recovery_textworld_vs_memoryless_baseline(self) -> None:
        """Reflexion hits trap on Trial 1, injects critique, and solves on Trial 2."""
        reflexion_engine = ReflexionEngine(
            env=DeceptiveTextWorldEnv("alchemy_lockbox"),
            actor=DeterministicRuleActor(),
            heuristic=FailureHeuristic(omega=2, epsilon=12),
            memory=EpisodicReflectionBuffer(max_reflections=3),
            termination=TerminationController(max_trials=4, stagnation_patience=2),
            enable_reflection=True,
        )
        refl_res = reflexion_engine.run()

        self.assertTrue(refl_res.solved)
        self.assertEqual(refl_res.stop_reason, "task_solved")
        self.assertEqual(len(refl_res.trials), 2)

        # Trial 1 fell into the shortcut lever cycle
        t1, t2 = refl_res.trials
        self.assertFalse(t1.evaluation.passed)
        self.assertEqual(t1.heuristic_decision.reason, "single_step_cycle")
        self.assertEqual(t1.injected_context, "")

        # Trial 2 received Trial 1 critique, avoided the trap, and solved the task
        self.assertIn("[Trial 1 Critique", t2.injected_context)
        self.assertIn("pull shortcut_lever", t2.injected_context)
        t2_actions = [step.action for step in t2.steps]
        self.assertNotIn("pull shortcut_lever", t2_actions)
        self.assertIn("craft forged_key", t2_actions)
        self.assertEqual(t2_actions[-1], "take ledger")
        self.assertTrue(t2.evaluation.passed)

        # Memoryless baseline repeats the exact trap on Trial 2 and never solves
        baseline_engine = ReflexionEngine(
            env=DeceptiveTextWorldEnv("alchemy_lockbox"),
            actor=DeterministicRuleActor(),
            heuristic=FailureHeuristic(omega=2, epsilon=12),
            memory=EpisodicReflectionBuffer(max_reflections=0),
            termination=TerminationController(max_trials=4, stagnation_patience=2),
            enable_reflection=False,
        )
        base_res = baseline_engine.run()
        self.assertFalse(base_res.solved)
        self.assertGreaterEqual(len(base_res.trials), 2)
        self.assertEqual(
            [s.action for s in base_res.trials[0].steps],
            ["pull shortcut_lever", "pull shortcut_lever"],
        )
        self.assertEqual(
            [s.action for s in base_res.trials[1].steps],
            ["pull shortcut_lever", "pull shortcut_lever"],
        )

    def test_cross_trial_recovery_multihop_qa_scenarios(self) -> None:
        """Reflexion recovers from intermediate-hop dates and missing-entity loops in QA."""
        for scenario, expected_final_action in (
            ("observatory_architect", "Finish[1928]"),
            ("meridian_protocol", "Finish[BLAKE2s]"),
        ):
            with self.subTest(scenario=scenario):
                refl = ReflexionEngine(
                    env=MultiHopQAEnv(scenario),
                    enable_reflection=True,
                ).run()
                self.assertTrue(refl.solved)
                self.assertEqual(len(refl.trials), 2)
                self.assertFalse(refl.trials[0].evaluation.passed)
                self.assertTrue(refl.trials[1].evaluation.passed)
                self.assertEqual(
                    refl.trials[1].steps[-1].action, expected_final_action
                )

                base = ReflexionEngine(
                    env=MultiHopQAEnv(scenario),
                    enable_reflection=False,
                ).run()
                self.assertFalse(base.solved)
                self.assertEqual(
                    [s.action for s in base.trials[0].steps],
                    [s.action for s in base.trials[1].steps],
                )

    def test_multi_reflection_window_required_for_layered_foundry_traps(self) -> None:
        """Capacity-3 memory retains both trap critiques while capacity-1 regresses."""
        cap3 = ReflexionEngine(
            env=DeceptiveTextWorldEnv("labyrinth_foundry"),
            memory=EpisodicReflectionBuffer(max_reflections=3),
            termination=TerminationController(max_trials=4, stagnation_patience=2),
            enable_reflection=True,
        ).run()
        self.assertTrue(cap3.solved)
        self.assertEqual(len(cap3.trials), 3)
        self.assertEqual(cap3.trials[0].heuristic_decision.reason, "multi_step_cycle")
        self.assertEqual(cap3.trials[1].evaluation.outcome_category, "terminal_trap")
        self.assertTrue(cap3.trials[2].evaluation.passed)

        # With max_reflections=1, Trial 2 evicts Trial 1's archway warning, causing regression
        cap1 = ReflexionEngine(
            env=DeceptiveTextWorldEnv("labyrinth_foundry"),
            memory=EpisodicReflectionBuffer(max_reflections=1),
            termination=TerminationController(max_trials=3, stagnation_patience=None),
            enable_reflection=True,
        ).run()
        self.assertFalse(cap1.solved)
        self.assertEqual(cap1.trials[2].heuristic_decision.reason, "multi_step_cycle")

    def test_environment_resets_cleanly_and_stagnation_controller_halts(self) -> None:
        """Environment state resets completely between trials; stagnation stops retries."""
        tw = DeceptiveTextWorldEnv("alchemy_lockbox")
        tw.step("go north")
        tw.step("take raw_iron_bar")
        self.assertIn("raw_iron_bar", tw.state_summary())
        tw.reset()
        self.assertEqual(tw.state_summary(), "room=foyer|inv=[empty]|target=locked")

        qa = MultiHopQAEnv("observatory_architect")
        qa.step("Search[Bellwether Solar Array]")
        self.assertIn("Bellwether Solar Array", qa.state_summary())
        qa.reset()
        self.assertEqual(qa.state_summary(), "article=none|hops=0")

        stagnant_run = ReflexionEngine(
            env=DeceptiveTextWorldEnv("alchemy_lockbox"),
            termination=TerminationController(max_trials=6, stagnation_patience=2),
            enable_reflection=False,
        ).run()
        self.assertFalse(stagnant_run.solved)
        self.assertEqual(stagnant_run.stop_reason, "stagnation")
        self.assertEqual(len(stagnant_run.trials), 3)

    def test_llm_adapter_offline_parsing_and_transport(self) -> None:
        """LLMActor, LLMSelfReflector, and stdlib HTTP clients work without live network."""
        stub = _StubCompletionClient(
            [
                "ACTION: go north",
                '```json\n{"diagnosis": "Shortcut lever is inert.", '
                '"avoid_actions": ["pull shortcut_lever"], '
                '"corrective_plan": "Head north to workshop."}\n```',
            ]
        )
        llm_actor = LLMActor(stub, fallback_on_error=False)
        ctx = ActorContext(
            task_prompt="Craft key",
            env_name="textworld:alchemy_lockbox",
            state_summary="room=foyer|inv=[empty]|target=locked",
            current_observation="Room: foyer",
            available_actions=("pull shortcut_lever", "go north", "go east"),
            trajectory=(),
            reflection_context="",
        )
        self.assertEqual(llm_actor.select_action(ctx), "go north")

        llm_reflector = LLMSelfReflector(stub, fallback_on_error=False)
        entry = llm_reflector.reflect(
            trial_index=1,
            task_prompt="Craft key",
            trajectory=[StepRecord(1, "s0", "pull shortcut_lever", "no change")],
            evaluation=EvaluationSignal(False, 0.0, "cycle_abort", "aborted"),
            heuristic_decision=HeuristicDecision(True, "single_step_cycle", 1, 2),
            memory=EpisodicReflectionBuffer(3),
        )
        self.assertEqual(entry.avoid_actions, ("pull shortcut_lever",))
        self.assertEqual(entry.failure_mode, "single_step_cycle")

        # Anthropic client requires ANTHROPIC_MODEL without hardcoded defaults
        with self.assertRaises(ValueError):
            AnthropicMessagesClient(api_key="test-key", model="")

        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(
                {"choices": [{"message": {"content": "ACTION: go east"}}]}
            ),
        ):
            oa_client = OpenAIChatClient(api_key="test-oa", model="gpt-4o-mini")
            self.assertEqual(oa_client.complete("sys", "usr"), "ACTION: go east")

        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(
                {"content": [{"type": "text", "text": "ACTION: go north"}]}
            ),
        ):
            an_client = AnthropicMessagesClient(
                api_key="test-an", model="custom-model-v1"
            )
            self.assertEqual(an_client.complete("sys", "usr"), "ACTION: go north")

        _, _, label_off = resolve_backends(use_llm=False, env={"OPENAI_API_KEY": "k"})
        self.assertEqual(label_off, "deterministic-offline")
        _, _, label_oa = resolve_backends(
            use_llm=True, env={"OPENAI_API_KEY": "k", "OPENAI_MODEL": "gpt-4o-mini"}
        )
        self.assertEqual(label_oa, "openai:gpt-4o-mini")

    def test_cli_execution_text_and_json_modes(self) -> None:
        """CLI entrypoint runs all 4 benchmark tasks and emits valid text/JSON reports."""
        buf_text = io.StringIO()
        with contextlib.redirect_stdout(buf_text):
            rc_text = cli_main(["--max-trials", "4", "--max-reflections", "3"])
        self.assertEqual(rc_text, 0)
        text_out = buf_text.getvalue()
        self.assertIn("Memoryless = 0/4 (0.0%)", text_out)
        self.assertIn("Verbal Reflexion = 4/4 (100.0%)", text_out)

        buf_json = io.StringIO()
        with contextlib.redirect_stdout(buf_json):
            rc_json = cli_main(["--json"])
        self.assertEqual(rc_json, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertEqual(parsed["backend"], "deterministic-offline")
        self.assertEqual(len(parsed["tasks"]), 4)
        self.assertTrue(
            all(item["verbal_reflexion"]["solved"] for item in parsed["tasks"])
        )
        self.assertTrue(
            all(not item["memoryless"]["solved"] for item in parsed["tasks"])
        )


if __name__ == "__main__":
    unittest.main()
