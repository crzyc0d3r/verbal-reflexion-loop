"""Command-line benchmark comparing memoryless retries vs verbal reflexion."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from typing import Callable, Sequence

from .engine import (
    DeceptiveTextWorldEnv,
    Environment,
    MultiHopQAEnv,
    ReflexionEngine,
    RunResult,
    TerminationController,
    TrajectoryEvaluator,
)
from .heuristics import FailureHeuristic
from .llm_adapter import resolve_backends
from .memory import EpisodicReflectionBuffer


def build_benchmark_suite() -> list[tuple[str, Callable[[], Environment]]]:
    """Return deterministic offline benchmark environments."""
    return [
        (
            "textworld:alchemy_lockbox",
            lambda: DeceptiveTextWorldEnv("alchemy_lockbox"),
        ),
        (
            "textworld:labyrinth_foundry",
            lambda: DeceptiveTextWorldEnv("labyrinth_foundry"),
        ),
        (
            "multihop_qa:observatory_architect",
            lambda: MultiHopQAEnv("observatory_architect"),
        ),
        (
            "multihop_qa:meridian_protocol",
            lambda: MultiHopQAEnv("meridian_protocol"),
        ),
    ]


def run_comparison(
    *,
    max_trials: int = 4,
    max_reflections: int = 3,
    omega: int = 2,
    epsilon: int = 12,
    stagnation_patience: int | None = 2,
    use_llm: bool = False,
) -> tuple[str, list[tuple[RunResult, RunResult]]]:
    """Run memoryless baseline vs verbal reflexion across all benchmark tasks."""
    actor, reflector, backend_label = resolve_backends(use_llm=use_llm)
    pairs: list[tuple[RunResult, RunResult]] = []

    for _, env_factory in build_benchmark_suite():
        baseline_engine = ReflexionEngine(
            env=env_factory(),
            actor=actor,
            evaluator=TrajectoryEvaluator(),
            reflector=reflector,
            heuristic=FailureHeuristic(omega=omega, epsilon=epsilon),
            memory=EpisodicReflectionBuffer(max_reflections=0),
            termination=TerminationController(
                max_trials=max_trials, stagnation_patience=stagnation_patience
            ),
            enable_reflection=False,
        )
        baseline_res = baseline_engine.run()

        reflexion_engine = ReflexionEngine(
            env=env_factory(),
            actor=actor,
            evaluator=TrajectoryEvaluator(),
            reflector=reflector,
            heuristic=FailureHeuristic(omega=omega, epsilon=epsilon),
            memory=EpisodicReflectionBuffer(max_reflections=max_reflections),
            termination=TerminationController(
                max_trials=max_trials, stagnation_patience=stagnation_patience
            ),
            enable_reflection=True,
        )
        reflexion_res = reflexion_engine.run()
        pairs.append((baseline_res, reflexion_res))

    return backend_label, pairs


def _format_report(
    backend_label: str,
    pairs: Sequence[tuple[RunResult, RunResult]],
    *,
    omega: int,
    epsilon: int,
    max_reflections: int,
    max_trials: int,
    verbose: bool,
) -> str:
    lines: list[str] = []
    lines.append("=" * 86)
    lines.append("Verbal Reflexion Loop vs Memoryless Multi-Trial Baseline")
    lines.append(
        f"Config: backend={backend_label} | Omega={omega} | epsilon={epsilon} | "
        f"max_reflections={max_reflections} | max_trials={max_trials}"
    )
    lines.append("=" * 86)
    header = (
        f"{'Task':<35} | {'Memoryless Baseline':<22} | {'Verbal Reflexion':<22}"
    )
    lines.append(header)
    lines.append("-" * 86)

    base_solved = 0
    refl_solved = 0
    for base, refl in pairs:
        if base.solved:
            base_solved += 1
        if refl.solved:
            refl_solved += 1

        base_tag = (
            f"{'PASS' if base.solved else 'FAIL'} "
            f"(T={len(base.trials)}, {base.stop_reason}, {base.total_steps}st)"
        )
        refl_tag = (
            f"{'PASS' if refl.solved else 'FAIL'} "
            f"(T={len(refl.trials)}, mem={len(refl.active_reflections)}, {refl.total_steps}st)"
        )
        lines.append(f"{refl.task_name:<35} | {base_tag:<22} | {refl_tag:<22}")

    lines.append("-" * 86)
    total = max(1, len(pairs))
    lines.append(
        f"Aggregate Pass Rate: Memoryless = {base_solved}/{len(pairs)} "
        f"({100.0 * base_solved / total:.1f}%) | "
        f"Verbal Reflexion = {refl_solved}/{len(pairs)} "
        f"({100.0 * refl_solved / total:.1f}%)"
    )
    lines.append("=" * 86)

    lines.append("\nEpisodic Critique Progression (Verbal Reflexion):")
    for _, refl in pairs:
        lines.append(f"\n[{refl.task_name}] {refl.task_prompt}")
        for trial in refl.trials:
            status = "SOLVED" if trial.evaluation.passed else trial.evaluation.outcome_category
            lines.append(
                f"  Trial {trial.trial_index}: {status} "
                f"(steps={len(trial.steps)}, score={trial.evaluation.score:.2f})"
            )
            if verbose:
                for step in trial.steps:
                    lines.append(
                        f"    step {step.step_index}: {step.action} -> {step.observation}"
                    )
            if trial.reflection is not None:
                avoid_txt = ", ".join(trial.reflection.avoid_actions) or "none"
                lines.append(f"    -> Critique: {trial.reflection.diagnosis}")
                lines.append(f"    -> Avoid: [{avoid_txt}]")
                lines.append(f"    -> Plan:  {trial.reflection.corrective_plan}")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verbal_reflexion",
        description=(
            "Compare memoryless retries vs Actor-Evaluator-Self-Reflection "
            "across deceptive text-world and multi-hop QA tasks."
        ),
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=4,
        help="Maximum episodic trials per task (default: 4).",
    )
    parser.add_argument(
        "--max-reflections",
        type=int,
        default=3,
        help="Bounded FIFO episodic critique buffer size (default: 3).",
    )
    parser.add_argument(
        "--omega",
        type=int,
        default=2,
        help="Repetition cycle threshold Omega for heuristic h (default: 2).",
    )
    parser.add_argument(
        "--epsilon",
        type=int,
        default=12,
        help="Per-trial step budget epsilon for heuristic h (default: 12).",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help=(
            "Enable stdlib urllib LLM adapter if OPENAI_API_KEY or "
            "ANTHROPIC_API_KEY (+ ANTHROPIC_MODEL) is set."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON benchmark summary.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print step-by-step action/observation trajectories.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    backend_label, pairs = run_comparison(
        max_trials=args.max_trials,
        max_reflections=args.max_reflections,
        omega=args.omega,
        epsilon=args.epsilon,
        use_llm=args.use_llm,
    )

    if args.as_json:
        payload = {
            "backend": backend_label,
            "config": {
                "max_trials": args.max_trials,
                "max_reflections": args.max_reflections,
                "omega": args.omega,
                "epsilon": args.epsilon,
            },
            "tasks": [
                {
                    "task_name": refl.task_name,
                    "memoryless": asdict(base),
                    "verbal_reflexion": asdict(refl),
                }
                for base, refl in pairs
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    report = _format_report(
        backend_label=backend_label,
        pairs=pairs,
        omega=args.omega,
        epsilon=args.epsilon,
        max_reflections=args.max_reflections,
        max_trials=args.max_trials,
        verbose=args.verbose,
    )
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
