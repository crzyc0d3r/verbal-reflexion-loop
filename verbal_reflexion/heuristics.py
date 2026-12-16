"""Failure-detection heuristics for aborting unproductive trajectories early.

Implements heuristic ``h(s_t, a_t, Omega, epsilon, history)`` from Shinn et al.
(2023), triggering early trajectory termination and verbal self-reflection when:
1. Repeated identical ``(action, observation)`` cycles of period ``k >= 1`` reach
   repetition threshold ``Omega`` (covering both single-step stalls and k-step
   oscillation loops).
2. Total executed steps in the current trial reach step budget ``epsilon``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class StepRecord:
    """Single interaction step within an episodic trial trajectory."""

    step_index: int
    state_summary: str
    action: str
    observation: str
    reward: float = 0.0
    done: bool = False

    def action_observation_pair(self) -> tuple[str, str]:
        """Normalized ``(action, observation)`` pair used for cycle checks."""
        return (" ".join(self.action.strip().split()), " ".join(self.observation.strip().split()))


@dataclass(frozen=True)
class HeuristicDecision:
    """Result of evaluating failure heuristic ``h`` after step ``t``."""

    triggered: bool
    reason: str = "none"
    cycle_length: int = 0
    repetitions: int = 0
    repeated_pattern: tuple[tuple[str, str], ...] = ()
    detail: str = ""


def h(
    s_t: str,
    a_t: str,
    omega: int,
    epsilon: int,
    history: Sequence[StepRecord],
    *,
    current_observation: str | None = None,
    max_cycle_span: int | None = None,
) -> HeuristicDecision:
    """Evaluate failure-detection heuristic ``h(s_t, a_t, Omega, epsilon, history)``.

    Args:
        s_t: State summary at step ``t``.
        a_t: Action executed at step ``t``.
        omega: Cycle repetition threshold ``Omega`` (must be >= 2).
        epsilon: Maximum step budget ``epsilon`` per trial (must be >= 1).
        history: Recorded trajectory steps. By default, assumed to include step ``t``
            as ``history[-1]``. If ``current_observation`` is supplied, a transient
            step ``(s_t, a_t, current_observation)`` is appended before evaluation.
        current_observation: Optional observation ``o_t`` when ``history`` contains
            only steps ``1..t-1``.
        max_cycle_span: Optional upper bound on cycle length ``k``. When ``None``,
            checks all feasible cycle periods ``1 <= k <= len(history) // omega``.

    Returns:
        ``HeuristicDecision`` describing whether early trial abort should fire.
    """
    if omega < 2:
        raise ValueError(f"omega must be >= 2, got {omega}")
    if epsilon < 1:
        raise ValueError(f"epsilon must be >= 1, got {epsilon}")
    if max_cycle_span is not None and max_cycle_span < 1:
        raise ValueError(f"max_cycle_span must be >= 1 when set, got {max_cycle_span}")

    effective_history = list(history)
    if current_observation is not None:
        effective_history.append(
            StepRecord(
                step_index=len(effective_history) + 1,
                state_summary=s_t,
                action=a_t,
                observation=current_observation,
            )
        )

    total_steps = len(effective_history)
    if total_steps == 0:
        return HeuristicDecision(
            triggered=False,
            reason="none",
            detail="Trajectory is empty.",
        )

    pairs = [step.action_observation_pair() for step in effective_history]
    max_k = total_steps // omega
    if max_cycle_span is not None:
        max_k = min(max_k, max_cycle_span)

    # Search minimal period k first so repeated single-step stalls are never
    # misclassified as k=2 or k=3 harmonics.
    for k in range(1, max_k + 1):
        pattern = tuple(pairs[-k:])
        repetitions = 1
        while total_steps >= (repetitions + 1) * k:
            start = total_steps - (repetitions + 1) * k
            end = total_steps - repetitions * k
            if tuple(pairs[start:end]) == pattern:
                repetitions += 1
            else:
                break

        if repetitions >= omega:
            reason = "single_step_cycle" if k == 1 else "multi_step_cycle"
            actions_preview = " -> ".join(act for act, _ in pattern)
            return HeuristicDecision(
                triggered=True,
                reason=reason,
                cycle_length=k,
                repetitions=repetitions,
                repeated_pattern=pattern,
                detail=(
                    f"Detected {k}-step (action, observation) cycle [{actions_preview}] "
                    f"repeated {repetitions} times (threshold Omega={omega}) at step {total_steps}."
                ),
            )

    if total_steps >= epsilon:
        return HeuristicDecision(
            triggered=True,
            reason="step_budget_exceeded",
            cycle_length=0,
            repetitions=0,
            repeated_pattern=(),
            detail=(
                f"Step count {total_steps} reached trial step budget "
                f"epsilon={epsilon} without task completion."
            ),
        )

    return HeuristicDecision(
        triggered=False,
        reason="none",
        detail=f"Within bounds at step {total_steps}/{epsilon}.",
    )


evaluate_failure_heuristic = h


class FailureHeuristic:
    """Configurable wrapper around ``h(s_t, a_t, Omega, epsilon, history)``."""

    def __init__(
        self,
        omega: int = 2,
        epsilon: int = 12,
        max_cycle_span: int | None = None,
    ) -> None:
        if omega < 2:
            raise ValueError(f"omega must be >= 2, got {omega}")
        if epsilon < 1:
            raise ValueError(f"epsilon must be >= 1, got {epsilon}")
        if max_cycle_span is not None and max_cycle_span < 1:
            raise ValueError(f"max_cycle_span must be >= 1 when set, got {max_cycle_span}")
        self.omega = omega
        self.epsilon = epsilon
        self.max_cycle_span = max_cycle_span

    def evaluate(
        self,
        s_t: str,
        a_t: str,
        history: Sequence[StepRecord],
        *,
        current_observation: str | None = None,
    ) -> HeuristicDecision:
        """Evaluate heuristic ``h`` on the supplied trajectory history."""
        return h(
            s_t=s_t,
            a_t=a_t,
            omega=self.omega,
            epsilon=self.epsilon,
            history=history,
            current_observation=current_observation,
            max_cycle_span=self.max_cycle_span,
        )

    def __call__(
        self,
        s_t: str,
        a_t: str,
        history: Sequence[StepRecord],
        *,
        current_observation: str | None = None,
    ) -> HeuristicDecision:
        return self.evaluate(
            s_t=s_t,
            a_t=a_t,
            history=history,
            current_observation=current_observation,
        )
