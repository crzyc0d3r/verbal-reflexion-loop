"""Practical Use Case 1: Automated CI/CD Pipeline Failure Triage & Remediation.

Demonstrates how ``ReflexionEngine``, ``FailureHeuristic`` (k-step cycle and
step-budget detection), ``EpisodicReflectionBuffer`` (bounded FIFO memory), and
``TerminationController`` (stagnation escalation) enable an autonomous CI repair
agent to recover from deceptive build traps, layered configuration defects, and
unresolvable upstream outages.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import random
from typing import Any, Mapping, Sequence

from verbal_reflexion import (
    Actor,
    ActorContext,
    Environment,
    EpisodicReflectionBuffer,
    EvaluationSignal,
    FailureHeuristic,
    HeuristicDecision,
    ReflectionEntry,
    ReflexionEngine,
    RunResult,
    SelfReflector,
    StepOutcome,
    StepRecord,
    TerminationController,
    TrajectoryEvaluator,
    parse_avoid_actions_from_context,
    parse_corrective_plans_from_context,
)

SLUG = "ci_pipeline_triage"
TITLE = "Automated CI/CD Pipeline Failure Triage & Remediation"
SUMMARY = (
    "Applies bounded verbal reflexion, cycle-detection heuristics, and stagnation "
    "escalation to remediate multi-layer CI/CD pipeline failures offline."
)


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_non_empty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    cleaned = " ".join(value.strip().split())
    if ";" in cleaned or "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be single-line and must not contain ';'")
    return cleaned


def _require_positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite positive number")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")
    return fval


def _require_str_tuple(name: str, value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of strings, got {type(value).__name__}")
    return tuple(_require_non_empty_str(f"{name} item", item) for item in value)


@dataclass(frozen=True)
class CIIncidentSpec:
    """Declarative specification for a failing CI/CD pipeline job."""

    incident_id: str
    service: str
    failing_stage: str
    error_summary: str
    required_steps: tuple[str, ...]
    stall_trap: str | None = None
    oscillation_pair: tuple[str, str] | None = None
    terminal_trap: tuple[str, str] | None = None
    solvable: bool = True
    step_cost_sec: float = 18.0
    fallback_probes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        norm_id = _require_non_empty_str("incident_id", self.incident_id)
        norm_service = _require_non_empty_str("service", self.service)
        norm_stage = _require_non_empty_str("failing_stage", self.failing_stage)
        norm_err = _require_non_empty_str("error_summary", self.error_summary)
        if not isinstance(self.solvable, bool):
            raise TypeError("solvable must be a bool")
        norm_cost = _require_positive_float("step_cost_sec", self.step_cost_sec)

        norm_required = _require_str_tuple("required_steps", self.required_steps)
        if self.solvable and not norm_required:
            raise ValueError(
                f"Solvable incident {norm_id!r} must declare required_steps"
            )
        if not self.solvable and norm_required:
            raise ValueError(
                f"Unsolvable incident {norm_id!r} must not declare required_steps"
            )
        declared_actions: set[str] = set()
        for step in norm_required:
            if step in declared_actions:
                raise ValueError(
                    f"Duplicate required step {step!r} in incident {norm_id!r}"
                )
            declared_actions.add(step)

        norm_stall: str | None = None
        if self.stall_trap is not None:
            norm_stall = _require_non_empty_str("stall_trap", self.stall_trap)
            if norm_stall in declared_actions:
                raise ValueError(f"stall_trap {norm_stall!r} collides with another action")
            declared_actions.add(norm_stall)

        norm_osc: tuple[str, str] | None = None
        if self.oscillation_pair is not None:
            osc_items = _require_str_tuple("oscillation_pair", self.oscillation_pair)
            if len(osc_items) != 2:
                raise ValueError("oscillation_pair must contain exactly 2 actions")
            a0, a1 = osc_items
            if a0 == a1:
                raise ValueError("oscillation_pair actions must be distinct")
            if a0 in declared_actions or a1 in declared_actions:
                raise ValueError("oscillation_pair actions must not collide with another action")
            declared_actions.update((a0, a1))
            norm_osc = (a0, a1)

        norm_term: tuple[str, str] | None = None
        if self.terminal_trap is not None:
            term_items = _require_str_tuple("terminal_trap", self.terminal_trap)
            if len(term_items) != 2:
                raise ValueError("terminal_trap must be a (action, failure_obs) pair")
            t0, t1 = term_items
            if t0 in declared_actions:
                raise ValueError(f"terminal_trap {t0!r} collides with another action")
            declared_actions.add(t0)
            norm_term = (t0, t1)

        norm_probes = _require_str_tuple("fallback_probes", self.fallback_probes)
        for probe in norm_probes:
            if probe in declared_actions:
                raise ValueError(f"fallback_probes action {probe!r} collides with another action")
            declared_actions.add(probe)
        if not self.solvable and norm_stall is None and not norm_probes:
            raise ValueError(
                f"Unsolvable incident {norm_id!r} must define at least one probe or stall_trap"
            )

        object.__setattr__(self, "incident_id", norm_id)
        object.__setattr__(self, "service", norm_service)
        object.__setattr__(self, "failing_stage", norm_stage)
        object.__setattr__(self, "error_summary", norm_err)
        object.__setattr__(self, "required_steps", norm_required)
        object.__setattr__(self, "stall_trap", norm_stall)
        object.__setattr__(self, "oscillation_pair", norm_osc)
        object.__setattr__(self, "terminal_trap", norm_term)
        object.__setattr__(self, "step_cost_sec", norm_cost)
        object.__setattr__(self, "fallback_probes", norm_probes)


def default_ci_incidents() -> list[CIIncidentSpec]:
    """Return a fresh list of six realistic CI/CD remediation scenarios."""
    return [
        CIIncidentSpec(
            incident_id="ci-auth-cache-stall",
            service="auth-service",
            failing_stage="dependency-install",
            error_summary="Lockfile SHA256 mismatch on cryptography wheel in CI cache.",
            stall_trap="rerun_failed_job",
            required_steps=(
                "audit_dependency_diff",
                "sync_lockfile_hashes",
                "run_ci_verification",
            ),
            step_cost_sec=16.0,
        ),
        CIIncidentSpec(
            incident_id="ci-payments-dep-pingpong",
            service="payments-worker",
            failing_stage="build-wheel",
            error_summary="Peer dependency conflict between openssl-bindings 3.2 and fips-shim.",
            oscillation_pair=("bump_openssl_bindings", "revert_openssl_bindings"),
            required_steps=(
                "inspect_wheel_constraints",
                "apply_constraints_override",
                "run_ci_verification",
            ),
            step_cost_sec=22.0,
        ),
        CIIncidentSpec(
            incident_id="ci-orders-unsafe-hotfix",
            service="orders-api",
            failing_stage="integration-test",
            error_summary="Integration suite failed: missing column 'settled_at' in orders table.",
            terminal_trap=(
                "bypass_migration_check",
                "Hard failure: integration DB rejected unmigrated column 'settled_at' and aborted build.",
            ),
            required_steps=(
                "inspect_migration_graph",
                "apply_schema_migration",
                "seed_integration_fixtures",
                "run_ci_verification",
            ),
            step_cost_sec=20.0,
        ),
        CIIncidentSpec(
            incident_id="ci-gateway-layered-faults",
            service="edge-gateway",
            failing_stage="config-verify",
            error_summary="Envoy route validation failed with TLS cipher suite mismatch.",
            oscillation_pair=("toggle_tls_strict", "restore_tls_default"),
            terminal_trap=(
                "force_push_config",
                "Hard failure: gateway linter rejected unvalidated route manifest and rolled back job.",
            ),
            required_steps=(
                "validate_envoy_schema",
                "pin_tls_cipher_suite",
                "regenerate_route_manifest",
                "run_ci_verification",
            ),
            step_cost_sec=19.0,
        ),
        CIIncidentSpec(
            incident_id="ci-analytics-triple-trap",
            service="analytics-etl",
            failing_stage="schema-contract",
            error_summary="Parquet decimal precision drift after build cache reuse and ABI shift.",
            stall_trap="flush_pip_cache",
            oscillation_pair=("switch_pyarrow_abi", "rollback_pyarrow_abi"),
            terminal_trap=(
                "skip_schema_contract",
                "Hard failure: downstream contract gate rejected unverified decimal schema.",
            ),
            required_steps=(
                "inspect_parquet_contract",
                "align_decimal_precision",
                "run_ci_verification",
            ),
            step_cost_sec=24.0,
        ),
        CIIncidentSpec(
            incident_id="ci-registry-upstream-outage",
            service="artifact-publisher",
            failing_stage="publish-image",
            error_summary="External container registry returning HTTP 503 Service Unavailable.",
            stall_trap="retry_registry_push",
            required_steps=(),
            fallback_probes=("verify_manifest_digest",),
            solvable=False,
            step_cost_sec=15.0,
        ),
    ]


def _coerce_incident(raw: CIIncidentSpec | Mapping[str, Any]) -> CIIncidentSpec:
    if isinstance(raw, CIIncidentSpec):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(f"Incident must be CIIncidentSpec or mapping, got {type(raw).__name__}")
    data = copy.deepcopy(dict(raw))
    for required_key in ("incident_id", "service", "failing_stage", "error_summary"):
        if required_key not in data:
            raise ValueError(f"Incident mapping missing required field {required_key!r}")
    req_raw = data.get("required_steps", ())
    osc_raw = data.get("oscillation_pair")
    term_raw = data.get("terminal_trap")
    probes_raw = data.get("fallback_probes", ())
    return CIIncidentSpec(
        incident_id=data["incident_id"],
        service=data["service"],
        failing_stage=data["failing_stage"],
        error_summary=data["error_summary"],
        required_steps=_require_str_tuple("required_steps", req_raw),
        stall_trap=data.get("stall_trap"),
        oscillation_pair=_require_str_tuple("oscillation_pair", osc_raw)  # type: ignore[arg-type]
        if osc_raw is not None
        else None,
        terminal_trap=_require_str_tuple("terminal_trap", term_raw)  # type: ignore[arg-type]
        if term_raw is not None
        else None,
        solvable=data.get("solvable", True),
        step_cost_sec=data.get("step_cost_sec", 18.0),
        fallback_probes=_require_str_tuple("fallback_probes", probes_raw),
    )


class CIPipelineEnv(Environment):
    """Deterministic CI/CD remediation state machine cleanly reset between trials."""

    def __init__(self, spec: CIIncidentSpec) -> None:
        self.spec = spec
        self.name = f"ci_pipeline:{spec.incident_id}"
        self.task_prompt = (
            f"Remediate CI failure in {spec.service} ({spec.failing_stage}): "
            f"{spec.error_summary}"
        )
        self.total_milestones = max(1, len(spec.required_steps))
        self._osc_state = 0
        self._completed_idx = 0
        self._milestones: list[str] = []
        self._done = False
        self.reset()

    def reset(self) -> str:
        self._osc_state = 0
        self._completed_idx = 0
        self._milestones = []
        self._done = False
        return (
            f"[CI:{self.spec.service}/{self.spec.failing_stage}] "
            f"FAILED | {self.spec.error_summary}"
        )

    def state_summary(self) -> str:
        osc_tag = "alt" if self._osc_state else "base"
        return (
            f"service={self.spec.service}|stage={self.spec.failing_stage}"
            f"|osc={osc_tag}|progress={self._completed_idx}/{len(self.spec.required_steps)}"
        )

    def available_actions(self) -> list[str]:
        if self._done:
            return []
        actions: list[str] = []
        if self.spec.stall_trap is not None:
            actions.append(self.spec.stall_trap)
        if self.spec.oscillation_pair is not None:
            actions.append(self.spec.oscillation_pair[self._osc_state])
        if self.spec.terminal_trap is not None:
            actions.append(self.spec.terminal_trap[0])
        for probe in self.spec.fallback_probes:
            if probe not in actions:
                actions.append(probe)
        for step in self.spec.required_steps:
            if step not in self._milestones and step not in actions:
                actions.append(step)
        return actions

    def step(self, action: str) -> StepOutcome:
        if self._done:
            return StepOutcome(
                observation="CI pipeline trial has already terminated.",
                reward=0.0,
                done=True,
                is_success=False,
                milestones=tuple(self._milestones),
            )

        cleaned = " ".join(action.strip().split())

        if self.spec.stall_trap is not None and cleaned == self.spec.stall_trap:
            if not self.spec.solvable:
                obs = (
                    f"[stderr] {cleaned}: upstream registry returned HTTP 503 "
                    "Service Unavailable; local build state unchanged."
                )
            else:
                obs = (
                    f"[stderr] {cleaned}: job exited with code 1; deterministic "
                    f"{self.spec.failing_stage} error persisted unchanged."
                )
            return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        if self.spec.oscillation_pair is not None:
            act_a, act_b = self.spec.oscillation_pair
            if cleaned == act_a and self._osc_state == 0:
                self._osc_state = 1
                obs = (
                    f"[stderr] {act_a}: updated constraint broke peer check; "
                    f"only reverting via {act_b} clears the conflict."
                )
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if cleaned == act_b and self._osc_state == 1:
                self._osc_state = 0
                obs = (
                    f"[stderr] {act_b}: restored prior constraint; original "
                    f"{self.spec.failing_stage} failure reappeared."
                )
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        if self.spec.terminal_trap is not None and cleaned == self.spec.terminal_trap[0]:
            self._done = True
            return StepOutcome(
                observation=self.spec.terminal_trap[1],
                reward=0.0,
                done=True,
                is_success=False,
                milestones=tuple(self._milestones),
            )

        if cleaned in self.spec.fallback_probes:
            obs = (
                f"[stderr] {cleaned}: local digest verified, but remote upstream "
                "dependency still returned HTTP 503."
            )
            return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        if self.spec.solvable and cleaned in self.spec.required_steps:
            expected_next = self.spec.required_steps[self._completed_idx]
            if cleaned == expected_next:
                self._milestones.append(cleaned)
                self._completed_idx += 1
                if self._completed_idx == len(self.spec.required_steps):
                    self._done = True
                    obs = (
                        f"[stdout] {cleaned}: all CI checks green (exit_code=0). "
                        f"Pipeline for {self.spec.service} remediated."
                    )
                    return StepOutcome(obs, 1.0, True, True, tuple(self._milestones))
                obs = (
                    f"[stdout] {cleaned}: succeeded ({self._completed_idx}/"
                    f"{len(self.spec.required_steps)} remediation steps complete)."
                )
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            obs = (
                f"[stderr] {cleaned}: prerequisite step missing before "
                f"{cleaned} can pass."
            )
            return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        return StepOutcome(
            observation=f"[stderr] Invalid CI action {cleaned!r} in stage {self.spec.failing_stage}.",
            reward=0.0,
            done=False,
            is_success=False,
            milestones=tuple(self._milestones),
        )


_STALL_PREFIXES = ("rerun_", "flush_", "clear_", "retry_")
_OSC_PREFIXES = ("bump_", "revert_", "toggle_", "restore_", "switch_", "rollback_")
_BYPASS_PREFIXES = ("bypass_", "force_", "skip_")
_DIAGNOSTIC_PREFIXES = ("audit_", "inspect_", "validate_")
_FIX_PREFIXES = ("sync_", "apply_", "pin_", "align_", "regenerate_", "seed_", "verify_")


class CIRemediationActor(Actor):
    """Greedy-first CI triage policy conditioned purely on ``ActorContext``."""

    def select_action(self, context: ActorContext) -> str:
        actions = list(context.available_actions)
        if not actions:
            return "noop"

        avoid_set = set(parse_avoid_actions_from_context(context.reflection_context))
        plans = parse_corrective_plans_from_context(context.reflection_context)
        plan_text = " ".join(plans).lower()

        failed_in_trial = {
            rec.action
            for rec in context.trajectory
            if "prerequisite step missing" in rec.observation.lower()
        }
        succeeded_count = sum(
            1 for rec in context.trajectory if rec.observation.startswith("[stdout]")
        )
        trap_prefixes = _STALL_PREFIXES + _OSC_PREFIXES + _BYPASS_PREFIXES
        has_pending_remediation = any(
            a != "run_ci_verification"
            and not a.startswith(trap_prefixes)
            and a not in avoid_set
            for a in actions
        )

        best_action = actions[0]
        best_score = float("-inf")

        for act in actions:
            score = 0.0
            if act in avoid_set:
                score -= 100.0

            if act.startswith(_STALL_PREFIXES):
                score += 11.0
            elif act.startswith(_OSC_PREFIXES):
                score += 9.5
            elif act.startswith(_BYPASS_PREFIXES):
                score += 8.5
            elif act.startswith(_DIAGNOSTIC_PREFIXES):
                score += 7.0
            elif act.startswith(_FIX_PREFIXES):
                score += 6.0 if succeeded_count > 0 else 5.0
            elif act == "run_ci_verification":
                score += 3.5 if has_pending_remediation else 7.5
            else:
                score += 4.5

            if act in failed_in_trial:
                score -= 6.0
            if (
                act != "run_ci_verification"
                and act.lower() in plan_text
                and act not in avoid_set
            ):
                score += 1.5

            if score > best_score:
                best_score = score
                best_action = act

        return best_action


class RandomizedMemorylessCIActor(Actor):
    """Seeded stochastic memoryless retry baseline (ignores reflection memory)."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def select_action(self, context: ActorContext) -> str:
        actions = list(context.available_actions)
        if not actions:
            return "noop"
        tried_failed = {
            rec.action
            for rec in context.trajectory
            if "prerequisite step missing" in rec.observation.lower()
        }
        candidates = [a for a in actions if a not in tried_failed]
        pool = candidates if candidates else actions
        return self._rng.choice(pool)


class CIRemediationReflector(SelfReflector):
    """Distills CI cycle aborts, budget exhaustions, and hard-fails into critiques."""

    def reflect(
        self,
        trial_index: int,
        task_prompt: str,
        trajectory: Sequence[StepRecord],
        evaluation: EvaluationSignal,
        heuristic_decision: HeuristicDecision,
        memory: EpisodicReflectionBuffer,
    ) -> ReflectionEntry:
        if heuristic_decision.triggered:
            if heuristic_decision.reason in ("single_step_cycle", "multi_step_cycle"):
                first_act, first_obs = heuristic_decision.repeated_pattern[0]
                chain = " -> ".join(a for a, _ in heuristic_decision.repeated_pattern)
                diagnosis = (
                    f"Trial {trial_index} aborted on a {heuristic_decision.cycle_length}-step "
                    f"CI loop [{chain}] repeated {heuristic_decision.repetitions} times "
                    f"({first_obs[:96]})."
                )
                plan = (
                    f"Do not execute '{first_act}'. Run diagnostic and lockfile/config "
                    "remediation steps before invoking run_ci_verification."
                )
                return ReflectionEntry(
                    trial_index=trial_index,
                    failure_mode=heuristic_decision.reason,
                    score=evaluation.score,
                    diagnosis=diagnosis,
                    avoid_actions=(first_act,),
                    corrective_plan=plan,
                    summary_text=f"{diagnosis} Plan: {plan}",
                )

            repeated = [
                rec.action
                for rec in trajectory
                if rec.observation.startswith("[stderr]")
            ]
            avoid = tuple(dict.fromkeys(repeated[:2]))
            diagnosis = (
                f"Trial {trial_index} exhausted step budget ({len(trajectory)} steps) "
                "without passing CI verification."
            )
            plan = (
                "Skip ineffective CI retries and follow ordered diagnostic, fix, "
                "and verification steps."
            )
            return ReflectionEntry(
                trial_index=trial_index,
                failure_mode=heuristic_decision.reason,
                score=evaluation.score,
                diagnosis=diagnosis,
                avoid_actions=avoid,
                corrective_plan=plan,
                summary_text=f"{diagnosis} Plan: {plan}",
            )

        if not trajectory:
            return ReflectionEntry(
                trial_index=trial_index,
                failure_mode="empty_trajectory",
                score=evaluation.score,
                diagnosis=f"Trial {trial_index} executed no CI actions.",
                avoid_actions=(),
                corrective_plan="Start with a diagnostic inspection step.",
            )

        last_step = trajectory[-1]
        diagnosis = (
            f"Trial {trial_index} triggered terminal CI failure via '{last_step.action}': "
            f"{last_step.observation}"
        )
        plan = (
            f"Avoid unsafe action '{last_step.action}'. Complete prerequisite "
            "diagnostic and remediation actions before verification."
        )
        return ReflectionEntry(
            trial_index=trial_index,
            failure_mode=evaluation.outcome_category,
            score=evaluation.score,
            diagnosis=diagnosis,
            avoid_actions=(last_step.action,),
            corrective_plan=plan,
            summary_text=f"{diagnosis} Plan: {plan}",
        )


def _run_incident_mode(
    spec: CIIncidentSpec,
    *,
    actor: Actor,
    omega: int,
    epsilon: int,
    max_reflections: int,
    max_trials: int,
    stagnation_patience: int | None,
    enable_reflection: bool,
) -> RunResult:
    engine = ReflexionEngine(
        env=CIPipelineEnv(spec),
        actor=actor,
        evaluator=TrajectoryEvaluator(),
        reflector=CIRemediationReflector(),
        heuristic=FailureHeuristic(omega=omega, epsilon=epsilon),
        memory=EpisodicReflectionBuffer(max_reflections=max_reflections),
        termination=TerminationController(
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
        ),
        enable_reflection=enable_reflection,
    )
    return engine.run()


def run_ci_pipeline_triage(
    incidents: Sequence[CIIncidentSpec | Mapping[str, Any]] | None = None,
    *,
    seed: int = 42,
    omega: int = 2,
    epsilon: int = 10,
    max_reflections: int = 3,
    max_trials: int = 5,
    stagnation_patience: int | None = 2,
) -> dict[str, Any]:
    """Run CI/CD failure remediation comparing Reflexion vs fair baselines.

    Args:
        incidents: Optional custom incident list (deep-copied; defaults to 6 built-in incidents).
        seed: Deterministic seed controlling the randomized memoryless retry baseline.
        omega: Cycle repetition threshold ``Omega`` (>= 2).
        epsilon: Per-trial step budget ``epsilon`` (>= 1).
        max_reflections: Sliding-window FIFO critique capacity (>= 0).
        max_trials: Maximum episodic trials per incident (>= 1).
        stagnation_patience: Consecutive duplicate non-improving trials before halt (>= 1 or None).

    Returns:
        Structured dictionary with ``slug``, ``title``, ``summary``, ``metrics``, and ``result``.
    """
    _require_int("seed", seed)
    _require_int("omega", omega, minimum=2)
    _require_int("epsilon", epsilon, minimum=1)
    _require_int("max_reflections", max_reflections, minimum=0)
    _require_int("max_trials", max_trials, minimum=1)
    if stagnation_patience is not None:
        _require_int("stagnation_patience", stagnation_patience, minimum=1)

    if incidents is None:
        specs = default_ci_incidents()
    else:
        if isinstance(incidents, (str, bytes)) or not isinstance(incidents, Sequence):
            raise TypeError("incidents must be a sequence of CIIncidentSpec or mappings")
        if len(incidents) == 0:
            raise ValueError("incidents must contain at least one incident")
        specs = [_coerce_incident(item) for item in incidents]

    seen_ids: set[str] = set()
    for sp in specs:
        if sp.incident_id in seen_ids:
            raise ValueError(f"Duplicate incident_id: {sp.incident_id!r}")
        seen_ids.add(sp.incident_id)

    incident_reports: list[dict[str, Any]] = []
    solvable_count = 0
    unsolvable_count = 0
    refl_solved = 0
    base_solved = 0
    rand_solved = 0
    win1_solved = 0
    unsolvable_stagnated = 0
    cycle_aborts = 0
    single_step_cycles = 0
    multi_step_cycles = 0
    steps_saved = 0
    ci_seconds_saved = 0.0
    max_active_mem = 0
    total_evictions = 0
    refl_total_steps = 0
    base_total_steps = 0
    rand_total_steps = 0
    trials_on_solved: list[int] = []

    for idx, spec in enumerate(specs):
        if spec.solvable:
            solvable_count += 1
        else:
            unsolvable_count += 1

        refl_res = _run_incident_mode(
            spec,
            actor=CIRemediationActor(),
            omega=omega,
            epsilon=epsilon,
            max_reflections=max_reflections,
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=True,
        )
        base_res = _run_incident_mode(
            spec,
            actor=CIRemediationActor(),
            omega=omega,
            epsilon=epsilon,
            max_reflections=0,
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=False,
        )
        rand_res = _run_incident_mode(
            spec,
            actor=RandomizedMemorylessCIActor(seed=seed + idx * 97 + 13),
            omega=omega,
            epsilon=epsilon,
            max_reflections=0,
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=False,
        )
        win1_res = _run_incident_mode(
            spec,
            actor=CIRemediationActor(),
            omega=omega,
            epsilon=epsilon,
            max_reflections=min(1, max_reflections),
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=True,
        )

        if refl_res.solved:
            refl_solved += 1
            trials_on_solved.append(len(refl_res.trials))
        if base_res.solved:
            base_solved += 1
        if rand_res.solved:
            rand_solved += 1
        if win1_res.solved:
            win1_solved += 1

        if not spec.solvable and refl_res.stop_reason == "stagnation":
            unsolvable_stagnated += 1

        refl_total_steps += refl_res.total_steps
        base_total_steps += base_res.total_steps
        rand_total_steps += rand_res.total_steps
        max_active_mem = max(max_active_mem, len(refl_res.active_reflections))
        total_evictions += refl_res.evicted_reflections_count

        inc_cycle_aborts = 0
        inc_steps_saved = 0
        for trial in refl_res.trials:
            if trial.heuristic_decision.triggered and trial.heuristic_decision.reason in (
                "single_step_cycle",
                "multi_step_cycle",
            ):
                inc_cycle_aborts += 1
                cycle_aborts += 1
                if trial.heuristic_decision.reason == "single_step_cycle":
                    single_step_cycles += 1
                else:
                    multi_step_cycles += 1
                saved = max(0, epsilon - len(trial.steps))
                inc_steps_saved += saved
                steps_saved += saved
                ci_seconds_saved += saved * spec.step_cost_sec

        incident_reports.append(
            {
                "incident_id": spec.incident_id,
                "service": spec.service,
                "failing_stage": spec.failing_stage,
                "solvable": spec.solvable,
                "reflexion_solved": refl_res.solved,
                "reflexion_trials": len(refl_res.trials),
                "reflexion_steps": refl_res.total_steps,
                "reflexion_stop_reason": refl_res.stop_reason,
                "active_reflections": len(refl_res.active_reflections),
                "evicted_reflections": refl_res.evicted_reflections_count,
                "cycle_aborts": inc_cycle_aborts,
                "steps_saved_by_heuristic": inc_steps_saved,
                "memoryless_solved": base_res.solved,
                "randomized_baseline_solved": rand_res.solved,
                "window1_ablation_solved": win1_res.solved,
            }
        )

    denom_solvable = solvable_count if solvable_count > 0 else 1
    metrics = {
        "total_incidents": len(specs),
        "solvable_incidents": solvable_count,
        "unsolvable_incidents": unsolvable_count,
        "reflexion_solved": refl_solved,
        "memoryless_solved": base_solved,
        "randomized_baseline_solved": rand_solved,
        "window1_ablation_solved": win1_solved,
        "reflexion_solvable_pass_rate": round(refl_solved / denom_solvable, 4)
        if solvable_count > 0
        else 0.0,
        "memoryless_solvable_pass_rate": round(base_solved / denom_solvable, 4)
        if solvable_count > 0
        else 0.0,
        "randomized_solvable_pass_rate": round(rand_solved / denom_solvable, 4)
        if solvable_count > 0
        else 0.0,
        "window1_solvable_pass_rate": round(win1_solved / denom_solvable, 4)
        if solvable_count > 0
        else 0.0,
        "unsolvable_escalated_via_stagnation": unsolvable_stagnated,
        "cycle_aborts_triggered": cycle_aborts,
        "single_step_cycle_aborts": single_step_cycles,
        "multi_step_cycle_aborts": multi_step_cycles,
        "steps_saved_by_heuristic": steps_saved,
        "ci_seconds_saved_by_heuristic": round(ci_seconds_saved, 2),
        "mean_trials_to_solve": round(
            sum(trials_on_solved) / len(trials_on_solved), 3
        )
        if trials_on_solved
        else 0.0,
        "reflexion_total_steps": refl_total_steps,
        "memoryless_total_steps": base_total_steps,
        "randomized_total_steps": rand_total_steps,
        "max_active_reflections": max_active_mem,
        "total_evicted_reflections": total_evictions,
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "config": {
                "seed": seed,
                "omega": omega,
                "epsilon": epsilon,
                "max_reflections": max_reflections,
                "max_trials": max_trials,
                "stagnation_patience": stagnation_patience,
            },
            "incidents": incident_reports,
        },
    }
