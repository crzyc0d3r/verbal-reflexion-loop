"""Offline benchmark harness for practical ``verbal_reflexion`` use cases.

Measures real wall-clock latency (``time.perf_counter``) and peak Python heap
allocations (``tracemalloc``) for each practical use case, comparing bounded
verbal reflexion against a fair memoryless multi-trial retry baseline and
multi-scale workload sizes.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import replace
import json
import math
import statistics
import sys
import time
import tracemalloc
from typing import Any, Callable, Sequence

from use_cases.ci_pipeline_triage import (
    CIIncidentSpec,
    CIPipelineEnv,
    CIRemediationActor,
    CIRemediationReflector,
    SLUG as CI_SLUG,
    default_ci_incidents,
    run_ci_pipeline_triage,
)
from use_cases.sbom_cve_triage import (
    CVEAlertSpec,
    PackageNode,
    SBOMGraphEnv,
    SBOMSelfReflector,
    SBOMTriageActor,
    SLUG as SBOM_SLUG,
    ServiceManifest,
    build_default_sbom_catalog,
    run_sbom_cve_triage,
)
from use_cases.sql_query_repair import (
    SLUG as SQL_SLUG,
    SQLRepairActor,
    SQLSandboxEnv,
    SQLSelfReflector,
    SQLValidationEvaluator,
    default_sql_tasks,
    run_sql_query_repair,
)
from verbal_reflexion import (
    EpisodicReflectionBuffer,
    FailureHeuristic,
    ReflexionEngine,
    TerminationController,
    TrajectoryEvaluator,
)


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _percentile(sorted_samples: Sequence[float], pct: float) -> float:
    if not sorted_samples:
        raise ValueError("sorted_samples must be non-empty")
    if len(sorted_samples) == 1:
        return sorted_samples[0]
    pos = (pct / 100.0) * (len(sorted_samples) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_samples[lo]
    frac = pos - lo
    return sorted_samples[lo] * (1.0 - frac) + sorted_samples[hi] * frac


def _measure_timing(fn: Callable[[], Any], runs: int) -> dict[str, float]:
    # Warmup one unmeasured iteration for stable import/regex cache state.
    fn()
    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Guard against sub-tick zero on coarse timers while remaining strictly empirical.
        samples_ms.append(max(elapsed_ms, 1e-4))

    samples_ms.sort()
    mean_ms = statistics.fmean(samples_ms)
    p50_ms = _percentile(samples_ms, 50.0)
    p95_ms = max(p50_ms, _percentile(samples_ms, 95.0))
    ops_per_sec = 1000.0 / mean_ms
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    already_tracing = tracemalloc.is_tracing()
    if already_tracing:
        before_current, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
        delta_bytes = max(0, peak_bytes - before_current)
        return round(delta_bytes / 1024.0, 2)

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round(peak_bytes / 1024.0, 2)


def _scaled_ci_incidents(multiplier: int) -> list[CIIncidentSpec]:
    base = default_ci_incidents()
    if multiplier == 1:
        return base
    out: list[CIIncidentSpec] = []
    for batch in range(multiplier):
        for spec in base:
            out.append(replace(spec, incident_id=f"{spec.incident_id}-b{batch}"))
    return out


def _exec_ci_only(
    specs: Sequence[CIIncidentSpec],
    *,
    enable_reflection: bool,
    max_reflections: int,
) -> int:
    solved = 0
    for spec in specs:
        engine = ReflexionEngine(
            env=CIPipelineEnv(spec),
            actor=CIRemediationActor(),
            evaluator=TrajectoryEvaluator(),
            reflector=CIRemediationReflector(),
            heuristic=FailureHeuristic(omega=2, epsilon=10),
            memory=EpisodicReflectionBuffer(max_reflections=max_reflections),
            termination=TerminationController(max_trials=5, stagnation_patience=2),
            enable_reflection=enable_reflection,
        )
        if engine.run().solved:
            solved += 1
    return solved


def _exec_sql_prebuilt(
    envs: Sequence[SQLSandboxEnv],
    *,
    enable_reflection: bool,
    max_reflections: int,
) -> int:
    solved = 0
    for env in envs:
        engine = ReflexionEngine(
            env=env,
            actor=SQLRepairActor(),
            evaluator=SQLValidationEvaluator(),
            reflector=SQLSelfReflector(),
            heuristic=FailureHeuristic(omega=2, epsilon=8),
            memory=EpisodicReflectionBuffer(max_reflections=max_reflections),
            termination=TerminationController(max_trials=5, stagnation_patience=2),
            enable_reflection=enable_reflection,
        )
        if engine.run().solved:
            solved += 1
    return solved


def _scaled_sbom_alerts(
    base_alerts: Sequence[CVEAlertSpec],
    multiplier: int,
) -> list[CVEAlertSpec]:
    if multiplier == 1:
        return list(base_alerts)
    out: list[CVEAlertSpec] = []
    for batch in range(multiplier):
        for alert in base_alerts:
            out.append(replace(alert, alert_id=f"{alert.alert_id}-b{batch}"))
    return out


def _exec_sbom_prebuilt(
    alerts: Sequence[CVEAlertSpec],
    services: dict[str, ServiceManifest],
    packages: dict[str, PackageNode],
    *,
    enable_reflection: bool,
    max_reflections: int,
) -> int:
    solved = 0
    for alert in alerts:
        engine = ReflexionEngine(
            env=SBOMGraphEnv(alert, services, packages),
            actor=SBOMTriageActor(),
            evaluator=TrajectoryEvaluator(),
            reflector=SBOMSelfReflector(),
            heuristic=FailureHeuristic(omega=2, epsilon=12),
            memory=EpisodicReflectionBuffer(max_reflections=max_reflections),
            termination=TerminationController(max_trials=5, stagnation_patience=2),
            enable_reflection=enable_reflection,
        )
        if engine.run().solved:
            solved += 1
    return solved


def run_benchmarks(*, runs: int = 15, seed: int = 42) -> dict[str, Any]:
    """Execute offline latency, memory, baseline, and scaling benchmarks."""
    _require_int("runs", runs, minimum=1)
    _require_int("seed", seed)

    scale_runs = min(runs, 6)

    # 1. CI Pipeline Triage (pre-built incident specs outside timed loops)
    ci_specs_1x = _scaled_ci_incidents(1)
    ci_refl_stats = _measure_timing(
        lambda: _exec_ci_only(ci_specs_1x, enable_reflection=True, max_reflections=3),
        runs=runs,
    )
    ci_base_stats = _measure_timing(
        lambda: _exec_ci_only(ci_specs_1x, enable_reflection=False, max_reflections=0),
        runs=runs,
    )
    ci_mem_kb = _measure_peak_memory_kb(
        lambda: _exec_ci_only(ci_specs_1x, enable_reflection=True, max_reflections=3)
    )
    ci_quality = run_ci_pipeline_triage(seed=seed)["metrics"]
    ci_scaling: list[dict[str, Any]] = []
    for mult in (1, 3, 6):
        scaled_specs = _scaled_ci_incidents(mult)
        s_stats = _measure_timing(
            lambda s=scaled_specs: _exec_ci_only(
                s, enable_reflection=True, max_reflections=3
            ),
            runs=scale_runs,
        )
        ci_scaling.append(
            {
                "workload_label": f"{len(scaled_specs)}_incidents",
                "incident_count": len(scaled_specs),
                "mean_ms": s_stats["mean_ms"],
                "p95_ms": s_stats["p95_ms"],
            }
        )

    # 2. SQL Query Repair (pre-built read-only SQLite sandboxes outside timed loops)
    sql_tasks = default_sql_tasks()
    with contextlib.ExitStack() as stack:
        sql_envs_120 = [
            stack.enter_context(SQLSandboxEnv(t, seed=seed, num_orders=120))
            for t in sql_tasks
        ]
        sql_refl_stats = _measure_timing(
            lambda: _exec_sql_prebuilt(
                sql_envs_120, enable_reflection=True, max_reflections=3
            ),
            runs=runs,
        )
        sql_base_stats = _measure_timing(
            lambda: _exec_sql_prebuilt(
                sql_envs_120, enable_reflection=False, max_reflections=0
            ),
            runs=runs,
        )
        sql_mem_kb = _measure_peak_memory_kb(
            lambda: _exec_sql_prebuilt(
                sql_envs_120, enable_reflection=True, max_reflections=3
            )
        )
    sql_quality = run_sql_query_repair(seed=seed, num_orders=120)["metrics"]
    sql_scaling: list[dict[str, Any]] = []
    for n_orders in (120, 400, 1000):
        with contextlib.ExitStack() as stack:
            scaled_envs = [
                stack.enter_context(SQLSandboxEnv(t, seed=seed, num_orders=n_orders))
                for t in sql_tasks
            ]
            s_stats = _measure_timing(
                lambda e=scaled_envs: _exec_sql_prebuilt(
                    e, enable_reflection=True, max_reflections=3
                ),
                runs=scale_runs,
            )
        sql_scaling.append(
            {
                "workload_label": f"{n_orders}_orders",
                "num_orders": n_orders,
                "mean_ms": s_stats["mean_ms"],
                "p95_ms": s_stats["p95_ms"],
            }
        )

    # 3. SBOM CVE Triage (pre-built catalog outside timed loops; scales real alert batches)
    sbom_services, sbom_packages, sbom_alerts_1x = build_default_sbom_catalog(
        seed=seed, decoy_packages=12
    )
    sbom_refl_stats = _measure_timing(
        lambda: _exec_sbom_prebuilt(
            sbom_alerts_1x,
            sbom_services,
            sbom_packages,
            enable_reflection=True,
            max_reflections=3,
        ),
        runs=runs,
    )
    sbom_base_stats = _measure_timing(
        lambda: _exec_sbom_prebuilt(
            sbom_alerts_1x,
            sbom_services,
            sbom_packages,
            enable_reflection=False,
            max_reflections=0,
        ),
        runs=runs,
    )
    sbom_mem_kb = _measure_peak_memory_kb(
        lambda: _exec_sbom_prebuilt(
            sbom_alerts_1x,
            sbom_services,
            sbom_packages,
            enable_reflection=True,
            max_reflections=3,
        )
    )
    sbom_quality = run_sbom_cve_triage(seed=seed, decoy_packages=12)["metrics"]
    sbom_scaling: list[dict[str, Any]] = []
    for mult in (1, 3, 6):
        scaled_alerts = _scaled_sbom_alerts(sbom_alerts_1x, mult)
        s_stats = _measure_timing(
            lambda a=scaled_alerts: _exec_sbom_prebuilt(
                a,
                sbom_services,
                sbom_packages,
                enable_reflection=True,
                max_reflections=3,
            ),
            runs=scale_runs,
        )
        sbom_scaling.append(
            {
                "workload_label": f"{len(scaled_alerts)}_alerts",
                "alert_count": len(scaled_alerts),
                "mean_ms": s_stats["mean_ms"],
                "p95_ms": s_stats["p95_ms"],
            }
        )

    benchmarks = [
        {
            "slug": CI_SLUG,
            "runs": runs,
            "mean_ms": ci_refl_stats["mean_ms"],
            "p50_ms": ci_refl_stats["p50_ms"],
            "p95_ms": ci_refl_stats["p95_ms"],
            "ops_per_sec": ci_refl_stats["ops_per_sec"],
            "peak_memory_kb": ci_mem_kb,
            "baseline_mean_ms": ci_base_stats["mean_ms"],
            "baseline_p95_ms": ci_base_stats["p95_ms"],
            "quality_metrics": ci_quality,
            "scaling": ci_scaling,
        },
        {
            "slug": SQL_SLUG,
            "runs": runs,
            "mean_ms": sql_refl_stats["mean_ms"],
            "p50_ms": sql_refl_stats["p50_ms"],
            "p95_ms": sql_refl_stats["p95_ms"],
            "ops_per_sec": sql_refl_stats["ops_per_sec"],
            "peak_memory_kb": sql_mem_kb,
            "baseline_mean_ms": sql_base_stats["mean_ms"],
            "baseline_p95_ms": sql_base_stats["p95_ms"],
            "quality_metrics": sql_quality,
            "scaling": sql_scaling,
        },
        {
            "slug": SBOM_SLUG,
            "runs": runs,
            "mean_ms": sbom_refl_stats["mean_ms"],
            "p50_ms": sbom_refl_stats["p50_ms"],
            "p95_ms": sbom_refl_stats["p95_ms"],
            "ops_per_sec": sbom_refl_stats["ops_per_sec"],
            "peak_memory_kb": sbom_mem_kb,
            "baseline_mean_ms": sbom_base_stats["mean_ms"],
            "baseline_p95_ms": sbom_base_stats["p95_ms"],
            "quality_metrics": sbom_quality,
            "scaling": sbom_scaling,
        },
    ]

    return {
        "seed": seed,
        "runs": runs,
        "benchmarks": benchmarks,
    }


def _format_table(payload: dict[str, Any]) -> str:
    lines = [
        "=" * 102,
        f"Verbal Reflexion Loop - Offline Use-Case Benchmarks (runs={payload['runs']}, seed={payload['seed']})",
        "=" * 102,
        (
            f"{'Use Case':<22} | {'Mean (ms)':>10} | {'P50 (ms)':>9} | "
            f"{'P95 (ms)':>9} | {'Ops/s':>9} | {'Peak KB':>9} | {'Base (ms)':>10}"
        ),
        "-" * 102,
    ]
    for b in payload["benchmarks"]:
        lines.append(
            f"{b['slug']:<22} | {b['mean_ms']:>10.4f} | {b['p50_ms']:>9.4f} | "
            f"{b['p95_ms']:>9.4f} | {b['ops_per_sec']:>9.2f} | "
            f"{b['peak_memory_kb']:>9.2f} | {b['baseline_mean_ms']:>10.4f}"
        )
    lines.append("-" * 102)
    for b in payload["benchmarks"]:
        qm = b["quality_metrics"]
        scale_txt = ", ".join(
            f"{s['workload_label']}={s['mean_ms']:.3f}ms" for s in b["scaling"]
        )
        if b["slug"] == CI_SLUG:
            q_txt = (
                f"solvable pass: reflexion={qm['reflexion_solved']}/{qm['solvable_incidents']} "
                f"vs mem0={qm['memoryless_solved']}/{qm['solvable_incidents']} "
                f"vs rand={qm['randomized_baseline_solved']}/{qm['solvable_incidents']} "
                f"vs win1={qm['window1_ablation_solved']}/{qm['solvable_incidents']} | "
                f"cycle_aborts={qm['cycle_aborts_triggered']} | steps_saved={qm['steps_saved_by_heuristic']}"
            )
        elif b["slug"] == SQL_SLUG:
            q_txt = (
                f"SQL pass: reflexion(k=3)={qm['reflexion_solved']}/{qm['total_tasks']} "
                f"vs win2={qm['window2_solved']}/{qm['total_tasks']} "
                f"vs win1={qm['window1_solved']}/{qm['total_tasks']} "
                f"vs mem0={qm['memoryless_solved']}/{qm['total_tasks']} | "
                f"cycle_aborts={qm['cycle_aborts_triggered']}"
            )
        else:
            q_txt = (
                f"CVE triage: reflexion={qm['reflexion_solved']}/{qm['total_alerts']} "
                f"vs mem0={qm['memoryless_solved']}/{qm['total_alerts']} "
                f"vs rand={qm['randomized_baseline_solved']}/{qm['total_alerts']} "
                f"vs win1={qm['window1_ablation_solved']}/{qm['total_alerts']} | "
                f"FP_prevented={qm['false_positives_prevented']} | max_k={qm['max_cycle_period_detected']}"
            )
        lines.append(f"[{b['slug']}] {q_txt}")
        lines.append(f"  Scaling: {scale_txt}")
    lines.append("=" * 102)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline latency, memory, baseline, and scaling benchmarks.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=15,
        help="Timed iterations per benchmark (default: 15, must be >= 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON benchmark report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error(f"--runs must be >= 1, got {args.runs}")

    payload = run_benchmarks(runs=args.runs, seed=args.seed)
    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(_format_table(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
