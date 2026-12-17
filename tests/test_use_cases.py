"""Comprehensive offline unit tests for practical use cases and benchmarks."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

from benchmarks.bench_use_cases import run_benchmarks
from use_cases import (
    BUILTIN_SQL_TASK_IDS,
    CIIncidentSpec,
    CVEAlertSpec,
    PackageNode,
    SBOMGraphEnv,
    SQLRepairActor,
    SQLSandboxEnv,
    SQLSelfReflector,
    SQLTaskSpec,
    SQLValidationEvaluator,
    ServiceManifest,
    build_analytics_database,
    build_default_sbom_catalog,
    default_ci_incidents,
    default_sql_tasks,
    run_all_use_cases,
    run_ci_pipeline_triage,
    run_sbom_cve_triage,
    run_sql_query_repair,
)
from verbal_reflexion import (
    Actor,
    ActorContext,
    EpisodicReflectionBuffer,
    FailureHeuristic,
    ReflexionEngine,
    TerminationController,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
API_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AZURE_OPENAI_API_KEY",
)


def _offline_env(*, hashseed: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in API_KEYS:
        env.pop(k, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if hashseed is not None:
        env["PYTHONHASHSEED"] = hashseed
    return env


class TestCIPipelineTriage(unittest.TestCase):
    """Tests for Use Case 1: Automated CI/CD Pipeline Failure Triage & Remediation."""

    def test_end_to_end_remediation_vs_baselines_and_stagnation(self) -> None:
        out = run_ci_pipeline_triage(seed=42)
        self.assertEqual(out["slug"], "ci_pipeline_triage")
        m = out["metrics"]

        self.assertEqual(m["total_incidents"], 6)
        self.assertEqual(m["solvable_incidents"], 5)
        self.assertEqual(m["unsolvable_incidents"], 1)

        # Reflexion solves all solvable incidents and strictly beats all baselines
        self.assertEqual(m["reflexion_solved"], 5)
        self.assertEqual(m["reflexion_solvable_pass_rate"], 1.0)
        self.assertEqual(m["memoryless_solved"], 0)
        self.assertEqual(m["memoryless_solvable_pass_rate"], 0.0)
        self.assertLess(m["randomized_baseline_solved"], m["reflexion_solved"])
        self.assertEqual(m["window1_ablation_solved"], 3)
        self.assertLess(m["window1_ablation_solved"], m["reflexion_solved"])

        # Core heuristic h cycle detection and savings
        self.assertEqual(m["single_step_cycle_aborts"], 6)
        self.assertEqual(m["multi_step_cycle_aborts"], 3)
        self.assertEqual(m["cycle_aborts_triggered"], 9)
        self.assertEqual(m["steps_saved_by_heuristic"], 66)
        self.assertGreater(m["ci_seconds_saved_by_heuristic"], 1000.0)

        # Bounded memory and stagnation escalation on unresolvable outage
        self.assertEqual(m["max_active_reflections"], 3)
        self.assertGreaterEqual(m["total_evicted_reflections"], 1)
        self.assertEqual(m["unsolvable_escalated_via_stagnation"], 1)

        by_id = {row["incident_id"]: row for row in out["result"]["incidents"]}
        # Layered traps fail under window=1 but succeed under window=3
        self.assertTrue(by_id["ci-gateway-layered-faults"]["reflexion_solved"])
        self.assertFalse(by_id["ci-gateway-layered-faults"]["window1_ablation_solved"])
        self.assertTrue(by_id["ci-analytics-triple-trap"]["reflexion_solved"])
        self.assertFalse(by_id["ci-analytics-triple-trap"]["window1_ablation_solved"])
        self.assertEqual(by_id["ci-analytics-triple-trap"]["reflexion_trials"], 4)

        # Upstream outage halts early via stagnation strictly before max_trials=5
        outage = by_id["ci-registry-upstream-outage"]
        self.assertFalse(outage["solvable"])
        self.assertFalse(outage["reflexion_solved"])
        self.assertEqual(outage["reflexion_stop_reason"], "stagnation")
        self.assertEqual(outage["reflexion_trials"], 4)

    def test_memory_capacity_controls_triple_trap_recovery(self) -> None:
        cap0 = run_ci_pipeline_triage(max_reflections=0, seed=42)
        self.assertEqual(cap0["metrics"]["reflexion_solved"], 0)
        self.assertEqual(cap0["metrics"]["max_active_reflections"], 0)
        self.assertGreater(cap0["metrics"]["total_evicted_reflections"], 0)

        cap2 = run_ci_pipeline_triage(max_reflections=2, seed=42)
        by_id_cap2 = {r["incident_id"]: r for r in cap2["result"]["incidents"]}
        self.assertTrue(by_id_cap2["ci-gateway-layered-faults"]["reflexion_solved"])
        self.assertFalse(by_id_cap2["ci-analytics-triple-trap"]["reflexion_solved"])

    def test_custom_mapping_input_defensive_copy_and_no_aliasing(self) -> None:
        custom = [
            {
                "incident_id": "ci-custom-1",
                "service": "search-indexer",
                "failing_stage": "build",
                "error_summary": "Stale wheel index checksum.",
                "stall_trap": "rerun_build",
                "required_steps": ["audit_wheel", "sync_index", "run_ci_verification"],
                "step_cost_sec": 12.5,
            }
        ]
        snapshot = copy.deepcopy(custom)
        res1 = run_ci_pipeline_triage(incidents=custom, seed=7)
        # Mutate caller input and returned output
        custom[0]["required_steps"].append("corrupted_step")
        res1["metrics"]["reflexion_solved"] = -999
        res1["result"]["incidents"].clear()

        res2 = run_ci_pipeline_triage(incidents=snapshot, seed=7)
        self.assertEqual(res2["metrics"]["reflexion_solved"], 1)
        self.assertEqual(res2["metrics"]["cycle_aborts_triggered"], 1)
        self.assertEqual(len(res2["result"]["incidents"]), 1)

    def test_invalid_inputs_raise_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            run_ci_pipeline_triage(incidents=[])
        with self.assertRaises(TypeError):
            run_ci_pipeline_triage(incidents="not-a-sequence")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_ci_pipeline_triage(omega=1)
        with self.assertRaises(TypeError):
            run_ci_pipeline_triage(omega=True)
        with self.assertRaises(ValueError):
            run_ci_pipeline_triage(epsilon=0)
        with self.assertRaises(ValueError):
            run_ci_pipeline_triage(max_reflections=-1)
        with self.assertRaises(ValueError):
            run_ci_pipeline_triage(max_trials=0)
        with self.assertRaises(ValueError):
            run_ci_pipeline_triage(stagnation_patience=0)

        dup = default_ci_incidents()[:1] * 2
        with self.assertRaises(ValueError):
            run_ci_pipeline_triage(incidents=dup)

        with self.assertRaises(ValueError):
            CIIncidentSpec(
                incident_id="bad-collide",
                service="svc",
                failing_stage="test",
                error_summary="err",
                stall_trap="audit_x",
                required_steps=("audit_x", "run_ci_verification"),
            )
        with self.assertRaises(ValueError):
            CIIncidentSpec(
                incident_id="bad-nan",
                service="svc",
                failing_stage="test",
                error_summary="err",
                required_steps=("audit_x",),
                step_cost_sec=float("nan"),
            )
        with self.assertRaises(ValueError):
            run_ci_pipeline_triage(incidents=[{"incident_id": "missing-fields"}])

        # Bare-string sequence field must not split into single-character actions
        with self.assertRaises(TypeError):
            run_ci_pipeline_triage(
                incidents=[
                    {
                        "incident_id": "ci-bare-str",
                        "service": "svc",
                        "failing_stage": "test",
                        "error_summary": "err",
                        "required_steps": "abc",
                    }
                ]
            )

        # Whitespace-equivalent duplicate incident IDs are rejected after normalization
        sp_a = CIIncidentSpec(
            incident_id="ci-dup-ws",
            service="svc",
            failing_stage="build",
            error_summary="err",
            required_steps=("audit_x", "run_ci_verification"),
        )
        sp_b = CIIncidentSpec(
            incident_id="  ci-dup-ws  ",
            service="svc",
            failing_stage="build",
            error_summary="err",
            required_steps=("audit_x", "run_ci_verification"),
        )
        with self.assertRaises(ValueError):
            run_ci_pipeline_triage(incidents=[sp_a, sp_b])

        # Whitespace-padded action specs normalize and execute cleanly
        padded = CIIncidentSpec(
            incident_id="  ci-padded  ",
            service="  svc  ",
            failing_stage="  build  ",
            error_summary="  err  ",
            stall_trap="  rerun_job  ",
            required_steps=("  audit_step  ", "  run_ci_verification  "),
        )
        padded_res = run_ci_pipeline_triage(incidents=[padded], seed=42)
        self.assertEqual(padded_res["metrics"]["reflexion_solved"], 1)
        self.assertEqual(padded_res["metrics"]["cycle_aborts_triggered"], 1)

        # Cross-field action collisions and unsolvable+required_steps are rejected
        with self.assertRaises(ValueError):
            CIIncidentSpec(
                incident_id="ci-probe-collide",
                service="svc",
                failing_stage="build",
                error_summary="err",
                required_steps=("audit_x", "run_ci_verification"),
                fallback_probes=("audit_x",),
            )
        with self.assertRaises(ValueError):
            CIIncidentSpec(
                incident_id="ci-trap-collide",
                service="svc",
                failing_stage="build",
                error_summary="err",
                stall_trap="rerun_x",
                terminal_trap=("rerun_x", "hard fail"),
                required_steps=("audit_x",),
            )
        with self.assertRaises(ValueError):
            CIIncidentSpec(
                incident_id="ci-unsolvable-steps",
                service="svc",
                failing_stage="build",
                error_summary="err",
                stall_trap="retry_x",
                required_steps=("audit_x",),
                solvable=False,
            )

        # Custom non-prefixed required steps solve cleanly alongside run_ci_verification
        nonprefix = CIIncidentSpec(
            incident_id="ci-nonprefix",
            service="custom-svc",
            failing_stage="build",
            error_summary="Custom build failure",
            stall_trap="rerun_job",
            required_steps=("patch_manifest", "run_ci_verification"),
        )
        nonprefix_res = run_ci_pipeline_triage(incidents=[nonprefix], seed=42)
        self.assertEqual(nonprefix_res["metrics"]["reflexion_solved"], 1)
        self.assertEqual(nonprefix_res["metrics"]["cycle_aborts_triggered"], 1)


class TestSQLQueryRepair(unittest.TestCase):
    """Tests for Use Case 2: Execution-Guided SQL Analytics Query Synthesis & Repair."""

    def test_end_to_end_monotonic_window_progression_and_live_sqlite_oracle(self) -> None:
        out = run_sql_query_repair(seed=42, num_orders=120)
        self.assertEqual(out["slug"], "sql_query_repair")
        m = out["metrics"]

        self.assertEqual(m["total_tasks"], 4)
        self.assertEqual(m["num_orders"], 120)

        # Strict monotonic progression across bounded memory sizes: 0 < 2 < 3 < 4
        self.assertEqual(m["memoryless_solved"], 0)
        self.assertEqual(m["window1_solved"], 2)
        self.assertEqual(m["window2_solved"], 3)
        self.assertEqual(m["reflexion_solved"], 4)
        self.assertEqual(m["reflexion_pass_rate"], 1.0)

        # Both 1-step schema loop and 2-step SLA oscillation caught by FailureHeuristic
        self.assertEqual(m["single_step_cycle_aborts"], 1)
        self.assertEqual(m["multi_step_cycle_aborts"], 1)
        self.assertEqual(m["cycle_aborts_triggered"], 2)
        self.assertEqual(m["steps_saved_by_heuristic"], 10)
        self.assertEqual(m["reflexion_total_steps"], 16)
        self.assertEqual(m["memoryless_total_steps"], 24)
        self.assertEqual(m["max_active_reflections"], 3)

        by_id = {row["task_id"]: row for row in out["result"]["tasks"]}
        self.assertFalse(by_id["tier_completed_usd_revenue"]["window1_solved"])
        self.assertTrue(by_id["tier_completed_usd_revenue"]["window2_solved"])
        self.assertFalse(by_id["regional_net_revenue_after_refunds"]["window1_solved"])
        self.assertFalse(by_id["regional_net_revenue_after_refunds"]["window2_solved"])
        self.assertTrue(by_id["regional_net_revenue_after_refunds"]["reflexion_solved"])

        # Independently execute every winning SQL query against a fresh SQLite DB
        # and cross-check against raw-table Python oracle calculations.
        conn = build_analytics_database(seed=42, num_orders=120)
        try:
            fx = dict(conn.execute("SELECT currency, rate_to_usd FROM exchange_rates").fetchall())
            custs = {
                cid: (reg, tier)
                for cid, reg, tier in conn.execute(
                    "SELECT customer_id, region, tier FROM customers"
                ).fetchall()
            }
            refunds_by_order: dict[int, float] = {}
            for oid, amt in conn.execute("SELECT order_id, refund_amount FROM refunds").fetchall():
                refunds_by_order[oid] = refunds_by_order.get(oid, 0.0) + amt

            tier_rev: dict[str, float] = {}
            region_net: dict[str, float] = {}
            ent_by_region: dict[str, set[int]] = {}
            month_stats: dict[str, list[int]] = {}

            for oid, cid, status, curr, gross, month, sla in conn.execute(
                "SELECT order_id, customer_id, status, currency, gross_amount, order_month, sla_hours FROM orders"
            ).fetchall():
                if status != "completed":
                    continue
                reg, tier = custs[cid]
                rate = fx[curr]
                tier_rev[tier] = tier_rev.get(tier, 0.0) + gross * rate
                net_local = gross - refunds_by_order.get(oid, 0.0)
                region_net[reg] = region_net.get(reg, 0.0) + net_local * rate
                if tier == "enterprise":
                    ent_by_region.setdefault(reg, set()).add(cid)
                tot, br = month_stats.get(month, [0, 0])
                month_stats[month] = [tot + 1, br + (1 if sla > 24.0 else 0)]

            oracle_by_task = {
                "tier_completed_usd_revenue": [
                    (t, round(tier_rev[t], 2)) for t in sorted(tier_rev)
                ],
                "active_enterprise_by_region": [
                    (r, len(ent_by_region[r])) for r in sorted(ent_by_region)
                ],
                "regional_net_revenue_after_refunds": [
                    (r, round(region_net[r], 2)) for r in sorted(region_net)
                ],
                "monthly_sla_breach_rate": [
                    (mth, round(100.0 * br / tot, 2))
                    for mth, (tot, br) in sorted(month_stats.items())
                ],
            }

            for task in default_sql_tasks():
                rep = by_id[task.task_id]
                sql = rep["winning_sql"]
                self.assertIsInstance(sql, str)
                cur = conn.execute(sql)
                cols = tuple(d[0] for d in (cur.description or ()))
                rows = [tuple(r) for r in cur.fetchall()]
                self.assertEqual(cols, task.expected_columns)
                self.assertEqual([list(r) for r in rows], rep["winning_rows"])
                expected = oracle_by_task[task.task_id]
                self.assertEqual(len(rows), len(expected))
                for obs_r, exp_r in zip(rows, expected):
                    self.assertEqual(obs_r[0], exp_r[0])
                    self.assertAlmostEqual(float(obs_r[1]), float(exp_r[1]), places=2)
        finally:
            conn.close()

    def test_sandbox_readonly_guards_and_multi_seed_sizes(self) -> None:
        task = default_sql_tasks()[0]
        with SQLSandboxEnv(task, seed=7, num_orders=20) as env:
            bad_dml = env.step("run_draft evil | DROP TABLE orders")
            self.assertIn("SQLite Error", bad_dml.observation)
            self.assertFalse(bad_dml.is_success)

            bad_semi = env.step("run_draft evil2 | SELECT 1; SELECT 2")
            self.assertIn("SQLite Error", bad_semi.observation)

            bad_tbl = env.step("inspect_table sqlite_master")
            self.assertIn("Unknown table", bad_tbl.observation)

            ok_tbl = env.step("inspect_table customers")
            self.assertIn("tier(TEXT)", ok_tbl.observation)

        for seed, n_orders in ((1, 20), (7, 60), (99, 250)):
            with self.subTest(seed=seed, num_orders=n_orders):
                res = run_sql_query_repair(seed=seed, num_orders=n_orders)
                self.assertEqual(res["metrics"]["reflexion_solved"], 4)
                self.assertEqual(res["metrics"]["memoryless_solved"], 0)
                self.assertEqual(res["metrics"]["cycle_aborts_triggered"], 2)

    def test_invalid_inputs_raise_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            run_sql_query_repair(num_orders=19)
        with self.assertRaises(TypeError):
            run_sql_query_repair(num_orders=True)
        with self.assertRaises(ValueError):
            run_sql_query_repair(tasks=[])
        with self.assertRaises(TypeError):
            run_sql_query_repair(tasks="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_sql_query_repair(tasks=default_sql_tasks()[:1] * 2)
        with self.assertRaises(ValueError):
            run_sql_query_repair(omega=1)
        with self.assertRaises(ValueError):
            run_sql_query_repair(epsilon=0)
        with self.assertRaises(ValueError):
            run_sql_query_repair(max_reflections=-1)
        with self.assertRaises(ValueError):
            SQLTaskSpec(
                task_id="bad",
                question="q",
                expected_columns=("a",),
                reference_sql="DELETE FROM orders",
                required_milestones=1,
            )
        with self.assertRaises(ValueError):
            SQLTaskSpec(
                task_id="bad_analyze",
                question="q",
                expected_columns=("a",),
                reference_sql="ANALYZE",
                required_milestones=1,
            )
        with self.assertRaises(TypeError):
            SQLTaskSpec(
                task_id="bad_cols_list",
                question="q",
                expected_columns=["a"],  # type: ignore[arg-type]
                reference_sql="SELECT 1 AS a",
                required_milestones=1,
            )
        with self.assertRaises(TypeError):
            SQLTaskSpec(
                task_id="bad_cols_str",
                question="q",
                expected_columns="tier",  # type: ignore[arg-type]
                reference_sql="SELECT 1 AS tier",
                required_milestones=1,
            )

        # Invalid custom reference_sql closes SQLite connection cleanly (zero ResourceWarning)
        import gc
        import sqlite3

        bad_tbl_task = SQLTaskSpec(
            task_id="custom_missing_tbl",
            question="q",
            expected_columns=("a",),
            reference_sql="SELECT a FROM nonexistent_table",
            required_milestones=1,
        )
        with self.assertRaises(sqlite3.OperationalError):
            SQLSandboxEnv(bad_tbl_task, seed=42, num_orders=20)
        gc.collect()

        # Mismatched reference_sql output columns fail fast with zero ResourceWarnings
        bad_cols_task = SQLTaskSpec(
            task_id="custom_col_mismatch",
            question="Count.",
            expected_columns=("expected_col",),
            reference_sql="SELECT COUNT(*) AS wrong_col FROM orders",
            required_milestones=1,
        )
        with self.assertRaises(ValueError):
            SQLSandboxEnv(bad_cols_task, seed=42, num_orders=20)
        gc.collect()

        # SQLSelfReflector handles step_budget_exceeded explicitly
        sla_task = default_sql_tasks()[3]
        with SQLSandboxEnv(sla_task, seed=42, num_orders=40) as env:
            budget_run = ReflexionEngine(
                env=env,
                actor=SQLRepairActor(),
                evaluator=SQLValidationEvaluator(),
                reflector=SQLSelfReflector(),
                heuristic=FailureHeuristic(omega=2, epsilon=3),
                memory=EpisodicReflectionBuffer(max_reflections=3),
                termination=TerminationController(max_trials=1),
                enable_reflection=True,
            ).run()
        self.assertEqual(
            budget_run.trials[0].heuristic_decision.reason, "step_budget_exceeded"
        )
        assert budget_run.trials[0].reflection is not None
        self.assertEqual(
            budget_run.trials[0].reflection.failure_mode, "step_budget_exceeded"
        )

        # Unknown task_id without actor_factory fails fast; with custom actor_factory solves 1/1
        custom_task = SQLTaskSpec(
            task_id="custom_completed_count",
            question="Count completed orders.",
            expected_columns=("completed_orders",),
            reference_sql="SELECT COUNT(*) AS completed_orders FROM orders WHERE status = 'completed'",
            required_milestones=1,
        )
        self.assertNotIn(custom_task.task_id, BUILTIN_SQL_TASK_IDS)
        with self.assertRaises(ValueError):
            run_sql_query_repair(tasks=[custom_task], seed=42, num_orders=20)

        class _CustomCountActor(Actor):
            def select_action(self, context: ActorContext) -> str:
                return (
                    "submit_sql custom_ok | "
                    "SELECT COUNT(*) AS completed_orders FROM orders WHERE status = 'completed'"
                )

        custom_res = run_sql_query_repair(
            tasks=[custom_task],
            seed=42,
            num_orders=20,
            actor_factory=_CustomCountActor,
        )
        self.assertEqual(custom_res["metrics"]["reflexion_solved"], 1)


class TestSBOMCVETriage(unittest.TestCase):
    """Tests for Use Case 3: Supply-Chain CVE & SBOM Provenance Investigation."""

    def test_end_to_end_sbom_triage_false_positives_and_k3_cycle(self) -> None:
        out = run_sbom_cve_triage(seed=42, decoy_packages=12)
        self.assertEqual(out["slug"], "sbom_cve_triage")
        m = out["metrics"]

        self.assertEqual(m["total_alerts"], 4)
        self.assertEqual(m["catalog_packages"], 28)
        self.assertEqual(m["reflexion_solved"], 4)
        self.assertEqual(m["reflexion_accuracy"], 1.0)
        self.assertEqual(m["memoryless_solved"], 0)
        self.assertEqual(m["memoryless_accuracy"], 0.0)
        self.assertLess(m["randomized_baseline_solved"], m["reflexion_solved"])
        self.assertGreater(m["randomized_total_steps"], m["reflexion_total_steps"])
        self.assertEqual(m["window1_ablation_solved"], 3)

        # False-positive prevention and k=3 minimal-period cycle detection
        self.assertEqual(m["false_positives_prevented"], 2)
        self.assertEqual(m["cycle_aborts_triggered"], 4)
        self.assertEqual(m["max_cycle_period_detected"], 3)
        self.assertGreater(m["steps_saved_by_heuristic"], 20)
        self.assertEqual(m["max_active_reflections"], 3)

        by_id = {row["alert_id"]: row for row in out["result"]["alerts"]}
        self.assertEqual(
            by_id["cve-alias-redirect"]["reflexion_verdict"],
            "AFFECTED:zlib-codec@1.2.11",
        )
        self.assertEqual(by_id["cve-alias-redirect"]["max_cycle_period"], 1)

        self.assertEqual(
            by_id["cve-false-positive-mitigation"]["reflexion_verdict"],
            "MITIGATED:ctrl_xxe_disabled",
        )
        self.assertEqual(
            by_id["cve-false-positive-mitigation"]["memoryless_verdict"],
            "AFFECTED:xml-dom@2.1.0",
        )

        self.assertEqual(
            by_id["cve-circular-dep-cycle"]["reflexion_verdict"],
            "AFFECTED:proto-codec@3.0.4",
        )
        self.assertEqual(by_id["cve-circular-dep-cycle"]["max_cycle_period"], 3)

        layered = by_id["cve-layered-alias-and-override"]
        self.assertEqual(
            layered["reflexion_verdict"],
            "MITIGATED:override_jws_signer_0_9_9",
        )
        self.assertFalse(layered["window1_ablation_solved"])
        self.assertEqual(layered["reflexion_trials"], 4)

        # Capacity 2 evicts alias critique before Trial 4 on the 3-layer alert
        cap2 = run_sbom_cve_triage(seed=42, max_reflections=2)
        cap2_by_id = {r["alert_id"]: r for r in cap2["result"]["alerts"]}
        self.assertFalse(cap2_by_id["cve-layered-alias-and-override"]["reflexion_solved"])
        self.assertEqual(cap2["metrics"]["reflexion_solved"], 3)

    def test_vex_grounding_and_defensive_copy_isolation(self) -> None:
        services, packages, alerts = build_default_sbom_catalog(seed=42, decoy_packages=4)
        # Ungrounded MITIGATED verdict without discovering package + checking controls must fail
        mit_alert = alerts[1]
        env = SBOMGraphEnv(mit_alert, services, packages)
        ungrounded = env.step("Verdict[MITIGATED:ctrl_xxe_disabled]")
        self.assertTrue(ungrounded.done)
        self.assertFalse(ungrounded.is_success)
        self.assertIn("ungrounded", ungrounded.observation.lower())

        # Half-grounded MITIGATED (CVE located ONLY, without CheckOverrides) must fail
        env_cve_only = SBOMGraphEnv(mit_alert, services, packages)
        env_cve_only.step("InspectService[identity-broker]")
        env_cve_only.step("ExpandDep[saml-adapter]")
        env_cve_only.step("ExpandDep[xml-dom]")
        half_cve = env_cve_only.step("Verdict[MITIGATED:ctrl_xxe_disabled]")
        self.assertTrue(half_cve.done)
        self.assertFalse(half_cve.is_success)
        self.assertIn("ungrounded", half_cve.observation.lower())

        # Half-grounded MITIGATED (CheckOverrides ONLY, without locating CVE) must fail
        env_ctrl_only = SBOMGraphEnv(mit_alert, services, packages)
        env_ctrl_only.step("InspectService[identity-broker]")
        env_ctrl_only.step("CheckOverrides[identity-broker]")
        half_ctrl = env_ctrl_only.step("Verdict[MITIGATED:ctrl_xxe_disabled]")
        self.assertTrue(half_ctrl.done)
        self.assertFalse(half_ctrl.is_success)
        self.assertIn("ungrounded", half_ctrl.observation.lower())

        # Wrong-service CheckOverrides on Alert 4 (billing-gateway) must fail
        env_wrong_svc = SBOMGraphEnv(alerts[3], services, packages)
        for act in (
            "InspectService[billing-legacy-gw]",
            "InspectService[checkout-service]",
            "CheckOverrides[checkout-service]",
            "InspectService[billing-gateway]",
            "ExpandDep[token-auth]",
            "ExpandDep[jws-signer]",
        ):
            env_wrong_svc.step(act)
        wrong_svc_res = env_wrong_svc.step("Verdict[MITIGATED:override_jws_signer_0_9_9]")
        self.assertTrue(wrong_svc_res.done)
        self.assertFalse(wrong_svc_res.is_success)
        self.assertIn("ungrounded", wrong_svc_res.observation.lower())

        # Uninspected canonical service + direct ExpandDep must fail on both AFFECTED and MITIGATED
        env_skip_svc = SBOMGraphEnv(alerts[0], services, packages)
        env_skip_svc.step("ExpandDep[zlib-codec]")
        skip_svc_res = env_skip_svc.step("Verdict[AFFECTED:zlib-codec@1.2.11]")
        self.assertTrue(skip_svc_res.done)
        self.assertFalse(skip_svc_res.is_success)
        self.assertIn("ungrounded", skip_svc_res.observation.lower())

        # Unreachable same-CVE package after InspectService[canonical_service] must fail
        pkgs_with_unreachable = copy.deepcopy(packages)
        pkgs_with_unreachable["orphan-xml"] = PackageNode(
            "orphan-xml", "2.1.0", dependencies=(), known_cves=("CVE-2026-2188",)
        )
        env_unreach = SBOMGraphEnv(mit_alert, services, pkgs_with_unreachable)
        env_unreach.step("InspectService[identity-broker]")
        env_unreach.step("CheckOverrides[identity-broker]")
        env_unreach.step("ExpandDep[orphan-xml]")
        unreach_res = env_unreach.step("Verdict[MITIGATED:ctrl_xxe_disabled]")
        self.assertTrue(unreach_res.done)
        self.assertFalse(unreach_res.is_success)
        self.assertIn("ungrounded", unreach_res.observation.lower())

        # Post-construction mutation of caller lists passed into SBOM dataclasses cannot poison env
        mut_deps = ["pkg-real"]
        mut_cves = ["CVE-2026-1234"]
        mut_aliases = ["svc-real"]
        mut_svc = ServiceManifest("svc-real", direct_deps=mut_deps)  # type: ignore[arg-type]
        mut_pkg = PackageNode("pkg-real", "1.0.0", known_cves=mut_cves)  # type: ignore[arg-type]
        mut_alert = CVEAlertSpec(
            "a-mut",
            "CVE-2026-1234",
            "svc-alias",
            "svc-real",
            "AFFECTED:pkg-real@1.0.0",
            alias_suggestions=mut_aliases,  # type: ignore[arg-type]
        )
        mut_env = SBOMGraphEnv(mut_alert, {"svc-real": mut_svc}, {"pkg-real": mut_pkg})
        mut_aliases[0] = "poisoned-service"
        mut_deps.append("poisoned-dep")
        mut_cves.clear()
        self.assertIn(
            "Similar manifests: [svc-real]",
            mut_env.step("InspectService[svc-alias]").observation,
        )
        self.assertEqual(
            mut_env.step("InspectService[svc-real]").observation,
            "Service [svc-real]: deps=[pkg-real]",
        )
        self.assertEqual(
            mut_env.step("ExpandDep[pkg-real]").observation,
            "Package [pkg-real@1.0.0]: deps=[] | cves=[CVE-2026-1234]",
        )

        # Padded SBOM dataclasses normalize and solve; scoped @npm packages parse cleanly
        padded_alert = CVEAlertSpec(
            "  a-pad  ",
            "  CVE-2026-5555  ",
            "  fe-svc  ",
            "  fe-svc  ",
            "  AFFECTED:@acme/ui-core@4.2.0  ",
        )
        scoped_res = run_sbom_cve_triage(
            alerts=[padded_alert],
            services={"fe-svc": ServiceManifest("  fe-svc  ", ("  @acme/ui-core  ",))},
            packages={
                "@acme/ui-core": PackageNode(
                    "  @acme/ui-core  ",
                    "  4.2.0  ",
                    known_cves=("  CVE-2026-5555  ",),
                )
            },
            seed=42,
        )
        self.assertEqual(scoped_res["metrics"]["reflexion_solved"], 1)
        self.assertEqual(
            scoped_res["result"]["alerts"][0]["reflexion_verdict"],
            "AFFECTED:@acme/ui-core@4.2.0",
        )

        # Ungrounded AFFECTED verdict without expanding package must fail
        aff_alert = alerts[0]
        env2 = SBOMGraphEnv(aff_alert, services, packages)
        ungrounded2 = env2.step("Verdict[AFFECTED:zlib-codec@1.2.11]")
        self.assertTrue(ungrounded2.done)
        self.assertFalse(ungrounded2.is_success)

        # Multi-child non-root DAG backtracking finds vulnerable transitive sibling
        dag_services = {
            "app-svc": ServiceManifest("app-svc", direct_deps=("mid-lib",)),
        }
        dag_packages = {
            "mid-lib": PackageNode("mid-lib", "1.0.0", dependencies=("benign-leaf", "vuln-sibling")),
            "benign-leaf": PackageNode("benign-leaf", "1.0.0"),
            "vuln-sibling": PackageNode("vuln-sibling", "2.3.1", known_cves=("CVE-2026-9001",)),
        }
        dag_alerts = [
            CVEAlertSpec(
                alert_id="dag-sibling",
                cve_id="CVE-2026-9001",
                reported_service="app-svc",
                canonical_service="app-svc",
                expected_verdict="AFFECTED:vuln-sibling@2.3.1",
            )
        ]
        dag_res = run_sbom_cve_triage(
            alerts=dag_alerts, services=dag_services, packages=dag_packages, seed=42
        )
        self.assertEqual(dag_res["metrics"]["reflexion_solved"], 1)
        self.assertEqual(
            dag_res["result"]["alerts"][0]["reflexion_verdict"],
            "AFFECTED:vuln-sibling@2.3.1",
        )

        # Defensive copy check on custom services/packages mappings
        svc_copy = copy.deepcopy(services)
        pkg_copy = copy.deepcopy(packages)
        res1 = run_sbom_cve_triage(
            alerts=alerts[:2], services=svc_copy, packages=pkg_copy, seed=42
        )
        svc_copy.clear()
        pkg_copy.clear()
        res1["metrics"]["reflexion_solved"] = -1
        res2 = run_sbom_cve_triage(
            alerts=alerts[:2], services=services, packages=packages, seed=42
        )
        self.assertEqual(res2["metrics"]["reflexion_solved"], 2)

    def test_invalid_inputs_raise_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            run_sbom_cve_triage(decoy_packages=-1)
        with self.assertRaises(TypeError):
            run_sbom_cve_triage(decoy_packages=True)
        with self.assertRaises(ValueError):
            run_sbom_cve_triage(alerts=[])
        with self.assertRaises(ValueError):
            run_sbom_cve_triage(services={})
        with self.assertRaises(ValueError):
            run_sbom_cve_triage(packages={})
        with self.assertRaises(ValueError):
            CVEAlertSpec(
                alert_id="a1",
                cve_id="CVE-2026-0001",
                reported_service="svc",
                canonical_service="svc",
                expected_verdict="UNKNOWN:foo",
            )
        services, packages, alerts = build_default_sbom_catalog(seed=42, decoy_packages=0)
        with self.assertRaises(ValueError):
            run_sbom_cve_triage(alerts=alerts[:1] * 2, services=services, packages=packages)
        bad_alert = CVEAlertSpec(
            alert_id="missing-svc",
            cve_id="CVE-2026-9999",
            reported_service="ghost",
            canonical_service="nonexistent-svc",
            expected_verdict="AFFECTED:foo@1.0",
        )
        with self.assertRaises(ValueError):
            run_sbom_cve_triage(alerts=[bad_alert], services=services, packages=packages)
        # Custom services with alerts=None must also validate default alert canonical services
        with self.assertRaises(ValueError):
            run_sbom_cve_triage(
                services={"only-svc": ServiceManifest("only-svc", ("only-pkg",))},
                packages={"only-pkg": PackageNode("only-pkg", "1.0.0")},
                alerts=None,
            )

        # Bare-string sequences, empty verdict payloads, non-bool flag, and whitespace-duplicate alert_ids fail fast
        with self.assertRaises(TypeError):
            PackageNode("pkg-a", "1.0.0", dependencies="zlib-codec")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            PackageNode("pkg-a", "1.0.0", known_cves="CVE-2026-1042")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ServiceManifest("svc-a", direct_deps="pkg-a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ServiceManifest("svc-a", ("pkg-a",), mitigations=("ab",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CVEAlertSpec(
                "a1", "CVE-2026-1042", "svc", "svc", "AFFECTED:p@1", alias_suggestions="svc"  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            CVEAlertSpec(
                "a2",
                "CVE-2026-1042",
                "svc",
                "svc",
                "AFFECTED:p@1",
                is_false_positive_if_unmitigated="yes",  # type: ignore[arg-type]
            )
        for empty_verdict in ("AFFECTED:", "MITIGATED:", "AFFECTED:   "):
            with self.assertRaises(ValueError):
                CVEAlertSpec("a3", "CVE-2026-1042", "svc", "svc", empty_verdict)
        dup_ws_1 = CVEAlertSpec(
            "dup-ws", "CVE-2026-1042", "checkout-service", "checkout-service", "AFFECTED:zlib-codec@1.2.11"
        )
        dup_ws_2 = CVEAlertSpec(
            "  dup-ws  ", "CVE-2026-1042", "checkout-service", "checkout-service", "AFFECTED:zlib-codec@1.2.11"
        )
        with self.assertRaises(ValueError):
            run_sbom_cve_triage(alerts=[dup_ws_1, dup_ws_2], services=services, packages=packages)


class TestDeterminismCLIsAndBenchmarks(unittest.TestCase):
    """Tests determinism, PYTHONHASHSEED invariance, CLI contracts, and benchmarks."""

    def test_repeated_calls_deterministic_and_stateless(self) -> None:
        first = run_all_use_cases(seed=17)
        mutated = copy.deepcopy(first)
        mutated["use_cases"][0]["metrics"]["reflexion_solved"] = -42
        second = run_all_use_cases(seed=17)
        self.assertEqual(first, second)

    def test_pythonhashseed_invariance_use_cases_and_benchmarks(self) -> None:
        p1 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env(hashseed="1"),
            capture_output=True,
            text=True,
            check=False,
        )
        p42 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env(hashseed="42"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertEqual(p42.returncode, 0, p42.stderr)
        self.assertEqual(p1.stdout, p42.stdout)

        parsed = json.loads(p1.stdout)
        self.assertEqual(
            [u["slug"] for u in parsed["use_cases"]],
            ["ci_pipeline_triage", "sql_query_repair", "sbom_cve_triage"],
        )

        b1 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "3",
                "--seed",
                "7",
            ],
            cwd=str(REPO_ROOT),
            env=_offline_env(hashseed="1"),
            capture_output=True,
            text=True,
            check=False,
        )
        b42 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "3",
                "--seed",
                "7",
            ],
            cwd=str(REPO_ROOT),
            env=_offline_env(hashseed="42"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(b1.returncode, 0, b1.stderr)
        self.assertEqual(b42.returncode, 0, b42.stderr)
        j1 = json.loads(b1.stdout)
        j42 = json.loads(b42.stdout)
        self.assertEqual(
            [x["quality_metrics"] for x in j1["benchmarks"]],
            [x["quality_metrics"] for x in j42["benchmarks"]],
        )

    def test_use_cases_cli_text_and_single_case_modes(self) -> None:
        proc_txt = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--case", "sql_query_repair"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_txt.returncode, 0, proc_txt.stderr)
        self.assertIn("[sql_query_repair]", proc_txt.stdout)
        self.assertNotIn("[ci_pipeline_triage]", proc_txt.stdout)

        # Text-mode CLIs must remain ASCII-safe even under legacy cp437 stdout
        cp437_env = _offline_env()
        cp437_env.pop("PYTHONUTF8", None)
        cp437_env["PYTHONIOENCODING"] = "cp437"
        for mod_cmd in (
            [sys.executable, "-B", "-m", "use_cases"],
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "1"],
        ):
            proc_cp437 = subprocess.run(
                mod_cmd,
                cwd=str(REPO_ROOT),
                env=cp437_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_cp437.returncode, 0, proc_cp437.stderr)

    def test_benchmark_harness_schema_timings_and_validation(self) -> None:
        report = run_benchmarks(runs=3, seed=7)
        self.assertEqual(report["runs"], 3)
        self.assertEqual(report["seed"], 7)

        expected_uc = {
            u["slug"]: u["metrics"] for u in run_all_use_cases(seed=7)["use_cases"]
        }
        self.assertEqual(
            [b["slug"] for b in report["benchmarks"]],
            ["ci_pipeline_triage", "sql_query_repair", "sbom_cve_triage"],
        )

        for entry in report["benchmarks"]:
            self.assertEqual(entry["runs"], 3)
            for key in (
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "ops_per_sec",
                "peak_memory_kb",
                "baseline_mean_ms",
                "baseline_p95_ms",
            ):
                val = entry[key]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val))
                self.assertGreater(val, 0.0)
            self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])
            self.assertEqual(entry["quality_metrics"], expected_uc[entry["slug"]])
            self.assertEqual(len(entry["scaling"]), 3)
            for sc in entry["scaling"]:
                self.assertGreater(sc["mean_ms"], 0.0)
                self.assertGreaterEqual(sc["p95_ms"], 0.0)

        # Verify --runs 1 is honored by scaling entries as well (single sample => mean == p95)
        rep1 = run_benchmarks(runs=1, seed=42)
        for entry in rep1["benchmarks"]:
            self.assertEqual(entry["p50_ms"], entry["p95_ms"])
            for sc in entry["scaling"]:
                self.assertEqual(sc["mean_ms"], sc["p95_ms"])
        sbom_entry = next(b for b in rep1["benchmarks"] if b["slug"] == "sbom_cve_triage")
        self.assertEqual(
            [s["workload_label"] for s in sbom_entry["scaling"]],
            ["4_alerts", "12_alerts", "24_alerts"],
        )

        # Nested tracemalloc must isolate workload peak delta from pre-existing caller heap
        import tracemalloc

        tracemalloc.start()
        try:
            caller_blob = bytearray(256 * 1024)
            nested_rep = run_benchmarks(runs=1, seed=42)
            self.assertEqual(len(caller_blob), 256 * 1024)
            for entry in nested_rep["benchmarks"]:
                self.assertGreater(entry["peak_memory_kb"], 0.0)
                self.assertLess(entry["peak_memory_kb"], 150.0)
        finally:
            tracemalloc.stop()

        with self.assertRaises(ValueError):
            run_benchmarks(runs=0)
        with self.assertRaises(TypeError):
            run_benchmarks(runs=True)
        with self.assertRaises(TypeError):
            run_benchmarks(seed=False)

        bad_cli = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_cli.returncode, 0)


if __name__ == "__main__":
    unittest.main()
