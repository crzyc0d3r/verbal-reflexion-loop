"""Practical offline use cases exercising ``verbal_reflexion``."""

from __future__ import annotations

from typing import Any

from .ci_pipeline_triage import (
    CIIncidentSpec,
    CIPipelineEnv,
    CIRemediationActor,
    CIRemediationReflector,
    RandomizedMemorylessCIActor,
    SLUG as CI_PIPELINE_TRIAGE_SLUG,
    SUMMARY as CI_PIPELINE_TRIAGE_SUMMARY,
    TITLE as CI_PIPELINE_TRIAGE_TITLE,
    default_ci_incidents,
    run_ci_pipeline_triage,
)
from .sbom_cve_triage import (
    CVEAlertSpec,
    PackageNode,
    RandomizedSBOMActor,
    SBOMGraphEnv,
    SBOMSelfReflector,
    SBOMTriageActor,
    SLUG as SBOM_CVE_TRIAGE_SLUG,
    SUMMARY as SBOM_CVE_TRIAGE_SUMMARY,
    TITLE as SBOM_CVE_TRIAGE_TITLE,
    ServiceManifest,
    build_default_sbom_catalog,
    run_sbom_cve_triage,
)
from .sql_query_repair import (
    BUILTIN_SQL_TASK_IDS,
    SLUG as SQL_QUERY_REPAIR_SLUG,
    SUMMARY as SQL_QUERY_REPAIR_SUMMARY,
    TITLE as SQL_QUERY_REPAIR_TITLE,
    SQLRepairActor,
    SQLSandboxEnv,
    SQLSelfReflector,
    SQLTaskSpec,
    SQLValidationEvaluator,
    build_analytics_database,
    default_sql_tasks,
    run_sql_query_repair,
)

USE_CASE_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "slug": CI_PIPELINE_TRIAGE_SLUG,
        "title": CI_PIPELINE_TRIAGE_TITLE,
        "summary": CI_PIPELINE_TRIAGE_SUMMARY,
        "module": f"use_cases/{CI_PIPELINE_TRIAGE_SLUG}.py",
        "runner": run_ci_pipeline_triage,
    },
    {
        "slug": SQL_QUERY_REPAIR_SLUG,
        "title": SQL_QUERY_REPAIR_TITLE,
        "summary": SQL_QUERY_REPAIR_SUMMARY,
        "module": f"use_cases/{SQL_QUERY_REPAIR_SLUG}.py",
        "runner": run_sql_query_repair,
    },
    {
        "slug": SBOM_CVE_TRIAGE_SLUG,
        "title": SBOM_CVE_TRIAGE_TITLE,
        "summary": SBOM_CVE_TRIAGE_SUMMARY,
        "module": f"use_cases/{SBOM_CVE_TRIAGE_SLUG}.py",
        "runner": run_sbom_cve_triage,
    },
)


def run_all_use_cases(*, seed: int = 42) -> dict[str, Any]:
    """Execute all registered practical use cases deterministically offline."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    outputs = [entry["runner"](seed=seed) for entry in USE_CASE_REGISTRY]
    return {"use_cases": outputs}


__all__ = [
    "BUILTIN_SQL_TASK_IDS",
    "CIIncidentSpec",
    "CIPipelineEnv",
    "CIRemediationActor",
    "CIRemediationReflector",
    "CVEAlertSpec",
    "PackageNode",
    "RandomizedMemorylessCIActor",
    "RandomizedSBOMActor",
    "SBOMGraphEnv",
    "SBOMSelfReflector",
    "SBOMTriageActor",
    "SQLRepairActor",
    "SQLSandboxEnv",
    "SQLSelfReflector",
    "SQLTaskSpec",
    "SQLValidationEvaluator",
    "ServiceManifest",
    "USE_CASE_REGISTRY",
    "build_analytics_database",
    "build_default_sbom_catalog",
    "default_ci_incidents",
    "default_sql_tasks",
    "run_all_use_cases",
    "run_ci_pipeline_triage",
    "run_sbom_cve_triage",
    "run_sql_query_repair",
]
