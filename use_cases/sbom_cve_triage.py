"""Practical Use Case 3: Supply-Chain CVE & SBOM Provenance Investigation.

Models a microservice Software Bill of Materials (SBOM) dependency graph and
runtime security control plane inside an ``Environment`` subclass. Demonstrates
how ``ReflexionEngine``, minimal-period ``k``-step cycle detection in
``FailureHeuristic`` (catching ``k=1`` alias misses, ``k=2`` mutual dependencies,
and ``k=3`` circular meta-package loops), and ``EpisodicReflectionBuffer``
prevent false-positive CVE verdicts and unbounded graph traversal.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import random
import re
from typing import Any, Sequence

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

SLUG = "sbom_cve_triage"
TITLE = "Supply-Chain CVE & SBOM Provenance Investigation"
SUMMARY = (
    "Traverses microservice SBOM dependency graphs and runtime security controls "
    "with verbal reflexion to escape circular dependencies and eliminate false-positive CVE alerts."
)

_ACTION_RE = re.compile(r"^(InspectService|ExpandDep|CheckOverrides|Verdict)\[(.+)\]$")
_SIMILAR_RE = re.compile(r"Similar manifests:\s*\[([^\]]+)\]")
_DEPS_RE = re.compile(r"deps=\[([^\]]*)\]")
_CVES_RE = re.compile(r"cves=\[([^\]]*)\]")
_PKG_HEADER_RE = re.compile(r"^Package \[(.+)@([^\]@]+)\]:")
_MITIGATION_RE = re.compile(r"mitigated_by=([A-Za-z0-9_.-]+)\s+for\s+(CVE-\d{4}-\d+)")
_HINT_ACTION_RE = re.compile(r"(InspectService|ExpandDep|CheckOverrides)\[([^\]]+)\]")
_CVE_IN_PROMPT_RE = re.compile(r"\b(CVE-\d{4}-\d+)\b")
_SERVICE_IN_PROMPT_RE = re.compile(r"service '([^']+)'")


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_clean_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    cleaned = " ".join(value.strip().split())
    if ";" in cleaned or "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be single-line and must not contain ';'")
    return cleaned


def _require_str_tuple(name: str, value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of strings, got {type(value).__name__}")
    return tuple(_require_clean_str(f"{name} item", item) for item in value)


def _require_mitigations_tuple(value: Any) -> tuple[tuple[str, str], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(
            f"mitigations must be a sequence of (cve_id, control_id) pairs, got {type(value).__name__}"
        )
    pairs: list[tuple[str, str]] = []
    for item in value:
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            raise TypeError(
                "each mitigation entry must be a 2-element sequence of (cve_id, control_id)"
            )
        cve_id = _require_clean_str("mitigation cve_id", item[0])
        control_id = _require_clean_str("mitigation control_id", item[1])
        pairs.append((cve_id, control_id))
    return tuple(pairs)


@dataclass(frozen=True)
class PackageNode:
    """Single package node in an organization SBOM dependency graph."""

    pkg_id: str
    version: str
    dependencies: tuple[str, ...] = ()
    known_cves: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        norm_pkg = _require_clean_str("pkg_id", self.pkg_id)
        norm_ver = _require_clean_str("version", self.version)
        norm_deps = _require_str_tuple("dependencies", self.dependencies)
        norm_cves = _require_str_tuple("known_cves", self.known_cves)
        object.__setattr__(self, "pkg_id", norm_pkg)
        object.__setattr__(self, "version", norm_ver)
        object.__setattr__(self, "dependencies", norm_deps)
        object.__setattr__(self, "known_cves", norm_cves)


@dataclass(frozen=True)
class ServiceManifest:
    """Deployed microservice manifest with direct deps and mitigating controls."""

    service_id: str
    direct_deps: tuple[str, ...]
    mitigations: tuple[tuple[str, str], ...] = ()  # (cve_id, control_or_override_id)

    def __post_init__(self) -> None:
        norm_svc = _require_clean_str("service_id", self.service_id)
        norm_deps = _require_str_tuple("direct_deps", self.direct_deps)
        norm_mits = _require_mitigations_tuple(self.mitigations)
        object.__setattr__(self, "service_id", norm_svc)
        object.__setattr__(self, "direct_deps", norm_deps)
        object.__setattr__(self, "mitigations", norm_mits)


@dataclass(frozen=True)
class CVEAlertSpec:
    """Security triage alert referencing a service and CVE identifier."""

    alert_id: str
    cve_id: str
    reported_service: str
    canonical_service: str
    expected_verdict: str
    alias_suggestions: tuple[str, ...] = ()
    is_false_positive_if_unmitigated: bool = False

    def __post_init__(self) -> None:
        norm_id = _require_clean_str("alert_id", self.alert_id)
        norm_cve = _require_clean_str("cve_id", self.cve_id)
        norm_reported = _require_clean_str("reported_service", self.reported_service)
        norm_canonical = _require_clean_str("canonical_service", self.canonical_service)
        norm_verdict = _require_clean_str("expected_verdict", self.expected_verdict)
        norm_aliases = _require_str_tuple("alias_suggestions", self.alias_suggestions)
        if not isinstance(self.is_false_positive_if_unmitigated, bool):
            raise TypeError(
                "is_false_positive_if_unmitigated must be a bool, "
                f"got {type(self.is_false_positive_if_unmitigated).__name__}"
            )
        if not norm_verdict.startswith(("AFFECTED:", "MITIGATED:")):
            raise ValueError(
                f"expected_verdict must start with 'AFFECTED:' or 'MITIGATED:', got {norm_verdict!r}"
            )
        payload = norm_verdict.split(":", 1)[1].strip()
        if not payload:
            raise ValueError(
                f"expected_verdict must include a non-empty payload after ':', got {norm_verdict!r}"
            )
        object.__setattr__(self, "alert_id", norm_id)
        object.__setattr__(self, "cve_id", norm_cve)
        object.__setattr__(self, "reported_service", norm_reported)
        object.__setattr__(self, "canonical_service", norm_canonical)
        object.__setattr__(self, "expected_verdict", norm_verdict)
        object.__setattr__(self, "alias_suggestions", norm_aliases)


def build_default_sbom_catalog(
    *,
    seed: int = 42,
    decoy_packages: int = 12,
) -> tuple[dict[str, ServiceManifest], dict[str, PackageNode], list[CVEAlertSpec]]:
    """Build deterministic enterprise SBOM manifests, package graph, and 4 CVE alerts."""
    _require_int("seed", seed)
    _require_int("decoy_packages", decoy_packages, minimum=0)

    services: dict[str, ServiceManifest] = {
        "checkout-service": ServiceManifest(
            service_id="checkout-service",
            direct_deps=("http-router", "logging-core", "metrics-client"),
            mitigations=(),
        ),
        "identity-broker": ServiceManifest(
            service_id="identity-broker",
            direct_deps=("saml-adapter", "logging-core", "cache-driver"),
            mitigations=(("CVE-2026-2188", "ctrl_xxe_disabled"),),
        ),
        "telemetry-ingest": ServiceManifest(
            service_id="telemetry-ingest",
            direct_deps=("otel-bundle", "grpc-wire", "logging-core", "cache-driver"),
            mitigations=(),
        ),
        "billing-gateway": ServiceManifest(
            service_id="billing-gateway",
            direct_deps=("ledger-sdk", "token-auth", "logging-core", "metrics-client"),
            mitigations=(("CVE-2026-4910", "override_jws_signer_0_9_9"),),
        ),
    }

    packages: dict[str, PackageNode] = {
        # Shared benign utility packages present in real microservice SBOMs
        "logging-core": PackageNode("logging-core", "3.4.1", dependencies=()),
        "metrics-client": PackageNode("metrics-client", "2.9.0", dependencies=()),
        "cache-driver": PackageNode("cache-driver", "5.1.3", dependencies=()),
        # Alert 1: alias redirect -> unmitigated vulnerable leaf
        "http-router": PackageNode("http-router", "4.2.1", dependencies=("zlib-codec",)),
        "zlib-codec": PackageNode(
            "zlib-codec", "1.2.11", dependencies=(), known_cves=("CVE-2026-1042",)
        ),
        # Alert 2: deceptive CVE match mitigated by runtime control
        "saml-adapter": PackageNode("saml-adapter", "3.1.0", dependencies=("xml-dom",)),
        "xml-dom": PackageNode(
            "xml-dom", "2.1.0", dependencies=(), known_cves=("CVE-2026-2188",)
        ),
        # Alert 3: 3-node circular meta-package cluster + real vulnerable branch
        "otel-bundle": PackageNode("otel-bundle", "1.8.0", dependencies=("metrics-shim",)),
        "metrics-shim": PackageNode("metrics-shim", "1.8.0", dependencies=("collector-meta",)),
        "collector-meta": PackageNode("collector-meta", "1.8.0", dependencies=("otel-bundle",)),
        "grpc-wire": PackageNode("grpc-wire", "2.4.0", dependencies=("proto-codec",)),
        "proto-codec": PackageNode(
            "proto-codec", "3.0.4", dependencies=(), known_cves=("CVE-2026-3305",)
        ),
        # Alert 4: alias miss + 2-node dependency cycle + lockfile override mitigation
        "ledger-sdk": PackageNode("ledger-sdk", "2.0.1", dependencies=("audit-common",)),
        "audit-common": PackageNode("audit-common", "2.0.1", dependencies=("ledger-sdk",)),
        "token-auth": PackageNode("token-auth", "1.5.2", dependencies=("jws-signer",)),
        "jws-signer": PackageNode(
            "jws-signer", "0.9.3", dependencies=(), known_cves=("CVE-2026-4910",)
        ),
    }

    rng = random.Random(seed)
    for i in range(decoy_packages):
        pkg_name = f"corp-util-{i:03d}"
        major = rng.randint(1, 5)
        minor = rng.randint(0, 19)
        patch = rng.randint(0, 9)
        dep_tuple = (f"corp-util-{i - 1:03d}",) if i > 0 and i % 3 == 0 else ()
        packages[pkg_name] = PackageNode(
            pkg_id=pkg_name,
            version=f"{major}.{minor}.{patch}",
            dependencies=dep_tuple,
            known_cves=(),
        )

    alerts = [
        CVEAlertSpec(
            alert_id="cve-alias-redirect",
            cve_id="CVE-2026-1042",
            reported_service="checkout-api-v1",
            canonical_service="checkout-service",
            expected_verdict="AFFECTED:zlib-codec@1.2.11",
            alias_suggestions=("checkout-service", "billing-gateway"),
            is_false_positive_if_unmitigated=False,
        ),
        CVEAlertSpec(
            alert_id="cve-false-positive-mitigation",
            cve_id="CVE-2026-2188",
            reported_service="identity-broker",
            canonical_service="identity-broker",
            expected_verdict="MITIGATED:ctrl_xxe_disabled",
            alias_suggestions=(),
            is_false_positive_if_unmitigated=True,
        ),
        CVEAlertSpec(
            alert_id="cve-circular-dep-cycle",
            cve_id="CVE-2026-3305",
            reported_service="telemetry-ingest",
            canonical_service="telemetry-ingest",
            expected_verdict="AFFECTED:proto-codec@3.0.4",
            alias_suggestions=(),
            is_false_positive_if_unmitigated=False,
        ),
        CVEAlertSpec(
            alert_id="cve-layered-alias-and-override",
            cve_id="CVE-2026-4910",
            reported_service="billing-legacy-gw",
            canonical_service="billing-gateway",
            expected_verdict="MITIGATED:override_jws_signer_0_9_9",
            alias_suggestions=("billing-gateway", "checkout-service"),
            is_false_positive_if_unmitigated=True,
        ),
    ]
    return services, packages, alerts


class SBOMGraphEnv(Environment):
    """Episodic SBOM provenance & security control traversal environment."""

    def __init__(
        self,
        alert: CVEAlertSpec,
        services: dict[str, ServiceManifest],
        packages: dict[str, PackageNode],
    ) -> None:
        self.alert = alert
        self._services = dict(services)
        self._packages = dict(packages)
        self.name = f"sbom_cve:{alert.alert_id}"
        self.task_prompt = (
            f"Triage {alert.cve_id} reported on service '{alert.reported_service}': "
            "verify transitive dependency exposure and runtime/lockfile mitigations, "
            "then submit Verdict[AFFECTED:<pkg>@<ver>] or Verdict[MITIGATED:<control>]."
        )
        self.total_milestones = 3
        self._resolved_service: str | None = None
        self._discovered_aliases: list[str] = []
        self._expanded_packages: list[str] = []
        self._controls_checked: set[str] = set()
        self._milestones: list[str] = []
        self._done = False
        self.final_verdict: str | None = None
        self._canonical_reachable_pkgs: frozenset[str] = self._compute_canonical_reachable()
        self.reset()

    def _compute_canonical_reachable(self) -> frozenset[str]:
        manifest = self._services.get(self.alert.canonical_service)
        if manifest is None:
            return frozenset()
        visited: set[str] = set()
        stack: list[str] = list(manifest.direct_deps)
        while stack:
            pkg = stack.pop()
            if pkg in visited:
                continue
            visited.add(pkg)
            node = self._packages.get(pkg)
            if node is not None:
                for dep in node.dependencies:
                    if dep not in visited:
                        stack.append(dep)
        return frozenset(visited)

    def reset(self) -> str:
        self._resolved_service = None
        self._discovered_aliases = []
        self._expanded_packages = []
        self._controls_checked = set()
        self._milestones = []
        self._done = False
        self.final_verdict = None
        return (
            f"{self.task_prompt} | Actions: InspectService[name], ExpandDep[pkg], "
            "CheckOverrides[service], Verdict[status]."
        )

    def state_summary(self) -> str:
        svc = self._resolved_service or "none"
        return (
            f"alert={self.alert.alert_id}|service={svc}"
            f"|expanded={len(self._expanded_packages)}|controls={len(self._controls_checked)}"
        )

    def available_actions(self) -> list[str]:
        if self._done:
            return []
        actions = [
            f"InspectService[{self.alert.reported_service}]",
        ]
        for sugg in self._discovered_aliases:
            act = f"InspectService[{sugg}]"
            if act not in actions:
                actions.append(act)
        if self._resolved_service is not None:
            svc = self._services[self._resolved_service]
            actions.append(f"CheckOverrides[{svc.service_id}]")
            for dep in svc.direct_deps:
                act = f"ExpandDep[{dep}]"
                if act not in actions:
                    actions.append(act)
            for pkg_name in self._expanded_packages:
                node = self._packages.get(pkg_name)
                if node is not None:
                    for child in node.dependencies:
                        act = f"ExpandDep[{child}]"
                        if act not in actions:
                            actions.append(act)
        return actions

    def _record_milestone(self, tag: str) -> None:
        if tag not in self._milestones:
            self._milestones.append(tag)

    def step(self, action: str) -> StepOutcome:
        if self._done:
            return StepOutcome(
                observation="SBOM triage trial has already terminated.",
                reward=0.0,
                done=True,
                is_success=False,
                milestones=tuple(self._milestones),
            )

        cleaned = " ".join(action.strip().split())
        match = _ACTION_RE.match(cleaned)
        if not match:
            return StepOutcome(
                observation=(
                    f"Malformed action {cleaned!r}. Expected InspectService[...], "
                    "ExpandDep[...], CheckOverrides[...], or Verdict[...]."
                ),
                reward=0.0,
                done=False,
                is_success=False,
                milestones=tuple(self._milestones),
            )

        verb, arg = match.group(1), match.group(2).strip()

        if verb == "InspectService":
            manifest = self._services.get(arg)
            if manifest is None:
                suggestions = (
                    self.alert.alias_suggestions
                    if arg == self.alert.reported_service and self.alert.alias_suggestions
                    else tuple(sorted(self._services)[:2])
                )
                for sugg in suggestions:
                    if sugg not in self._discovered_aliases:
                        self._discovered_aliases.append(sugg)
                sug_str = ", ".join(suggestions)
                obs = (
                    f"Manifest {arg!r} not found in SBOM index. "
                    f"Similar manifests: [{sug_str}]."
                )
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

            self._resolved_service = manifest.service_id
            self._record_milestone(f"service:{manifest.service_id}")
            deps_str = ", ".join(manifest.direct_deps)
            obs = f"Service [{manifest.service_id}]: deps=[{deps_str}]"
            return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        if verb == "ExpandDep":
            node = self._packages.get(arg)
            if node is None:
                obs = f"Package {arg!r} not found in SBOM catalog."
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if arg not in self._expanded_packages:
                self._expanded_packages.append(arg)
            if (
                self.alert.cve_id in node.known_cves
                and f"service:{self.alert.canonical_service}" in self._milestones
                and node.pkg_id in self._canonical_reachable_pkgs
            ):
                self._record_milestone(f"located_cve:{node.pkg_id}")
            deps_str = ", ".join(node.dependencies)
            cves_str = ", ".join(node.known_cves)
            obs = (
                f"Package [{node.pkg_id}@{node.version}]: "
                f"deps=[{deps_str}] | cves=[{cves_str}]"
            )
            return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        if verb == "CheckOverrides":
            manifest = self._services.get(arg)
            if manifest is None:
                obs = f"Cannot check controls for unknown service {arg!r}."
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            self._controls_checked.add(manifest.service_id)
            self._record_milestone(f"controls:{manifest.service_id}")
            mit_map = dict(manifest.mitigations)
            control = mit_map.get(self.alert.cve_id)
            if control:
                obs = (
                    f"Controls [{manifest.service_id}]: "
                    f"mitigated_by={control} for {self.alert.cve_id}."
                )
            else:
                obs = (
                    f"Controls [{manifest.service_id}]: "
                    f"no active mitigation for {self.alert.cve_id}."
                )
            return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        # Verdict[...]
        self._done = True
        self.final_verdict = arg
        has_inspected_canonical = f"service:{self.alert.canonical_service}" in self._milestones
        has_located_cve = any(m.startswith("located_cve:") for m in self._milestones)
        has_checked_controls = self.alert.canonical_service in self._controls_checked
        if arg == self.alert.expected_verdict:
            if arg.startswith("MITIGATED:") and not (
                has_inspected_canonical and has_located_cve and has_checked_controls
            ):
                obs = (
                    f"Rejected ungrounded verdict {arg!r}: VEX mitigation requires inspecting "
                    f"service '{self.alert.canonical_service}', locating the vulnerable package "
                    "in its SBOM graph, and verifying that service's controls."
                )
                return StepOutcome(obs, 0.0, True, False, tuple(self._milestones))
            if arg.startswith("AFFECTED:") and not (
                has_inspected_canonical and has_located_cve
            ):
                obs = (
                    f"Rejected ungrounded verdict {arg!r}: service "
                    f"'{self.alert.canonical_service}' and the vulnerable package must be "
                    "inspected in the SBOM dependency graph."
                )
                return StepOutcome(obs, 0.0, True, False, tuple(self._milestones))
            self._record_milestone("verified_verdict")
            obs = f"Verified triage verdict {arg!r} for {self.alert.cve_id}. Alert closed."
            return StepOutcome(obs, 1.0, True, True, tuple(self._milestones))

        if arg.startswith("AFFECTED:") and self.alert.expected_verdict.startswith("MITIGATED:"):
            svc_name = self._resolved_service or self.alert.canonical_service
            obs = (
                f"Rejected false-positive verdict {arg!r}: service '{svc_name}' has "
                f"unverified runtime controls or lockfile overrides mitigating {self.alert.cve_id}."
            )
        else:
            obs = f"Rejected triage verdict {arg!r} for {self.alert.cve_id}: evidence mismatch."
        return StepOutcome(obs, 0.0, True, False, tuple(self._milestones))


class SBOMTriageActor(Actor):
    """Greedy-first SBOM graph crawler conditioned purely on ``ActorContext``."""

    def select_action(self, context: ActorContext) -> str:
        avoid_set = set(parse_avoid_actions_from_context(context.reflection_context))
        plans = parse_corrective_plans_from_context(context.reflection_context)

        cve_match = _CVE_IN_PROMPT_RE.search(context.task_prompt)
        target_cve = cve_match.group(1) if cve_match else ""
        svc_match = _SERVICE_IN_PROMPT_RE.search(context.task_prompt)
        reported_service = svc_match.group(1) if svc_match else ""

        hinted_services: list[str] = []
        hinted_controls: list[str] = []
        for plan in plans:
            for m in _HINT_ACTION_RE.finditer(plan):
                verb, arg = m.group(1), m.group(2).strip()
                act = f"{verb}[{arg}]"
                if act in avoid_set:
                    continue
                if verb == "InspectService" and arg not in hinted_services:
                    hinted_services.append(arg)
                elif verb == "CheckOverrides" and arg not in hinted_controls:
                    hinted_controls.append(arg)

        resolved_service: str | None = None
        service_direct_deps: list[str] = []
        discovered_transitive_deps: list[str] = []
        expanded_once: set[str] = set()
        controls_checked: set[str] = set()
        discovered_mitigation: str | None = None
        discovered_vuln: str | None = None

        for rec in context.trajectory:
            if rec.observation.startswith("Service ["):
                m_svc = re.match(r"^Service \[([^\]]+)\]:", rec.observation)
                if m_svc:
                    resolved_service = m_svc.group(1)
                m_deps = _DEPS_RE.search(rec.observation)
                if m_deps:
                    service_direct_deps = [
                        d.strip() for d in m_deps.group(1).split(",") if d.strip()
                    ]
            elif rec.observation.startswith("Package ["):
                m_pkg = _PKG_HEADER_RE.match(rec.observation)
                if m_pkg:
                    pkg_id, pkg_ver = m_pkg.group(1), m_pkg.group(2)
                    expanded_once.add(pkg_id)
                    m_deps = _DEPS_RE.search(rec.observation)
                    if m_deps:
                        for child in (
                            d.strip() for d in m_deps.group(1).split(",") if d.strip()
                        ):
                            if child not in discovered_transitive_deps:
                                discovered_transitive_deps.append(child)
                    m_cves = _CVES_RE.search(rec.observation)
                    if m_cves:
                        cves = [c.strip() for c in m_cves.group(1).split(",") if c.strip()]
                        if target_cve and target_cve in cves:
                            discovered_vuln = f"{pkg_id}@{pkg_ver}"
            elif rec.observation.startswith("Controls ["):
                m_c = re.match(r"^Controls \[([^\]]+)\]:", rec.observation)
                if m_c:
                    controls_checked.add(m_c.group(1))
                m_mit = _MITIGATION_RE.search(rec.observation)
                if m_mit and (not target_cve or m_mit.group(2) == target_cve):
                    discovered_mitigation = m_mit.group(1)

        # 1. Submit MITIGATED verdict only once both package provenance and control are verified
        if discovered_mitigation is not None and discovered_vuln is not None:
            verdict_act = f"Verdict[MITIGATED:{discovered_mitigation}]"
            if verdict_act not in avoid_set:
                return verdict_act

        # 2. If a vulnerable package was located and AFFECTED verdict is not banned, submit it
        if discovered_vuln is not None:
            verdict_act = f"Verdict[AFFECTED:{discovered_vuln}]"
            if verdict_act not in avoid_set:
                return verdict_act

        # 3. Resolve service manifest first
        if resolved_service is None:
            initial_act = f"InspectService[{reported_service}]"
            if initial_act not in avoid_set:
                return initial_act
            for svc in hinted_services:
                act = f"InspectService[{svc}]"
                if act not in avoid_set:
                    return act
            return initial_act

        # 4. If reflections directed checking runtime overrides/controls, do it immediately
        for svc in hinted_controls:
            if svc == resolved_service and svc not in controls_checked:
                return f"CheckOverrides[{svc}]"

        # 5. Greedy depth-first dependency expansion following the most recent observation
        if context.trajectory and context.trajectory[-1].observation.startswith("Package ["):
            m_deps = _DEPS_RE.search(context.trajectory[-1].observation)
            if m_deps:
                child_deps = [d.strip() for d in m_deps.group(1).split(",") if d.strip()]
                for child in child_deps:
                    act = f"ExpandDep[{child}]"
                    if act not in avoid_set:
                        return act

        # 6. Backtrack to unvisited transitive siblings before remaining direct dependencies
        for dep in discovered_transitive_deps + service_direct_deps:
            act = f"ExpandDep[{dep}]"
            if act not in avoid_set and dep not in expanded_once:
                return act

        # 7. Check overrides if not yet checked
        if resolved_service not in controls_checked:
            return f"CheckOverrides[{resolved_service}]"

        return f"Verdict[AFFECTED:{discovered_vuln or 'unknown'}]"


class RandomizedSBOMActor(Actor):
    """Seeded stochastic memoryless SBOM explorer baseline (no verbal memory)."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def select_action(self, context: ActorContext) -> str:
        cve_match = _CVE_IN_PROMPT_RE.search(context.task_prompt)
        target_cve = cve_match.group(1) if cve_match else ""

        discovered_vuln: str | None = None
        discovered_mitigation: str | None = None
        for rec in context.trajectory:
            m_mit = _MITIGATION_RE.search(rec.observation)
            if m_mit and (not target_cve or m_mit.group(2) == target_cve):
                discovered_mitigation = m_mit.group(1)
            if rec.observation.startswith("Package ["):
                m_pkg = _PKG_HEADER_RE.match(rec.observation)
                m_cves = _CVES_RE.search(rec.observation)
                if m_pkg and m_cves:
                    cves = [c.strip() for c in m_cves.group(1).split(",") if c.strip()]
                    if target_cve and target_cve in cves:
                        discovered_vuln = f"{m_pkg.group(1)}@{m_pkg.group(2)}"

        if discovered_vuln is not None and discovered_mitigation is not None:
            return f"Verdict[MITIGATED:{discovered_mitigation}]"
        if discovered_vuln is not None:
            if self._rng.random() < 0.70:
                return f"Verdict[AFFECTED:{discovered_vuln}]"

        avail = list(context.available_actions)
        if not avail:
            return "Verdict[AFFECTED:unknown]"
        return self._rng.choice(avail)


class SBOMSelfReflector(SelfReflector):
    """Distills SBOM alias misses, circular dependency cycles, and false positives."""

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
                sim_match = _SIMILAR_RE.search(first_obs)
                if sim_match:
                    candidates = [
                        c.strip() for c in sim_match.group(1).split(",") if c.strip()
                    ]
                    suggested = candidates[0] if candidates else ""
                    diagnosis = (
                        f"Trial {trial_index} stalled repeating unindexed manifest lookup "
                        f"'{first_act}' {heuristic_decision.repetitions} times."
                    )
                    plan = (
                        f"Do not repeat '{first_act}'. Query canonical manifest "
                        f"InspectService[{suggested}] instead."
                        if suggested
                        else f"Do not repeat '{first_act}'; query an indexed service manifest."
                    )
                else:
                    chain = " -> ".join(a for a, _ in heuristic_decision.repeated_pattern)
                    diagnosis = (
                        f"Trial {trial_index} entered a {heuristic_decision.cycle_length}-node "
                        f"circular SBOM dependency cycle [{chain}] repeated "
                        f"{heuristic_decision.repetitions} times."
                    )
                    plan = (
                        f"Avoid circular dependency entry '{first_act}' and expand "
                        "alternative service dependency branches."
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

            bad = tuple(dict.fromkeys(r.action for r in trajectory[-2:]))
            diagnosis = (
                f"Trial {trial_index} exhausted step budget ({len(trajectory)} steps) "
                "without converging on a verified CVE triage verdict."
            )
            plan = "Avoid redundant SBOM expansions and check service runtime controls early."
            return ReflectionEntry(
                trial_index=trial_index,
                failure_mode=heuristic_decision.reason,
                score=evaluation.score,
                diagnosis=diagnosis,
                avoid_actions=bad,
                corrective_plan=plan,
                summary_text=f"{diagnosis} Plan: {plan}",
            )

        if not trajectory:
            return ReflectionEntry(
                trial_index=trial_index,
                failure_mode="empty_trajectory",
                score=evaluation.score,
                diagnosis=f"Trial {trial_index} produced no SBOM actions.",
                avoid_actions=(),
                corrective_plan="Start by inspecting the reported service manifest.",
            )

        last_step = trajectory[-1]
        svc_match = _SERVICE_IN_PROMPT_RE.search(last_step.observation)
        svc_name = svc_match.group(1) if svc_match else ""
        if not svc_name:
            for rec in trajectory:
                m_s = re.match(r"^Service \[([^\]]+)\]:", rec.observation)
                if m_s:
                    svc_name = m_s.group(1)
                    break

        if "false-positive" in last_step.observation.lower() and svc_name:
            diagnosis = (
                f"Trial {trial_index} submitted premature false-positive '{last_step.action}' "
                f"before inspecting runtime controls and lockfile overrides on '{svc_name}'."
            )
            plan = (
                f"Do not submit '{last_step.action}'. Execute CheckOverrides[{svc_name}] "
                "to verify whether the CVE is mitigated before issuing Verdict."
            )
            failure_mode = "false_positive_verdict"
        else:
            diagnosis = (
                f"Trial {trial_index} failed triage verification on '{last_step.action}': "
                f"{last_step.observation}"
            )
            plan = (
                f"Avoid '{last_step.action}' and verify both transitive packages and "
                "runtime controls before submitting Verdict."
            )
            failure_mode = "incorrect_verdict"

        return ReflectionEntry(
            trial_index=trial_index,
            failure_mode=failure_mode,
            score=evaluation.score,
            diagnosis=diagnosis,
            avoid_actions=(last_step.action,),
            corrective_plan=plan,
            summary_text=f"{diagnosis} Plan: {plan}",
        )


def _run_alert_mode(
    alert: CVEAlertSpec,
    services: dict[str, ServiceManifest],
    packages: dict[str, PackageNode],
    *,
    actor: Actor,
    omega: int,
    epsilon: int,
    max_reflections: int,
    max_trials: int,
    stagnation_patience: int | None,
    enable_reflection: bool,
) -> tuple[RunResult, str | None]:
    env = SBOMGraphEnv(alert, services, packages)
    engine = ReflexionEngine(
        env=env,
        actor=actor,
        evaluator=TrajectoryEvaluator(),
        reflector=SBOMSelfReflector(),
        heuristic=FailureHeuristic(omega=omega, epsilon=epsilon),
        memory=EpisodicReflectionBuffer(max_reflections=max_reflections),
        termination=TerminationController(
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
        ),
        enable_reflection=enable_reflection,
    )
    res = engine.run()
    return res, env.final_verdict


def run_sbom_cve_triage(
    alerts: Sequence[CVEAlertSpec] | None = None,
    *,
    services: dict[str, ServiceManifest] | None = None,
    packages: dict[str, PackageNode] | None = None,
    seed: int = 42,
    decoy_packages: int = 12,
    omega: int = 2,
    epsilon: int = 12,
    max_reflections: int = 3,
    max_trials: int = 5,
    stagnation_patience: int | None = 2,
) -> dict[str, Any]:
    """Run SBOM CVE provenance investigation comparing Reflexion vs baselines.

    Args:
        alerts: Optional custom list of ``CVEAlertSpec`` (defaults to 4 built-in alerts).
        services: Optional custom service manifests map (deep-copied).
        packages: Optional custom package graph map (deep-copied).
        seed: Deterministic seed for decoy SBOM generation and stochastic baseline.
        decoy_packages: Extra synthetic packages inserted into the SBOM catalog (>= 0).
        omega: Cycle repetition threshold ``Omega`` (>= 2).
        epsilon: Per-trial step budget ``epsilon`` (>= 1).
        max_reflections: Bounded FIFO critique buffer size (>= 0).
        max_trials: Maximum episodic trials per alert (>= 1).
        stagnation_patience: Consecutive duplicate non-improving trials before halt (>= 1 or None).

    Returns:
        Structured dictionary with ``slug``, ``title``, ``summary``, ``metrics``, and ``result``.
    """
    _require_int("seed", seed)
    _require_int("decoy_packages", decoy_packages, minimum=0)
    _require_int("omega", omega, minimum=2)
    _require_int("epsilon", epsilon, minimum=1)
    _require_int("max_reflections", max_reflections, minimum=0)
    _require_int("max_trials", max_trials, minimum=1)
    if stagnation_patience is not None:
        _require_int("stagnation_patience", stagnation_patience, minimum=1)

    default_services, default_packages, default_alerts = build_default_sbom_catalog(
        seed=seed, decoy_packages=decoy_packages
    )

    if services is not None:
        if not isinstance(services, dict) or not services:
            raise ValueError("services must be a non-empty dict of ServiceManifest")
        svc_map = copy.deepcopy(services)
        for k, v in svc_map.items():
            if not isinstance(v, ServiceManifest) or k != v.service_id:
                raise ValueError(f"Invalid ServiceManifest entry for key {k!r}")
    else:
        svc_map = default_services

    if packages is not None:
        if not isinstance(packages, dict) or not packages:
            raise ValueError("packages must be a non-empty dict of PackageNode")
        pkg_map = copy.deepcopy(packages)
        for k, v in pkg_map.items():
            if not isinstance(v, PackageNode) or k != v.pkg_id:
                raise ValueError(f"Invalid PackageNode entry for key {k!r}")
    else:
        pkg_map = default_packages

    if alerts is not None:
        if isinstance(alerts, (str, bytes)) or not isinstance(alerts, Sequence):
            raise TypeError("alerts must be a sequence of CVEAlertSpec")
        if len(alerts) == 0:
            raise ValueError("alerts must contain at least one CVEAlertSpec")
        alert_list = []
        seen_ids: set[str] = set()
        for item in alerts:
            if not isinstance(item, CVEAlertSpec):
                raise TypeError(f"Expected CVEAlertSpec, got {type(item).__name__}")
            if item.alert_id in seen_ids:
                raise ValueError(f"Duplicate alert_id: {item.alert_id!r}")
            seen_ids.add(item.alert_id)
            alert_list.append(item)
    else:
        alert_list = default_alerts

    for item in alert_list:
        if item.canonical_service not in svc_map:
            raise ValueError(
                f"Alert {item.alert_id!r} references unknown canonical_service {item.canonical_service!r}"
            )

    alert_reports: list[dict[str, Any]] = []
    refl_solved = 0
    mem0_solved = 0
    rand_solved = 0
    win1_solved = 0
    refl_total_steps = 0
    mem0_total_steps = 0
    rand_total_steps = 0
    false_positives_prevented = 0
    cycle_aborts = 0
    max_cycle_period = 0
    steps_saved = 0
    max_active_mem = 0
    total_evictions = 0
    trials_on_solved: list[int] = []

    for idx, alert in enumerate(alert_list):
        refl_res, refl_verdict = _run_alert_mode(
            alert,
            svc_map,
            pkg_map,
            actor=SBOMTriageActor(),
            omega=omega,
            epsilon=epsilon,
            max_reflections=max_reflections,
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=True,
        )
        mem0_res, mem0_verdict = _run_alert_mode(
            alert,
            svc_map,
            pkg_map,
            actor=SBOMTriageActor(),
            omega=omega,
            epsilon=epsilon,
            max_reflections=0,
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=False,
        )
        rand_res, _ = _run_alert_mode(
            alert,
            svc_map,
            pkg_map,
            actor=RandomizedSBOMActor(seed=seed + idx * 131 + 7),
            omega=omega,
            epsilon=epsilon,
            max_reflections=0,
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=False,
        )
        win1_res, _ = _run_alert_mode(
            alert,
            svc_map,
            pkg_map,
            actor=SBOMTriageActor(),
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
        if mem0_res.solved:
            mem0_solved += 1
        if rand_res.solved:
            rand_solved += 1
        if win1_res.solved:
            win1_solved += 1

        refl_total_steps += refl_res.total_steps
        mem0_total_steps += mem0_res.total_steps
        rand_total_steps += rand_res.total_steps

        if (
            alert.is_false_positive_if_unmitigated
            and refl_res.solved
            and refl_verdict == alert.expected_verdict
            and any(
                t.reflection is not None
                and t.reflection.failure_mode == "false_positive_verdict"
                for t in refl_res.trials
            )
        ):
            false_positives_prevented += 1

        max_active_mem = max(max_active_mem, len(refl_res.active_reflections))
        total_evictions += refl_res.evicted_reflections_count

        alert_cycles = 0
        alert_max_k = 0
        for trial in refl_res.trials:
            if trial.heuristic_decision.triggered and trial.heuristic_decision.reason in (
                "single_step_cycle",
                "multi_step_cycle",
            ):
                alert_cycles += 1
                cycle_aborts += 1
                alert_max_k = max(alert_max_k, trial.heuristic_decision.cycle_length)
                max_cycle_period = max(
                    max_cycle_period, trial.heuristic_decision.cycle_length
                )
                steps_saved += max(0, epsilon - len(trial.steps))

        alert_reports.append(
            {
                "alert_id": alert.alert_id,
                "cve_id": alert.cve_id,
                "reported_service": alert.reported_service,
                "canonical_service": alert.canonical_service,
                "expected_verdict": alert.expected_verdict,
                "reflexion_verdict": refl_verdict,
                "memoryless_verdict": mem0_verdict,
                "reflexion_solved": refl_res.solved,
                "reflexion_trials": len(refl_res.trials),
                "reflexion_steps": refl_res.total_steps,
                "active_reflections": len(refl_res.active_reflections),
                "evicted_reflections": refl_res.evicted_reflections_count,
                "cycle_aborts": alert_cycles,
                "max_cycle_period": alert_max_k,
                "memoryless_solved": mem0_res.solved,
                "randomized_baseline_solved": rand_res.solved,
                "window1_ablation_solved": win1_res.solved,
            }
        )

    total = len(alert_list)
    metrics = {
        "total_alerts": total,
        "catalog_packages": len(pkg_map),
        "reflexion_solved": refl_solved,
        "memoryless_solved": mem0_solved,
        "randomized_baseline_solved": rand_solved,
        "window1_ablation_solved": win1_solved,
        "reflexion_accuracy": round(refl_solved / total, 4),
        "memoryless_accuracy": round(mem0_solved / total, 4),
        "randomized_accuracy": round(rand_solved / total, 4),
        "window1_accuracy": round(win1_solved / total, 4),
        "false_positives_prevented": false_positives_prevented,
        "cycle_aborts_triggered": cycle_aborts,
        "max_cycle_period_detected": max_cycle_period,
        "steps_saved_by_heuristic": steps_saved,
        "mean_trials_to_solve": round(
            sum(trials_on_solved) / len(trials_on_solved), 3
        )
        if trials_on_solved
        else 0.0,
        "reflexion_total_steps": refl_total_steps,
        "memoryless_total_steps": mem0_total_steps,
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
                "decoy_packages": decoy_packages,
                "omega": omega,
                "epsilon": epsilon,
                "max_reflections": max_reflections,
                "max_trials": max_trials,
                "stagnation_patience": stagnation_patience,
            },
            "alerts": alert_reports,
        },
    }
