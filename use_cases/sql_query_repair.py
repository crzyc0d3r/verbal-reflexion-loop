"""Practical Use Case 2: Execution-Guided SQL Analytics Query Synthesis & Repair.

Uses Python's standard-library ``sqlite3`` engine inside an ``Environment``
subclass to execute real candidate SQL queries, surface live SQLite syntax/schema
errors and aggregate invariant mismatches (unfiltered cancelled orders, missing
FX conversion, 1-to-many refund join fanout, integer-division truncation), and
drive cross-trial repair via ``ReflexionEngine``, ``FailureHeuristic``, and
``EpisodicReflectionBuffer``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import re
import sqlite3
from typing import Any, Callable, Sequence

from verbal_reflexion import (
    Actor,
    ActorContext,
    Environment,
    EpisodicReflectionBuffer,
    EvaluationSignal,
    Evaluator,
    FailureHeuristic,
    HeuristicDecision,
    ReflectionEntry,
    ReflexionEngine,
    RunResult,
    SelfReflector,
    StepOutcome,
    StepRecord,
    TerminationController,
    parse_avoid_actions_from_context,
    parse_corrective_plans_from_context,
)

SLUG = "sql_query_repair"
TITLE = "Execution-Guided SQL Analytics Query Synthesis & Repair"
SUMMARY = (
    "Executes candidate analytics SQL against a live in-memory SQLite database "
    "and converts schema errors, cycle stalls, and aggregate invariant mismatches "
    "into bounded episodic critiques."
)

_ALLOWED_TABLES = frozenset({"customers", "exchange_rates", "orders", "refunds"})
BUILTIN_SQL_TASK_IDS = frozenset(
    {
        "tier_completed_usd_revenue",
        "active_enterprise_by_region",
        "regional_net_revenue_after_refunds",
        "monthly_sla_breach_rate",
    }
)
_DISALLOWED_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM|ANALYZE)\b",
    re.IGNORECASE,
)
_DIRECTIVE_RE = re.compile(r"\bdirective:([a-z0-9_]+)\b")
_FAIL_CODE_RE = re.compile(r"\[code=([a-z0-9_]+)\]")


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class SQLTaskSpec:
    """Declarative specification for an offline SQL analytics synthesis task."""

    task_id: str
    question: str
    expected_columns: tuple[str, ...]
    reference_sql: str
    required_milestones: int

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(self.expected_columns, tuple):
            raise TypeError(
                f"expected_columns must be a tuple of column names, got {type(self.expected_columns).__name__}"
            )
        if not self.expected_columns or not all(
            isinstance(c, str) and c.strip() for c in self.expected_columns
        ):
            raise ValueError("expected_columns must be a non-empty tuple of non-empty column names")
        if not isinstance(self.reference_sql, str) or not self.reference_sql.strip():
            raise ValueError("reference_sql must be a non-empty SQL string")
        cleaned_sql = " ".join(self.reference_sql.strip().split())
        if (
            ";" in cleaned_sql
            or not re.match(r"^(SELECT|WITH)\b", cleaned_sql, re.IGNORECASE)
            or _DISALLOWED_SQL_RE.search(cleaned_sql)
        ):
            raise ValueError("reference_sql must be a single read-only SELECT/WITH query")
        _require_int("required_milestones", self.required_milestones, minimum=1)
        object.__setattr__(self, "task_id", self.task_id.strip())
        object.__setattr__(
            self, "expected_columns", tuple(c.strip() for c in self.expected_columns)
        )


def default_sql_tasks() -> list[SQLTaskSpec]:
    """Return a fresh list of four SQL analytics tasks with distinct failure modes."""
    return [
        SQLTaskSpec(
            task_id="tier_completed_usd_revenue",
            question=(
                "Compute total completed gross revenue in USD per customer tier "
                "(filtering status='completed' and converting via exchange_rates), "
                "ordered by tier."
            ),
            expected_columns=("tier", "completed_revenue_usd"),
            reference_sql=(
                "SELECT c.tier, "
                "ROUND(SUM(o.gross_amount * fx.rate_to_usd), 2) AS completed_revenue_usd "
                "FROM orders o "
                "JOIN customers c ON o.customer_id = c.customer_id "
                "JOIN exchange_rates fx ON o.currency = fx.currency "
                "WHERE o.status = 'completed' "
                "GROUP BY c.tier "
                "ORDER BY c.tier"
            ),
            required_milestones=2,
        ),
        SQLTaskSpec(
            task_id="active_enterprise_by_region",
            question=(
                "Count distinct active enterprise customers per region who placed "
                "at least one completed order, ordered by region."
            ),
            expected_columns=("region", "active_enterprise_customers"),
            reference_sql=(
                "SELECT c.region, "
                "COUNT(DISTINCT c.customer_id) AS active_enterprise_customers "
                "FROM customers c "
                "JOIN orders o ON o.customer_id = c.customer_id "
                "WHERE c.tier = 'enterprise' AND o.status = 'completed' "
                "GROUP BY c.region "
                "ORDER BY c.region"
            ),
            required_milestones=2,
        ),
        SQLTaskSpec(
            task_id="regional_net_revenue_after_refunds",
            question=(
                "Compute net USD revenue per customer region for completed orders "
                "after deducting all partial refunds without 1-to-many join double-counting, "
                "ordered by region."
            ),
            expected_columns=("region", "net_revenue_usd"),
            reference_sql=(
                "WITH refund_totals AS ("
                "SELECT order_id, SUM(refund_amount) AS total_refund "
                "FROM refunds GROUP BY order_id"
                ") "
                "SELECT c.region, "
                "ROUND(SUM((o.gross_amount - COALESCE(rt.total_refund, 0.0)) * fx.rate_to_usd), 2) "
                "AS net_revenue_usd "
                "FROM orders o "
                "JOIN customers c ON o.customer_id = c.customer_id "
                "JOIN exchange_rates fx ON o.currency = fx.currency "
                "LEFT JOIN refund_totals rt ON rt.order_id = o.order_id "
                "WHERE o.status = 'completed' "
                "GROUP BY c.region "
                "ORDER BY c.region"
            ),
            required_milestones=3,
        ),
        SQLTaskSpec(
            task_id="monthly_sla_breach_rate",
            question=(
                "Compute monthly SLA breach percentage (completed orders with sla_hours > 24.0, "
                "rounded to 2 decimal places) per order_month, ordered by order_month."
            ),
            expected_columns=("order_month", "sla_breach_pct"),
            reference_sql=(
                "SELECT o.order_month, "
                "ROUND(100.0 * SUM(CASE WHEN o.sla_hours > 24.0 THEN 1 ELSE 0 END) / COUNT(*), 2) "
                "AS sla_breach_pct "
                "FROM orders o "
                "WHERE o.status = 'completed' "
                "GROUP BY o.order_month "
                "ORDER BY o.order_month"
            ),
            required_milestones=2,
        ),
    ]


def build_analytics_database(
    seed: int = 42,
    num_orders: int = 120,
) -> sqlite3.Connection:
    """Create and seed a deterministic in-memory SQLite analytics database.

    Caller is responsible for closing the returned ``sqlite3.Connection``.
    """
    _require_int("seed", seed)
    _require_int("num_orders", num_orders, minimum=20)

    rng = random.Random(seed)
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            region TEXT NOT NULL,
            tier TEXT NOT NULL,
            signup_month TEXT NOT NULL
        );
        CREATE TABLE exchange_rates (
            currency TEXT PRIMARY KEY,
            rate_to_usd REAL NOT NULL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            status TEXT NOT NULL,
            currency TEXT NOT NULL,
            gross_amount REAL NOT NULL,
            order_month TEXT NOT NULL,
            sla_hours REAL NOT NULL
        );
        CREATE TABLE refunds (
            refund_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            refund_amount REAL NOT NULL,
            reason TEXT NOT NULL
        );
        """
    )

    fx_rows = [
        ("USD", 1.00),
        ("EUR", 1.08),
        ("GBP", 1.27),
        ("JPY", 0.0067),
    ]
    cur.executemany("INSERT INTO exchange_rates VALUES (?, ?)", fx_rows)

    regions = ("NA", "EU", "APAC", "LATAM")
    tiers = ("enterprise", "growth", "starter")
    months = ("2026-01", "2026-02", "2026-03")
    currencies = ("USD", "EUR", "GBP", "JPY")
    reasons = ("partial_credit", "sla_rebate", "damaged_item")

    num_customers = max(24, num_orders // 4)
    customer_rows: list[tuple[int, str, str, str]] = []
    for cid in range(1, num_customers + 1):
        region = regions[(cid - 1) % len(regions)]
        tier = tiers[((cid - 1) // len(regions)) % len(tiers)]
        signup = months[(cid - 1) % len(months)]
        customer_rows.append((cid, region, tier, signup))
    cur.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customer_rows)

    order_rows: list[tuple[int, int, str, str, float, str, float]] = []
    completed_order_ids: list[tuple[int, float]] = []
    for oid in range(1, num_orders + 1):
        cid = ((oid - 1) % num_customers) + 1
        month = months[(oid - 1) % len(months)]

        # Guarantee representative statuses, currencies, and fractional SLA rates
        if oid <= 12:
            status = "completed"
            currency = currencies[oid % len(currencies)]
            sla_hours = 31.5 if oid in (1, 4, 8) else 14.0
        elif oid <= 15:
            status = "cancelled"
            currency = "USD"
            sla_hours = 40.0
        elif oid <= 17:
            status = "pending"
            currency = "EUR"
            sla_hours = 36.0
        else:
            roll = rng.random()
            if roll < 0.74:
                status = "completed"
            elif roll < 0.89:
                status = "cancelled"
            else:
                status = "pending"
            currency = rng.choice(currencies)
            sla_hours = round(rng.uniform(4.0, 42.0), 1)

        if currency == "JPY":
            gross = round(rng.uniform(18000.0, 95000.0), 2)
        else:
            gross = round(rng.uniform(180.0, 1400.0), 2)

        order_rows.append((oid, cid, status, currency, gross, month, sla_hours))
        if status == "completed":
            completed_order_ids.append((oid, gross))

    # Guarantee at least one month has a non-integer completed SLA breach percentage
    # so integer-division truncation is consistently observable for every seed/size.
    month_completed_indices: dict[str, list[int]] = {m: [] for m in months}
    for i, row in enumerate(order_rows):
        if row[2] == "completed":
            month_completed_indices[row[5]].append(i)

    def _has_fractional_sla() -> bool:
        for idxs in month_completed_indices.values():
            if not idxs:
                continue
            breaches = sum(1 for idx in idxs if order_rows[idx][6] > 24.0)
            if (100 * breaches) % len(idxs) != 0:
                return True
        return False

    if not _has_fractional_sla():
        src_m, dst_m = months[2], months[0]
        while (
            month_completed_indices[dst_m]
            and 100 % len(month_completed_indices[dst_m]) == 0
            and len(month_completed_indices[src_m]) > 1
        ):
            moved_idx = month_completed_indices[src_m].pop()
            r = order_rows[moved_idx]
            order_rows[moved_idx] = (r[0], r[1], r[2], r[3], r[4], dst_m, r[6])
            month_completed_indices[dst_m].append(moved_idx)
        target_idxs = month_completed_indices[dst_m]
        if target_idxs and not _has_fractional_sla():
            for flip_idx in target_idxs:
                r = order_rows[flip_idx]
                new_sla = 12.0 if r[6] > 24.0 else 31.5
                order_rows[flip_idx] = (r[0], r[1], r[2], r[3], r[4], r[5], new_sla)
                if _has_fractional_sla():
                    break

    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", order_rows)

    # Insert 1-to-many partial refunds (2 refunds on ~20% of completed orders)
    refund_rows: list[tuple[int, int, float, str]] = []
    refund_id = 1
    for idx, (oid, gross) in enumerate(completed_order_ids):
        if idx % 5 == 0:
            part1 = round(gross * 0.12, 2)
            part2 = round(gross * 0.08, 2)
            refund_rows.append((refund_id, oid, part1, reasons[idx % len(reasons)]))
            refund_id += 1
            refund_rows.append(
                (refund_id, oid, part2, reasons[(idx + 1) % len(reasons)])
            )
            refund_id += 1
        elif idx % 7 == 0:
            part = round(gross * 0.15, 2)
            refund_rows.append((refund_id, oid, part, reasons[idx % len(reasons)]))
            refund_id += 1

    cur.executemany("INSERT INTO refunds VALUES (?, ?, ?, ?)", refund_rows)
    conn.commit()
    return conn


def _rows_match(
    observed: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    *,
    tol: float = 0.015,
) -> bool:
    if len(observed) != len(expected):
        return False
    for obs_row, exp_row in zip(observed, expected):
        if len(obs_row) != len(exp_row):
            return False
        for o_val, e_val in zip(obs_row, exp_row):
            if isinstance(e_val, (int, float)) and isinstance(o_val, (int, float)):
                if not (math.isfinite(float(o_val)) and abs(float(o_val) - float(e_val)) <= tol):
                    return False
            elif o_val != e_val:
                return False
    return True


def _has_completed_filter(sql_low: str) -> bool:
    return bool(re.search(r"\bstatus\s*=\s*'completed'", sql_low))


def _diagnose_sql_mismatch(
    task: SQLTaskSpec,
    sql: str,
    observed_rows: list[tuple[Any, ...]],
    expected_rows: list[tuple[Any, ...]],
) -> tuple[str, str]:
    """Identify the concrete semantic discrepancy from live query execution."""
    sql_low = sql.lower()
    if task.task_id == "tier_completed_usd_revenue":
        if not _has_completed_filter(sql_low):
            return (
                "status_filter_missing",
                "Observed totals exceed completed revenue because cancelled/pending orders were included.",
            )
        if "exchange_rates" not in sql_low:
            return (
                "fx_conversion_missing",
                "Non-USD order amounts were summed at face value without multiplying by exchange_rates.rate_to_usd.",
            )
        return (
            "aggregate_mismatch",
            f"Returned {len(observed_rows)} rows; numeric totals diverged from completed USD revenue.",
        )

    if task.task_id == "active_enterprise_by_region":
        if "distinct" not in sql_low:
            return (
                "duplicate_customer_count",
                "Row count inflated because customers with multiple completed orders were counted repeatedly.",
            )
        if not _has_completed_filter(sql_low):
            return (
                "status_filter_missing",
                "Included customers whose only orders were cancelled or pending.",
            )
        return (
            "aggregate_mismatch",
            f"Customer counts per region did not match active enterprise cohort ({len(observed_rows)} vs {len(expected_rows)} rows).",
        )

    if task.task_id == "regional_net_revenue_after_refunds":
        if not _has_completed_filter(sql_low):
            return (
                "status_filter_missing",
                "Observed regional revenue includes cancelled/pending orders.",
            )
        if "refunds" not in sql_low:
            return (
                "refunds_missing",
                "Observed regional totals omit deductions from the refunds table.",
            )
        if "with " not in sql_low and "group by order_id" not in sql_low:
            return (
                "join_fanout_detected",
                "Direct LEFT JOIN refunds inflated gross_amount on orders with multiple partial refunds; pre-aggregate refunds by order_id.",
            )
        if "exchange_rates" not in sql_low:
            return (
                "fx_conversion_missing",
                "Net revenue totals were not converted to USD via exchange_rates.rate_to_usd.",
            )
        return (
            "aggregate_mismatch",
            "Regional net USD revenue diverged from expected post-refund totals.",
        )

    if task.task_id == "monthly_sla_breach_rate":
        if not _has_completed_filter(sql_low):
            return (
                "status_filter_missing",
                "SLA breach rate included cancelled/pending orders instead of completed orders.",
            )
        if "100.0" not in sql_low and "cast(" not in sql_low:
            return (
                "integer_division_truncation",
                "SQLite integer division truncated decimal precision on SLA breach percentage; multiply by 100.0.",
            )
        return (
            "aggregate_mismatch",
            "Monthly SLA breach percentages diverged from completed-order breach rate.",
        )

    return ("aggregate_mismatch", "Query result diverged from verified analytical totals.")


class SQLSandboxEnv(Environment):
    """Live in-memory SQLite execution environment for iterative SQL repair."""

    def __init__(
        self,
        task: SQLTaskSpec,
        *,
        seed: int = 42,
        num_orders: int = 120,
    ) -> None:
        self.task = task
        self.seed = _require_int("seed", seed)
        self.num_orders = _require_int("num_orders", num_orders, minimum=20)
        self.name = f"sql_sandbox:{task.task_id}"
        self.task_prompt = f"[{task.task_id}] {task.question}"
        self.total_milestones = task.required_milestones

        self._conn: sqlite3.Connection | None = build_analytics_database(
            seed=self.seed, num_orders=self.num_orders
        )
        try:
            ref_cols, expected_rows = self._execute_readonly(self.task.reference_sql)
            if tuple(ref_cols) != self.task.expected_columns:
                raise ValueError(
                    f"reference_sql output columns {tuple(ref_cols)} do not match "
                    f"expected_columns {self.task.expected_columns}"
                )
        except Exception:
            self.close()
            raise
        self._expected_rows: list[tuple[Any, ...]] = expected_rows
        self._inspected_tables: list[str] = []
        self._milestones: list[str] = []
        self._done = False
        self.last_submitted_sql: str | None = None
        self.last_submitted_rows: list[tuple[Any, ...]] = []
        self.reset()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "SQLSandboxEnv":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def reset(self) -> str:
        self._inspected_tables = []
        self._milestones = []
        self._done = False
        self.last_submitted_sql = None
        self.last_submitted_rows = []
        return (
            f"SQLite analytics sandbox ready | Task: {self.task.question} | "
            f"Tables: {', '.join(sorted(_ALLOWED_TABLES))} | "
            f"Expected columns: {', '.join(self.task.expected_columns)}"
        )

    def state_summary(self) -> str:
        inspected = ",".join(self._inspected_tables) if self._inspected_tables else "none"
        return f"task={self.task.task_id}|inspected=[{inspected}]|milestones={len(self._milestones)}"

    def available_actions(self) -> list[str]:
        if self._done:
            return []
        return [
            "inspect_table customers",
            "inspect_table orders",
            "inspect_table refunds",
            "inspect_table exchange_rates",
            "run_draft <tag> | <SELECT ...>",
            "submit_sql <tag> | <SELECT ...>",
        ]

    def _record_milestone(self, tag: str) -> None:
        if tag not in self._milestones:
            self._milestones.append(tag)

    def _execute_readonly(self, sql: str) -> tuple[list[str], list[tuple[Any, ...]]]:
        if self._conn is None:
            raise RuntimeError("SQLSandboxEnv connection is closed")
        cleaned = " ".join(sql.strip().split())
        if not cleaned or ";" in cleaned:
            raise ValueError("Only single SELECT/WITH statements without semicolons are permitted.")
        if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
            raise ValueError("Only read-only SELECT or WITH queries are permitted.")
        if _DISALLOWED_SQL_RE.search(cleaned):
            raise ValueError("DML/DDL statements are forbidden in read-only sandbox.")
        cur = self._conn.execute(cleaned)
        cols = [desc[0] for desc in (cur.description or ())]
        rows = list(cur.fetchall())
        return cols, rows

    def step(self, action: str) -> StepOutcome:
        if self._done:
            return StepOutcome(
                observation="SQL trial already terminated.",
                reward=0.0,
                done=True,
                is_success=False,
                milestones=tuple(self._milestones),
            )

        cleaned = " ".join(action.strip().split())
        if cleaned.startswith("inspect_table "):
            table = cleaned.split(" ", 1)[1].strip().lower()
            if table not in _ALLOWED_TABLES:
                return StepOutcome(
                    observation=f"[SQLite Error] Unknown table {table!r}.",
                    reward=0.0,
                    done=False,
                    is_success=False,
                    milestones=tuple(self._milestones),
                )
            if self._conn is None:
                raise RuntimeError("SQLSandboxEnv connection is closed")
            info = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            col_desc = ", ".join(f"{row[1]}({row[2]})" for row in info)
            if table not in self._inspected_tables:
                self._inspected_tables.append(table)
            self._record_milestone(f"inspected:{table}")
            return StepOutcome(
                observation=f"Schema [{table}]: {col_desc}",
                reward=0.0,
                done=False,
                is_success=False,
                milestones=tuple(self._milestones),
            )

        is_draft = cleaned.startswith("run_draft ")
        is_submit = cleaned.startswith("submit_sql ")
        if is_draft or is_submit:
            body = cleaned.split(" ", 1)[1]
            if "|" in body:
                tag, sql = body.split("|", 1)
                tag = tag.strip()
                sql = sql.strip()
            else:
                tag = "inline"
                sql = body.strip()

            try:
                cols, rows = self._execute_readonly(sql)
            except (sqlite3.Error, ValueError) as exc:
                obs = f"[SQLite Error] [code=sqlite_error] draft={tag}: {exc}"
                if is_submit:
                    self._done = True
                    return StepOutcome(obs, 0.0, True, False, tuple(self._milestones))
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

            cols_ok = tuple(cols) == self.task.expected_columns
            rows_ok = cols_ok and _rows_match(rows, self._expected_rows)

            if is_submit:
                self._done = True
                self.last_submitted_sql = sql
                self.last_submitted_rows = [tuple(r) for r in rows]
                if rows_ok:
                    self._record_milestone("verified_sql_result")
                    return StepOutcome(
                        observation=(
                            f"SQL verified [tag={tag}]: {len(rows)} rows matched exact "
                            f"columns {self.task.expected_columns} and numeric checks."
                        ),
                        reward=1.0,
                        done=True,
                        is_success=True,
                        milestones=tuple(self._milestones),
                    )
                if not cols_ok:
                    obs = (
                        f"Verification failed [code=column_mismatch] draft={tag}: "
                        f"expected columns {self.task.expected_columns}, got {tuple(cols)}."
                    )
                else:
                    code, detail = _diagnose_sql_mismatch(
                        self.task, sql, rows, self._expected_rows
                    )
                    obs = f"Verification failed [code={code}] draft={tag}: {detail}"
                return StepOutcome(obs, 0.0, True, False, tuple(self._milestones))

            # Non-terminal draft execution
            if rows_ok:
                self._record_milestone("draft_validated")
                return StepOutcome(
                    observation=f"Draft OK [code=ok] draft={tag}: {len(rows)} rows passed checks.",
                    reward=0.0,
                    done=False,
                    is_success=False,
                    milestones=tuple(self._milestones),
                )
            if not cols_ok:
                obs = (
                    f"Draft mismatch [code=column_mismatch] draft={tag}: "
                    f"expected columns {self.task.expected_columns}, got {tuple(cols)}."
                )
            else:
                code, detail = _diagnose_sql_mismatch(
                    self.task, sql, rows, self._expected_rows
                )
                obs = f"Draft mismatch [code={code}] draft={tag}: {detail}"
            return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        return StepOutcome(
            observation=f"[SQLite Error] Unsupported action {cleaned!r}.",
            reward=0.0,
            done=False,
            is_success=False,
            milestones=tuple(self._milestones),
        )


class SQLValidationEvaluator(Evaluator):
    """Scores live SQLite trajectories using binary verification and diagnostics."""

    def evaluate(
        self,
        env: Environment,
        trajectory: Sequence[StepRecord],
        last_outcome: StepOutcome | None,
        heuristic_decision: HeuristicDecision,
    ) -> EvaluationSignal:
        passed = bool(last_outcome and last_outcome.is_success)
        milestones = last_outcome.milestones if last_outcome else ()
        if passed:
            return EvaluationSignal(
                passed=True,
                score=1.0,
                outcome_category="solved",
                feedback=f"SQL query verified in {len(trajectory)} steps.",
                milestones_completed=milestones,
            )

        denom = max(1, env.total_milestones)
        partial = round(min(0.75, (len(milestones) / denom) * 0.75), 2)
        if heuristic_decision.triggered:
            cat = (
                "cycle_abort"
                if heuristic_decision.reason in ("single_step_cycle", "multi_step_cycle")
                else "budget_abort"
            )
            return EvaluationSignal(
                passed=False,
                score=partial,
                outcome_category=cat,
                feedback=f"SQL rollout aborted by heuristic h ({heuristic_decision.reason}): {heuristic_decision.detail}",
                milestones_completed=milestones,
            )
        last_obs = trajectory[-1].observation if trajectory else "no SQL executed"
        return EvaluationSignal(
            passed=False,
            score=partial,
            outcome_category="sql_verification_failed",
            feedback=last_obs,
            milestones_completed=milestones,
        )


class SQLSelfReflector(SelfReflector):
    """Distills SQLite runtime errors, cycle aborts, and invariant diffs into critiques."""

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
            if heuristic_decision.reason == "single_step_cycle":
                bad_act, bad_obs = heuristic_decision.repeated_pattern[0]
                avoid_tag = bad_act.split("|", 1)[0].strip()
                if "no such column" in bad_obs.lower():
                    diagnosis = (
                        f"Trial {trial_index} repeated failing SQL draft '{avoid_tag}' "
                        f"hitting SQLite schema error: {bad_obs}"
                    )
                    plan = (
                        "Run inspect_table customers to verify exact column names "
                        "before submitting query (directive:inspect_customers_schema)."
                    )
                else:
                    diagnosis = (
                        f"Trial {trial_index} stalled repeating '{avoid_tag}' "
                        f"{heuristic_decision.repetitions} times without passing validation."
                    )
                    plan = (
                        "Inspect schema and revise SQL filters before retrying "
                        "(directive:revise_query_constraints)."
                    )
                return ReflectionEntry(
                    trial_index=trial_index,
                    failure_mode=heuristic_decision.reason,
                    score=evaluation.score,
                    diagnosis=diagnosis,
                    avoid_actions=(avoid_tag,),
                    corrective_plan=plan,
                    summary_text=f"{diagnosis} Plan: {plan}",
                )

            if heuristic_decision.reason == "multi_step_cycle":
                pattern_acts = tuple(
                    dict.fromkeys(
                        act.split("|", 1)[0].strip()
                        for act, _ in heuristic_decision.repeated_pattern
                    )
                )
                combined_obs = " ".join(obs for _, obs in heuristic_decision.repeated_pattern)
                if "integer_division_truncation" in combined_obs or "sla" in task_prompt.lower():
                    directive = "directive:float_completed_sla_rate"
                    plan = (
                        "Stop oscillating between broken SLA drafts; filter status='completed' "
                        f"and multiply numerator by 100.0 for floating-point percentage ({directive})."
                    )
                else:
                    directive = "directive:break_draft_oscillation"
                    plan = f"Combine both SQL fixes into a single query ({directive})."
                diagnosis = (
                    f"Trial {trial_index} oscillated in a {heuristic_decision.cycle_length}-step "
                    f"SQL draft cycle {list(pattern_acts)}."
                )
                return ReflectionEntry(
                    trial_index=trial_index,
                    failure_mode=heuristic_decision.reason,
                    score=evaluation.score,
                    diagnosis=diagnosis,
                    avoid_actions=pattern_acts,
                    corrective_plan=plan,
                    summary_text=f"{diagnosis} Plan: {plan}",
                )

            repeated_tags = tuple(
                dict.fromkeys(
                    rec.action.split("|", 1)[0].strip() for rec in trajectory[-2:]
                )
            )
            diagnosis = (
                f"Trial {trial_index} exhausted the SQL step budget ({len(trajectory)} steps) "
                "without passing query verification."
            )
            plan = (
                "Avoid redundant SQL draft probes and combine missing schema/filter fixes "
                "before submitting (directive:revise_query_constraints)."
            )
            return ReflectionEntry(
                trial_index=trial_index,
                failure_mode=heuristic_decision.reason,
                score=evaluation.score,
                diagnosis=diagnosis,
                avoid_actions=repeated_tags,
                corrective_plan=plan,
                summary_text=f"{diagnosis} Plan: {plan}",
            )

        last_step = trajectory[-1] if trajectory else None
        last_tag = last_step.action.split("|", 1)[0].strip() if last_step else "none"
        last_obs = last_step.observation if last_step else evaluation.feedback
        code_match = _FAIL_CODE_RE.search(last_obs)
        fail_code = code_match.group(1) if code_match else "aggregate_mismatch"

        directive_map = {
            "status_filter_missing": (
                "directive:filter_completed_status",
                "Restrict query to WHERE o.status = 'completed' (directive:filter_completed_status).",
            ),
            "fx_conversion_missing": (
                "directive:join_exchange_rates",
                "Join exchange_rates fx on o.currency = fx.currency and multiply by fx.rate_to_usd (directive:join_exchange_rates).",
            ),
            "join_fanout_detected": (
                "directive:preaggregate_refunds_cte",
                "Pre-aggregate refunds per order_id inside a WITH refund_totals CTE before joining orders (directive:preaggregate_refunds_cte).",
            ),
            "refunds_missing": (
                "directive:preaggregate_refunds_cte",
                "Deduct pre-aggregated order refunds via a CTE (directive:preaggregate_refunds_cte).",
            ),
            "integer_division_truncation": (
                "directive:float_completed_sla_rate",
                "Use 100.0 floating-point numerator with completed-order filter (directive:float_completed_sla_rate).",
            ),
            "sqlite_error": (
                "directive:inspect_customers_schema",
                "Inspect table schema with PRAGMA before referencing columns (directive:inspect_customers_schema).",
            ),
        }
        _, plan = directive_map.get(
            fail_code,
            (
                "directive:revise_query_constraints",
                "Re-check query filters, joins, and expected output columns (directive:revise_query_constraints).",
            ),
        )
        diagnosis = (
            f"Trial {trial_index} failed SQL verification ({fail_code}) on '{last_tag}': {last_obs}"
        )
        return ReflectionEntry(
            trial_index=trial_index,
            failure_mode=fail_code,
            score=evaluation.score,
            diagnosis=diagnosis,
            avoid_actions=(last_tag,) if last_tag != "none" else (),
            corrective_plan=plan,
            summary_text=f"{diagnosis} Plan: {plan}",
        )


class SQLRepairActor(Actor):
    """Offline SQL policy for the four built-in analytical query families.

    Conditioned strictly on ``ActorContext`` (trajectory observations and
    bounded verbal reflections parsed via ``parse_avoid_actions_from_context``
    and ``parse_corrective_plans_from_context``). Custom ``SQLTaskSpec`` tasks
    outside ``BUILTIN_SQL_TASK_IDS`` can be evaluated against ``SQLSandboxEnv``
    by supplying a custom ``Actor`` via ``actor_factory``.
    """

    def select_action(self, context: ActorContext) -> str:
        avoid_set = set(parse_avoid_actions_from_context(context.reflection_context))
        plans = parse_corrective_plans_from_context(context.reflection_context)
        directives: set[str] = set()
        for plan in plans:
            for m in _DIRECTIVE_RE.finditer(plan):
                directives.add(m.group(1))

        task_id = context.env_name.split(":", 1)[-1]
        if task_id == "tier_completed_usd_revenue":
            return self._act_tier_revenue(directives)
        if task_id == "active_enterprise_by_region":
            return self._act_active_enterprise(context, avoid_set, directives)
        if task_id == "regional_net_revenue_after_refunds":
            return self._act_regional_net_revenue(directives)
        if task_id == "monthly_sla_breach_rate":
            return self._act_monthly_sla(context, avoid_set, directives)
        return "inspect_table orders"

    @staticmethod
    def _act_tier_revenue(directives: set[str]) -> str:
        has_status = "filter_completed_status" in directives
        has_fx = "join_exchange_rates" in directives
        if has_status and has_fx:
            sql = (
                "SELECT c.tier, "
                "ROUND(SUM(o.gross_amount * fx.rate_to_usd), 2) AS completed_revenue_usd "
                "FROM orders o "
                "JOIN customers c ON o.customer_id = c.customer_id "
                "JOIN exchange_rates fx ON o.currency = fx.currency "
                "WHERE o.status = 'completed' "
                "GROUP BY c.tier ORDER BY c.tier"
            )
            return f"submit_sql tier_completed_fx | {sql}"
        if has_status:
            sql = (
                "SELECT c.tier, ROUND(SUM(o.gross_amount), 2) AS completed_revenue_usd "
                "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
                "WHERE o.status = 'completed' "
                "GROUP BY c.tier ORDER BY c.tier"
            )
            return f"submit_sql tier_completed_no_fx | {sql}"
        if has_fx:
            sql = (
                "SELECT c.tier, "
                "ROUND(SUM(o.gross_amount * fx.rate_to_usd), 2) AS completed_revenue_usd "
                "FROM orders o "
                "JOIN customers c ON o.customer_id = c.customer_id "
                "JOIN exchange_rates fx ON o.currency = fx.currency "
                "GROUP BY c.tier ORDER BY c.tier"
            )
            return f"submit_sql tier_fx_no_status | {sql}"
        sql = (
            "SELECT c.tier, ROUND(SUM(o.gross_amount), 2) AS completed_revenue_usd "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            "GROUP BY c.tier ORDER BY c.tier"
        )
        return f"submit_sql tier_raw_draft | {sql}"

    @staticmethod
    def _act_active_enterprise(
        context: ActorContext,
        avoid_set: set[str],
        directives: set[str],
    ) -> str:
        # Check whether live PRAGMA schema inspection already revealed column 'tier'
        observed_tier_col: str | None = None
        for rec in context.trajectory:
            if rec.observation.startswith("Schema [customers]:"):
                if "tier(" in rec.observation:
                    observed_tier_col = "tier"
                break

        if observed_tier_col is not None:
            sql = (
                f"SELECT c.region, COUNT(DISTINCT c.customer_id) AS active_enterprise_customers "
                f"FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
                f"WHERE c.{observed_tier_col} = 'enterprise' AND o.status = 'completed' "
                "GROUP BY c.region ORDER BY c.region"
            )
            return f"submit_sql enterprise_verified_col | {sql}"

        if (
            "inspect_customers_schema" in directives
            or "run_draft bad_col_account_tier" in avoid_set
        ):
            return "inspect_table customers"

        bad_sql = (
            "SELECT c.region, COUNT(DISTINCT c.customer_id) AS active_enterprise_customers "
            "FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
            "WHERE c.account_tier = 'enterprise' AND o.status = 'completed' "
            "GROUP BY c.region ORDER BY c.region"
        )
        return f"run_draft bad_col_account_tier | {bad_sql}"

    @staticmethod
    def _act_regional_net_revenue(directives: set[str]) -> str:
        has_status = "filter_completed_status" in directives
        has_cte = "preaggregate_refunds_cte" in directives
        has_fx = "join_exchange_rates" in directives

        if has_status and has_cte and has_fx:
            sql = (
                "WITH refund_totals AS ("
                "SELECT order_id, SUM(refund_amount) AS total_refund "
                "FROM refunds GROUP BY order_id"
                ") "
                "SELECT c.region, "
                "ROUND(SUM((o.gross_amount - COALESCE(rt.total_refund, 0.0)) * fx.rate_to_usd), 2) "
                "AS net_revenue_usd "
                "FROM orders o "
                "JOIN customers c ON o.customer_id = c.customer_id "
                "JOIN exchange_rates fx ON o.currency = fx.currency "
                "LEFT JOIN refund_totals rt ON rt.order_id = o.order_id "
                "WHERE o.status = 'completed' "
                "GROUP BY c.region ORDER BY c.region"
            )
            return f"submit_sql region_full_cte_fx | {sql}"

        if has_status and has_cte:
            sql = (
                "WITH refund_totals AS ("
                "SELECT order_id, SUM(refund_amount) AS total_refund "
                "FROM refunds GROUP BY order_id"
                ") "
                "SELECT c.region, "
                "ROUND(SUM(o.gross_amount - COALESCE(rt.total_refund, 0.0)), 2) "
                "AS net_revenue_usd "
                "FROM orders o "
                "JOIN customers c ON o.customer_id = c.customer_id "
                "LEFT JOIN refund_totals rt ON rt.order_id = o.order_id "
                "WHERE o.status = 'completed' "
                "GROUP BY c.region ORDER BY c.region"
            )
            return f"submit_sql region_cte_no_fx | {sql}"

        if has_status:
            # Naive LEFT JOIN refunds without CTE creates real 1-to-many double-counting
            sql = (
                "SELECT c.region, "
                "ROUND(SUM(o.gross_amount - COALESCE(r.refund_amount, 0.0)), 2) "
                "AS net_revenue_usd "
                "FROM orders o "
                "JOIN customers c ON o.customer_id = c.customer_id "
                "LEFT JOIN refunds r ON r.order_id = o.order_id "
                "WHERE o.status = 'completed' "
                "GROUP BY c.region ORDER BY c.region"
            )
            return f"submit_sql region_naive_refund_join | {sql}"

        if has_cte and has_fx:
            sql = (
                "WITH refund_totals AS ("
                "SELECT order_id, SUM(refund_amount) AS total_refund "
                "FROM refunds GROUP BY order_id"
                ") "
                "SELECT c.region, "
                "ROUND(SUM((o.gross_amount - COALESCE(rt.total_refund, 0.0)) * fx.rate_to_usd), 2) "
                "AS net_revenue_usd "
                "FROM orders o "
                "JOIN customers c ON o.customer_id = c.customer_id "
                "JOIN exchange_rates fx ON o.currency = fx.currency "
                "LEFT JOIN refund_totals rt ON rt.order_id = o.order_id "
                "GROUP BY c.region ORDER BY c.region"
            )
            return f"submit_sql region_cte_fx_no_status | {sql}"

        sql = (
            "SELECT c.region, ROUND(SUM(o.gross_amount), 2) AS net_revenue_usd "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            "GROUP BY c.region ORDER BY c.region"
        )
        return f"submit_sql region_raw_draft | {sql}"

    @staticmethod
    def _act_monthly_sla(
        context: ActorContext,
        avoid_set: set[str],
        directives: set[str],
    ) -> str:
        if "float_completed_sla_rate" in directives:
            sql = (
                "SELECT o.order_month, "
                "ROUND(100.0 * SUM(CASE WHEN o.sla_hours > 24.0 THEN 1 ELSE 0 END) / COUNT(*), 2) "
                "AS sla_breach_pct "
                "FROM orders o WHERE o.status = 'completed' "
                "GROUP BY o.order_month ORDER BY o.order_month"
            )
            return f"submit_sql sla_completed_float | {sql}"

        # Without reflection, greedy trial-and-error oscillates between two partial drafts
        draft_all = (
            "run_draft sla_all_orders | "
            "SELECT o.order_month, "
            "ROUND(100.0 * SUM(CASE WHEN o.sla_hours > 24.0 THEN 1 ELSE 0 END) / COUNT(*), 2) "
            "AS sla_breach_pct FROM orders o GROUP BY o.order_month ORDER BY o.order_month"
        )
        draft_int = (
            "run_draft sla_int_trunc | "
            "SELECT o.order_month, "
            "(100 * SUM(CASE WHEN o.sla_hours > 24.0 THEN 1 ELSE 0 END) / COUNT(*)) "
            "AS sla_breach_pct FROM orders o WHERE o.status = 'completed' "
            "GROUP BY o.order_month ORDER BY o.order_month"
        )
        if not context.trajectory or context.trajectory[-1].action.startswith(
            "run_draft sla_int_trunc"
        ):
            if "run_draft sla_all_orders" not in avoid_set:
                return draft_all
        return draft_int


def _run_sql_mode(
    task: SQLTaskSpec,
    *,
    seed: int,
    num_orders: int,
    omega: int,
    epsilon: int,
    max_reflections: int,
    max_trials: int,
    stagnation_patience: int | None,
    enable_reflection: bool,
    actor_factory: Callable[[], Actor] | None = None,
) -> tuple[RunResult, str | None, list[list[Any]]]:
    actor = actor_factory() if actor_factory is not None else SQLRepairActor()
    with SQLSandboxEnv(task, seed=seed, num_orders=num_orders) as env:
        engine = ReflexionEngine(
            env=env,
            actor=actor,
            evaluator=SQLValidationEvaluator(),
            reflector=SQLSelfReflector(),
            heuristic=FailureHeuristic(omega=omega, epsilon=epsilon),
            memory=EpisodicReflectionBuffer(max_reflections=max_reflections),
            termination=TerminationController(
                max_trials=max_trials,
                stagnation_patience=stagnation_patience,
            ),
            enable_reflection=enable_reflection,
        )
        res = engine.run()
        winning_sql = env.last_submitted_sql if res.solved else None
        winning_rows = [list(r) for r in env.last_submitted_rows] if res.solved else []
        return res, winning_sql, winning_rows


def run_sql_query_repair(
    tasks: Sequence[SQLTaskSpec] | None = None,
    *,
    seed: int = 42,
    num_orders: int = 120,
    omega: int = 2,
    epsilon: int = 8,
    max_reflections: int = 3,
    max_trials: int = 5,
    stagnation_patience: int | None = 2,
    actor_factory: Callable[[], Actor] | None = None,
) -> dict[str, Any]:
    """Run live-SQLite query synthesis comparing memoryless vs sliding-window Reflexion.

    Args:
        tasks: Optional sequence of ``SQLTaskSpec`` (defaults to the 4 built-in analytical
            query families in ``BUILTIN_SQL_TASK_IDS``). Custom task IDs outside
            ``BUILTIN_SQL_TASK_IDS`` require supplying ``actor_factory``.
        seed: Deterministic database generation seed.
        num_orders: Number of order rows generated in the in-memory SQLite DB (>= 20).
        omega: Cycle repetition threshold ``Omega`` (>= 2).
        epsilon: Per-trial step budget ``epsilon`` (>= 1).
        max_reflections: Bounded FIFO critique buffer size (>= 0).
        max_trials: Maximum episodic trials per SQL task (>= 1).
        stagnation_patience: Duplicate-failure stagnation patience (>= 1 or None).
        actor_factory: Optional zero-arg callable constructing a custom ``Actor`` per run.

    Returns:
        Structured dictionary with ``slug``, ``title``, ``summary``, ``metrics``, and ``result``.
    """
    _require_int("seed", seed)
    _require_int("num_orders", num_orders, minimum=20)
    _require_int("omega", omega, minimum=2)
    _require_int("epsilon", epsilon, minimum=1)
    _require_int("max_reflections", max_reflections, minimum=0)
    _require_int("max_trials", max_trials, minimum=1)
    if stagnation_patience is not None:
        _require_int("stagnation_patience", stagnation_patience, minimum=1)
    if actor_factory is not None and not callable(actor_factory):
        raise TypeError("actor_factory must be callable or None")

    if tasks is None:
        task_list = default_sql_tasks()
    else:
        if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
            raise TypeError("tasks must be a sequence of SQLTaskSpec")
        if len(tasks) == 0:
            raise ValueError("tasks must contain at least one SQLTaskSpec")
        task_list = []
        seen_ids: set[str] = set()
        for item in tasks:
            if not isinstance(item, SQLTaskSpec):
                raise TypeError(f"Expected SQLTaskSpec, got {type(item).__name__}")
            if not item.task_id.strip():
                raise ValueError("SQLTaskSpec.task_id must be non-empty")
            if item.task_id in seen_ids:
                raise ValueError(f"Duplicate task_id: {item.task_id!r}")
            if actor_factory is None and item.task_id not in BUILTIN_SQL_TASK_IDS:
                raise ValueError(
                    f"Built-in offline SQLRepairActor only supports task_ids "
                    f"{sorted(BUILTIN_SQL_TASK_IDS)}; supply actor_factory for custom "
                    f"task_id {item.task_id!r}."
                )
            seen_ids.add(item.task_id)
            task_list.append(item)

    task_reports: list[dict[str, Any]] = []
    refl_solved = 0
    mem0_solved = 0
    win1_solved = 0
    win2_solved = 0
    cycle_aborts = 0
    single_cycles = 0
    multi_cycles = 0
    steps_saved = 0
    max_active_mem = 0
    total_evictions = 0
    refl_total_steps = 0
    mem0_total_steps = 0
    trials_on_solved: list[int] = []

    for task in task_list:
        refl_res, winning_sql, winning_rows = _run_sql_mode(
            task,
            seed=seed,
            num_orders=num_orders,
            omega=omega,
            epsilon=epsilon,
            max_reflections=max_reflections,
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=True,
            actor_factory=actor_factory,
        )
        mem0_res, _, _ = _run_sql_mode(
            task,
            seed=seed,
            num_orders=num_orders,
            omega=omega,
            epsilon=epsilon,
            max_reflections=0,
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=False,
            actor_factory=actor_factory,
        )
        win1_res, _, _ = _run_sql_mode(
            task,
            seed=seed,
            num_orders=num_orders,
            omega=omega,
            epsilon=epsilon,
            max_reflections=min(1, max_reflections),
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=True,
            actor_factory=actor_factory,
        )
        win2_res, _, _ = _run_sql_mode(
            task,
            seed=seed,
            num_orders=num_orders,
            omega=omega,
            epsilon=epsilon,
            max_reflections=min(2, max_reflections),
            max_trials=max_trials,
            stagnation_patience=stagnation_patience,
            enable_reflection=True,
            actor_factory=actor_factory,
        )

        if refl_res.solved:
            refl_solved += 1
            trials_on_solved.append(len(refl_res.trials))
        if mem0_res.solved:
            mem0_solved += 1
        if win1_res.solved:
            win1_solved += 1
        if win2_res.solved:
            win2_solved += 1

        refl_total_steps += refl_res.total_steps
        mem0_total_steps += mem0_res.total_steps
        max_active_mem = max(max_active_mem, len(refl_res.active_reflections))
        total_evictions += refl_res.evicted_reflections_count

        task_cycles = 0
        for trial in refl_res.trials:
            if trial.heuristic_decision.triggered and trial.heuristic_decision.reason in (
                "single_step_cycle",
                "multi_step_cycle",
            ):
                task_cycles += 1
                cycle_aborts += 1
                if trial.heuristic_decision.reason == "single_step_cycle":
                    single_cycles += 1
                else:
                    multi_cycles += 1
                steps_saved += max(0, epsilon - len(trial.steps))

        task_reports.append(
            {
                "task_id": task.task_id,
                "expected_columns": list(task.expected_columns),
                "reflexion_solved": refl_res.solved,
                "reflexion_trials": len(refl_res.trials),
                "reflexion_steps": refl_res.total_steps,
                "active_reflections": len(refl_res.active_reflections),
                "evicted_reflections": refl_res.evicted_reflections_count,
                "cycle_aborts": task_cycles,
                "memoryless_solved": mem0_res.solved,
                "window1_solved": win1_res.solved,
                "window2_solved": win2_res.solved,
                "winning_sql": winning_sql,
                "winning_rows": winning_rows,
            }
        )

    total = len(task_list)
    metrics = {
        "total_tasks": total,
        "num_orders": num_orders,
        "reflexion_solved": refl_solved,
        "memoryless_solved": mem0_solved,
        "window1_solved": win1_solved,
        "window2_solved": win2_solved,
        "reflexion_pass_rate": round(refl_solved / total, 4),
        "memoryless_pass_rate": round(mem0_solved / total, 4),
        "window1_pass_rate": round(win1_solved / total, 4),
        "window2_pass_rate": round(win2_solved / total, 4),
        "cycle_aborts_triggered": cycle_aborts,
        "single_step_cycle_aborts": single_cycles,
        "multi_step_cycle_aborts": multi_cycles,
        "steps_saved_by_heuristic": steps_saved,
        "mean_trials_to_solve": round(
            sum(trials_on_solved) / len(trials_on_solved), 3
        )
        if trials_on_solved
        else 0.0,
        "reflexion_total_steps": refl_total_steps,
        "memoryless_total_steps": mem0_total_steps,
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
                "num_orders": num_orders,
                "omega": omega,
                "epsilon": epsilon,
                "max_reflections": max_reflections,
                "max_trials": max_trials,
                "stagnation_patience": stagnation_patience,
            },
            "tasks": task_reports,
        },
    }
