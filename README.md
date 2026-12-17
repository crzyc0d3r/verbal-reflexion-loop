# Verbal Reinforcement Loop with Bounded Episodic Critique Memory

A zero-dependency Python implementation of the **Actor – Evaluator – Self-Reflection** verbal reinforcement learning loop introduced by Shinn et al. (2023), [*Reflexion: Language Agents with Verbal Reinforcement Learning*](https://arxiv.org/abs/2303.11366) ([HTML version](https://arxiv.org/html/2303.11366v1)).

Language agents running multi-trial retries without persistent feedback repeat identical reasoning traps, unindexed search queries, and dead-end room transitions across episodes. Instead of updating model weights, `verbal-reflexion-loop` converts binary/scalar failure evaluations and stuck action trajectories into structured natural-language self-critiques stored inside a **bounded FIFO episodic memory buffer**, conditioning subsequent trials to diagnose and route around prior mistakes.

---

## Architecture Overview

1. **Actor ($`\pi(a_t \mid c_t)`$)**: Selects grounded environment actions conditioned on the task specification, current within-trial trajectory $`\tau_t`$, and injected episodic reflections from prior trials.
2. **Failure-Detection Heuristic ($`h(s_t, a_t, \Omega, \epsilon, \text{history})`$)**: Monitors live rollouts at every step and aborts unproductive trajectories early when:
   - An identical `(action, observation)` cycle of minimal period $`k \ge 1`$ repeats $`\Omega`$ consecutive times (catching both 1-step stalls and $`k`$-step room/query oscillations before burning the full horizon).
   - Total steps executed in the trial reach step budget $`\epsilon`$ without completing the goal.
3. **Evaluator ($`M_e(\tau)`$)**: Scores terminated or aborted trajectories with both a binary verification signal (`passed`) and a scalar milestone progress score in $`[0.0, 1.0]`$.
4. **Self-Reflector ($`M_{\mathrm{sr}}(\tau, r, \text{mem})`$)**: Distills failed trajectories, heuristic abort metadata, and evaluator signals into structured verbal critiques (`diagnosis`, explicit `avoid_actions`, and a `corrective_plan`).
5. **Bounded Episodic Critique Memory (`EpisodicReflectionBuffer`)**: Maintains a sliding FIFO window of at most `max_reflections` (default `3`) critiques so prompt context stays compact across arbitrarily long trial horizons while cleanly resetting environment state between trials.
6. **Multi-Trial Termination Controller (`TerminationController`)**: Halts execution when the task is verified solved, `max_trials` is reached, or consecutive non-improving duplicate trajectories indicate cross-trial stagnation.

![A failed trial adds a critique to bounded memory before the actor starts again in a clean environment.](docs/architecture.svg)

---

## Code Map

| File | Responsibility |
| --- | --- |
| `verbal_reflexion/__init__.py` | Public package exports for the engine, environments, heuristics, memory buffer, and optional LLM adapters. |
| `verbal_reflexion/heuristics.py` | `StepRecord`, `HeuristicDecision`, functional heuristic `h(s_t, a_t, omega, epsilon, history)`, and `FailureHeuristic` covering minimal-period $`k`$-step `(action, observation)` cycle detection and step-budget exhaustion. |
| `verbal_reflexion/memory.py` | `ReflectionEntry`, bounded sliding-window FIFO `EpisodicReflectionBuffer` (`max_reflections=3`), prompt context formatter, and verbal context parsers. |
| `verbal_reflexion/engine.py` | `ReflexionEngine`, `DeterministicRuleActor`, `TrajectoryEvaluator`, `VerbalSelfReflector`, `TerminationController`, `DeceptiveTextWorldEnv` (`alchemy_lockbox`, `labyrinth_foundry`), and `MultiHopQAEnv` (`observatory_architect`, `meridian_protocol`). |
| `verbal_reflexion/llm_adapter.py` | Zero-dependency `urllib.request` adapters (`OpenAIChatClient`, `AnthropicMessagesClient`, `LLMActor`, `LLMSelfReflector`) with deterministic offline fallback. |
| `verbal_reflexion/cli.py` | Side-by-side benchmark runner comparing memoryless multi-trial retries against verbal reflexion across text-world crafting and multi-hop QA tasks. |
| `verbal_reflexion/__main__.py` | Module entrypoint enabling `python -m verbal_reflexion`. |
| `tests/__init__.py` | Test package marker. |
| `tests/test_reflexion.py` | Unit tests verifying $`\Omega`$ cycle aborts, $`k`$-step loop detection, FIFO eviction across 5 failing trials, cross-trial recovery, multi-reflection retention, stagnation stopping, offline HTTP adapter parsing, and CLI execution. |
| `tests/test_use_cases.py` | Unit tests covering all three practical use cases, live `sqlite3` oracle cross-checks, VEX grounding, defensive copying, input validation, `PYTHONHASHSEED` determinism, and benchmark harness schema checks. |
| `use_cases/__init__.py` | Registry and public exports for the practical offline use cases. |
| `use_cases/__main__.py` | CLI runner enabling `python -m use_cases` (`--json`, `--seed`, `--case`). |
| `use_cases/ci_pipeline_triage.py` | Automated CI/CD failure remediation loop exercising cycle aborts, layered reflection retention, and stagnation escalation on upstream outages. |
| `use_cases/sql_query_repair.py` | Execution-guided SQL analytics query synthesis and repair backed by a live in-memory `sqlite3` database. |
| `use_cases/sbom_cve_triage.py` | Supply-chain CVE & SBOM dependency-graph provenance triage escaping circular dependencies and false-positive alerts. |
| `benchmarks/__init__.py` | Public export for the offline use-case benchmark runner. |
| `benchmarks/bench_use_cases.py` | Wall-clock (`time.perf_counter`) and peak-memory (`tracemalloc`) benchmark harness with baseline comparisons and multi-scale sweeps. |

---

## Run & Test Instructions

Requires **Python 3.10+** using the standard library only (no `pip install` needed).

### 1. Run the Offline Benchmark Comparison

```bash
python -m verbal_reflexion
```

Useful CLI flags:

```bash
# Print full step-by-step trajectories and verbal critiques
python -m verbal_reflexion --verbose

# Customize heuristic thresholds and episodic buffer window
python -m verbal_reflexion --omega 2 --epsilon 12 --max-reflections 3 --max-trials 4

# Emit structured JSON summary
python -m verbal_reflexion --json
```

### 2. Run the Unit Test Suite

```bash
python -m unittest discover -s tests -v
```

### 3. Optional Live LLM Adapter (`urllib.request`)

By default, `python -m verbal_reflexion` runs offline using `DeterministicRuleActor` and `VerbalSelfReflector`. To use a live endpoint, choose one provider and pass `--use-llm`. If both providers are configured, OpenAI takes precedence.

```bash
# OpenAI-compatible chat completions
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"
python -m verbal_reflexion --use-llm

# Anthropic Messages API (both ANTHROPIC_API_KEY and ANTHROPIC_MODEL are required)
export ANTHROPIC_API_KEY="..."
export ANTHROPIC_MODEL="your-anthropic-model-id"
python -m verbal_reflexion --use-llm
```

---

## Practical Use Cases

Beyond the reference text-world and multi-hop QA demos, `use_cases/` provides three standalone offline engineering workflows built directly on `ReflexionEngine`, `FailureHeuristic`, `EpisodicReflectionBuffer`, and `TerminationController`:

1. **Automated CI/CD Pipeline Failure Triage & Remediation** (`use_cases/ci_pipeline_triage.py`, slug: `ci_pipeline_triage`)
   - Models six realistic build/release incidents (cache-flush stalls, 2-step dependency pin oscillations, unsafe migration bypasses, multi-layer 2-trap and 3-trap faults, and an unresolvable upstream registry 503 outage).
   - Exercises `FailureHeuristic` early aborts (1-step and 2-step cycles), capacity-3 `EpisodicReflectionBuffer` retention across layered faults (`5/5` solvable pass rate vs `3/5` at window `1`, `1/5` randomized memoryless retry, and `0/5` deterministic memoryless retry), and `TerminationController` stagnation escalation on the unsolvable outage.
2. **Execution-Guided SQL Analytics Query Synthesis & Repair** (`use_cases/sql_query_repair.py`, slug: `sql_query_repair`)
   - Runs real read-only SQL queries and `PRAGMA table_info` schema probes against a live seeded in-memory `sqlite3` analytics database (`customers`, `exchange_rates`, `orders`, `refunds`) with cancelled/pending rows, multi-currency amounts, 1-to-many partial refunds, and SLA timestamps.
   - Converts real `sqlite3.OperationalError` stalls, 2-step SLA draft oscillations, and live aggregate discrepancies (join fanout, missing status filter, missing FX conversion, integer-division truncation) into episodic critiques across four analytical query scenarios (`tier_completed_usd_revenue`, `active_enterprise_by_region`, `regional_net_revenue_after_refunds`, `monthly_sla_breach_rate`), exhibiting a strict monotonic memory-window curve (`0/4` memoryless, `2/4` at `max_reflections=1`, `3/4` at `max_reflections=2`, `4/4` at `max_reflections=3`). Custom read-only `SQLTaskSpec` tasks can also be evaluated against `SQLSandboxEnv` by supplying `actor_factory`.
3. **Supply-Chain CVE & SBOM Provenance Investigation** (`use_cases/sbom_cve_triage.py`, slug: `sbom_cve_triage`)
   - Traverses microservice SBOM dependency graphs and runtime security controls / lockfile overrides with strict VEX provenance grounding (inspecting the alert's canonical service, locating the vulnerable package in its reachable dependency graph, and verifying that same service's runtime controls before closing a mitigated alert).
   - Demonstrates minimal-period `k=1` alias-lookup stall detection and `k=2` / `k=3` circular dependency cycle detection, eliminates `2/2` false-positive `AFFECTED` verdicts via episodic critiques, and achieves `4/4` triage accuracy (`42` total steps) compared to `0/4` deterministic memoryless (`45` steps), `2/4` randomized memoryless (`89` steps), and `3/4` at `max_reflections=1`.

Run all practical use cases offline (zero API keys required):

```bash
# Human-readable summary for all three use cases
python -m use_cases

# Machine-readable JSON report (deterministic for a given --seed)
python -m use_cases --json --seed 42

# Execute a single use case
python -m use_cases --case sql_query_repair
```

---

## Benchmarks

Run the offline benchmark harness using real `time.perf_counter()` wall-clock timing (1 unmeasured warmup + `runs` timed iterations with fixtures pre-built outside the timed loops) and a separate `tracemalloc` peak-heap pass:

```bash
# Formatted latency, throughput, memory, baseline, and scaling table
python -m benchmarks.bench_use_cases

# JSON output with customizable iteration count and seed
python -m benchmarks.bench_use_cases --json --runs 15 --seed 42
```

Sample local measurements (`Python 3.13`, stdlib only, `runs=15`, `seed=42`, offline):

| Use Case | Reflexion Mean (ms) | P50 (ms) | P95 (ms) | Ops/s | Peak Memory (KB) | Memoryless Mean (ms) | Reflexion vs Memoryless Pass Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ci_pipeline_triage` | 1.13 | 1.14 | 1.15 | 882.7 | 22.7 | 0.63 | `5/5` solvable (100%) vs `0/5` (0%); 1 outage escalated |
| `sql_query_repair` | 1.48 | 1.45 | 1.58 | 675.7 | 22.8 | 1.43 | `4/4` (100%) vs `0/4` (0%) (`2/4` @ `k=1`, `3/4` @ `k=2`) |
| `sbom_cve_triage` | 1.13 | 1.13 | 1.16 | 883.0 | 27.8 | 0.76 | `4/4` (100%) vs `0/4` (0%) (`2/4` randomized, `3/4` @ `k=1`) |

Notes on measurements and scaling:
- Fixtures (incident specifications, read-only SQLite analytics sandboxes, and SBOM dependency catalogs) are constructed outside the timed loops so latency reflects `ReflexionEngine` execution, reflection generation/parsing, and live SQLite/graph evaluation rather than fixture setup.
- Memoryless retries execute as many or more trials and steps (`45` vs `44` steps in CI, `24` vs `16` in SQL, `45` vs `42` in SBOM) while stagnating at `0%` pass rate; they finish slightly faster in wall-clock time only because they skip critique generation, reflection-context formatting/parsing, and successful multi-join SQL queries.
- Workload scaling measured in the same harness remains near-linear: `ci_pipeline_triage` scales from `1.13 ms` (6 incidents) to `6.70 ms` (36 incidents); `sql_query_repair` scales from `1.46 ms` (120 SQLite orders) to `5.17 ms` (1,000 orders); `sbom_cve_triage` scales from `1.12 ms` (4 CVE alerts) to `6.70 ms` (24 alerts).
- All quality metrics are deterministic for a fixed `--seed` and invariant across `PYTHONHASHSEED`. Wall-clock latency varies slightly with host CPU load.

---

## References

- Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning*. NeurIPS 2023.
  - Abstract & PDF: <https://arxiv.org/abs/2303.11366>
  - HTML paper: <https://arxiv.org/html/2303.11366v1>
