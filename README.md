# Verbal Reinforcement Loop with Bounded Episodic Critique Memory

A zero-dependency Python implementation of the **Actor – Evaluator – Self-Reflection** verbal reinforcement learning loop introduced by Shinn et al. (2023), [*Reflexion: Language Agents with Verbal Reinforcement Learning*](https://arxiv.org/abs/2303.11366) ([HTML version](https://arxiv.org/html/2303.11366v1)).

Language agents running multi-trial retries without persistent feedback repeat identical reasoning traps, unindexed search queries, and dead-end room transitions across episodes. Instead of updating model weights, `verbal-reflexion-loop` converts binary/scalar failure evaluations and stuck action trajectories into structured natural-language self-critiques stored inside a **bounded FIFO episodic memory buffer**, conditioning subsequent trials to diagnose and route around prior mistakes.

---

## Architecture Overview

1. **Actor ($\pi(a_t \mid c_t)$)**: Selects grounded environment actions conditioned on the task specification, current within-trial trajectory $\tau_t$, and injected episodic reflections from prior trials.
2. **Failure-Detection Heuristic ($h(s_t, a_t, \Omega, \epsilon, \text{history})$)**: Monitors live rollouts at every step and aborts unproductive trajectories early when:
   - An identical `(action, observation)` cycle of minimal period $k \ge 1$ repeats $\Omega$ consecutive times (catching both 1-step stalls and $k$-step room/query oscillations before burning the full horizon).
   - Total steps executed in the trial reach step budget $\epsilon$ without completing the goal.
3. **Evaluator ($M_e(\tau)$)**: Scores terminated or aborted trajectories with both a binary verification signal (`passed`) and a scalar milestone progress score in $[0.0, 1.0]$.
4. **Self-Reflector ($M_{sr}(\tau, r, \text{mem})$)**: Distills failed trajectories, heuristic abort metadata, and evaluator signals into structured verbal critiques (`diagnosis`, explicit `avoid_actions`, and a `corrective_plan`).
5. **Bounded Episodic Critique Memory (`EpisodicReflectionBuffer`)**: Maintains a sliding FIFO window of at most `max_reflections` (default `3`) critiques so prompt context stays compact across arbitrarily long trial horizons while cleanly resetting environment state between trials.
6. **Multi-Trial Termination Controller (`TerminationController`)**: Halts execution when the task is verified solved, `max_trials` is reached, or consecutive non-improving duplicate trajectories indicate cross-trial stagnation.

```mermaid
flowchart TD
    Start["Trial k Reset: Clean Environment State s_0"] --> Context["Assemble Actor Context c_t (Trajectory + Bounded Episodic Memory)"]
    Context --> Actor["Actor pi(a_t | c_t)"]
    Actor -->|"Action a_t"| Env["Environment Step -> (o_t, r_t, done)"]
    Env -->|"done == False"| Heur{"Heuristic h(s_t, a_t, Omega, epsilon)"}
    Heur -->|"Within Bounds"| Context
    Heur -->|"Cycle >= Omega or Steps >= epsilon"| Eval["Evaluator M_e(tau_k)"]
    Env -->|"done == True"| Eval
    Eval --> Term{"Termination Controller"}
    Term -->|"Passed / max_trials / Stagnation"| Done["Return RunResult"]
    Term -->|"Failed & Retry Permitted"| SR["Self-Reflector M_sr(tau_k, score)"]
    SR -->|"Structured Verbal Critique"| Mem["Bounded FIFO Episodic Memory (cap = 3)"]
    Mem -->|"Inject Retained Critiques"| Start
```

---

## Code Map

| File | Responsibility |
| --- | --- |
| `verbal_reflexion/__init__.py` | Public package exports for the engine, environments, heuristics, memory buffer, and optional LLM adapters. |
| `verbal_reflexion/heuristics.py` | `StepRecord`, `HeuristicDecision`, functional heuristic `h(s_t, a_t, omega, epsilon, history)`, and `FailureHeuristic` covering minimal-period $k$-step `(action, observation)` cycle detection and step-budget exhaustion. |
| `verbal_reflexion/memory.py` | `ReflectionEntry`, bounded sliding-window FIFO `EpisodicReflectionBuffer` (`max_reflections=3`), prompt context formatter, and verbal context parsers. |
| `verbal_reflexion/engine.py` | `ReflexionEngine`, `DeterministicRuleActor`, `TrajectoryEvaluator`, `VerbalSelfReflector`, `TerminationController`, `DeceptiveTextWorldEnv` (`alchemy_lockbox`, `labyrinth_foundry`), and `MultiHopQAEnv` (`observatory_architect`, `meridian_protocol`). |
| `verbal_reflexion/llm_adapter.py` | Zero-dependency `urllib.request` adapters (`OpenAIChatClient`, `AnthropicMessagesClient`, `LLMActor`, `LLMSelfReflector`) with deterministic offline fallback. |
| `verbal_reflexion/cli.py` | Side-by-side benchmark runner comparing memoryless multi-trial retries against verbal reflexion across text-world crafting and multi-hop QA tasks. |
| `verbal_reflexion/__main__.py` | Module entrypoint enabling `python -m verbal_reflexion`. |
| `tests/__init__.py` | Test package marker. |
| `tests/test_reflexion.py` | Unit tests verifying $\Omega$ cycle aborts, $k$-step loop detection, FIFO eviction across 5 failing trials, cross-trial recovery, multi-reflection retention, stagnation stopping, offline HTTP adapter parsing, and CLI execution. |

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

By default, `python -m verbal_reflexion` runs 100% offline using `DeterministicRuleActor` and `VerbalSelfReflector`. To run with a live API endpoint via stdlib `urllib.request`, export your provider credentials and pass `--use-llm`:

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

## References

- Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning*. NeurIPS 2023.
  - Abstract & PDF: <https://arxiv.org/abs/2303.11366>
  - HTML paper: <https://arxiv.org/html/2303.11366v1>
