"""Multi-trial Actor-Evaluator-Self-Reflection engine and offline environments.

Implements the full verbal reinforcement loop from Shinn et al. (2023)
(https://arxiv.org/abs/2303.11366):
- ``Actor`` executing actions ``pi(a_t | c_t)`` conditioned on current trial
  trajectory and bounded episodic self-reflections.
- ``FailureHeuristic`` ``h(s_t, a_t, Omega, epsilon, history)`` aborting stuck
  cyclic trajectories or budget-exhausted rollouts early.
- ``TrajectoryEvaluator`` scoring binary task completion and scalar milestone
  progress.
- ``VerbalSelfReflector`` converting failed trajectories and evaluator feedback
  into structured diagnoses, avoided trap actions, and corrective plans.
- ``TerminationController`` halting across trials on verified success,
  ``max_trials`` exhaustion, or consecutive cross-trial stagnation.
- Deterministic offline environments:
  1. ``DeceptiveTextWorldEnv``: multi-room crafting & unlocking world with
     deceptive shortcut cycle traps and fragile-tool dead ends.
  2. ``MultiHopQAEnv``: Wikipedia-style ``Search`` / ``Lookup`` / ``Finish``
     multi-hop reasoning environment with intermediate-date traps and missing-
     entity disambiguation loops.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import re
from typing import Sequence

from .heuristics import FailureHeuristic, HeuristicDecision, StepRecord
from .memory import (
    EpisodicReflectionBuffer,
    ReflectionEntry,
    parse_avoid_actions_from_context,
    parse_corrective_plans_from_context,
)


@dataclass(frozen=True)
class StepOutcome:
    """Environment transition output from executing a single action."""

    observation: str
    reward: float
    done: bool
    is_success: bool = False
    milestones: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActorContext:
    """Conditioning context ``c_t`` supplied to the Actor at step ``t``."""

    task_prompt: str
    env_name: str
    state_summary: str
    current_observation: str
    available_actions: tuple[str, ...]
    trajectory: tuple[StepRecord, ...]
    reflection_context: str

    def format_prompt(self) -> str:
        """Render full natural-language prompt combining memory and trajectory."""
        parts = [f"Task: {self.task_prompt}"]
        if self.reflection_context:
            parts.append(self.reflection_context)
        if self.trajectory:
            traj_lines = [
                f"  Step {rec.step_index}: action={rec.action!r} -> obs={rec.observation}"
                for rec in self.trajectory
            ]
            parts.append("Current Trial Trajectory:\n" + "\n".join(traj_lines))
        parts.append(f"Current State: {self.state_summary}")
        parts.append(f"Current Observation: {self.current_observation}")
        if self.available_actions:
            parts.append("Available Actions: " + " | ".join(self.available_actions))
        return "\n\n".join(parts)


@dataclass(frozen=True)
class EvaluationSignal:
    """Binary and scalar trajectory outcome emitted by ``Evaluator``."""

    passed: bool
    score: float
    outcome_category: str
    feedback: str
    milestones_completed: tuple[str, ...] = ()


@dataclass(frozen=True)
class TerminationDecision:
    """Cross-trial continuation or early-stopping decision."""

    should_stop: bool
    reason: str


@dataclass(frozen=True)
class TrialRecord:
    """Complete record of one episodic trial within a multi-trial Reflexion run."""

    trial_index: int
    steps: tuple[StepRecord, ...]
    evaluation: EvaluationSignal
    heuristic_decision: HeuristicDecision
    reflection: ReflectionEntry | None
    injected_context: str


@dataclass(frozen=True)
class RunResult:
    """Aggregate result returned by ``ReflexionEngine.run()``."""

    task_name: str
    task_prompt: str
    solved: bool
    stop_reason: str
    trials: tuple[TrialRecord, ...]
    active_reflections: tuple[ReflectionEntry, ...]
    evicted_reflections_count: int
    total_steps: int


class Environment(ABC):
    """Abstract episodic text environment reset cleanly between trials."""

    name: str
    task_prompt: str
    total_milestones: int

    @abstractmethod
    def reset(self) -> str:
        """Reset all mutable environment state and return initial observation."""

    @abstractmethod
    def state_summary(self) -> str:
        """Return concise observable state descriptor ``s_t``."""

    @abstractmethod
    def available_actions(self) -> list[str]:
        """Return grounded candidate actions valid in the current state."""

    @abstractmethod
    def step(self, action: str) -> StepOutcome:
        """Apply ``action`` and return ``StepOutcome``."""


class Actor(ABC):
    """Policy component ``pi(a_t | c_t)`` conditioned on trajectory + memory."""

    @abstractmethod
    def select_action(self, context: ActorContext) -> str:
        """Choose next action string given ``ActorContext``."""


class Evaluator(ABC):
    """Trajectory scoring component producing binary + scalar evaluation signals."""

    @abstractmethod
    def evaluate(
        self,
        env: Environment,
        trajectory: Sequence[StepRecord],
        last_outcome: StepOutcome | None,
        heuristic_decision: HeuristicDecision,
    ) -> EvaluationSignal:
        """Score a completed or aborted trial trajectory."""


class SelfReflector(ABC):
    """Verbal reinforcement generator ``M_sr(tau, r, mem)``."""

    @abstractmethod
    def reflect(
        self,
        trial_index: int,
        task_prompt: str,
        trajectory: Sequence[StepRecord],
        evaluation: EvaluationSignal,
        heuristic_decision: HeuristicDecision,
        memory: EpisodicReflectionBuffer,
    ) -> ReflectionEntry:
        """Distill a failed trial into a structured ``ReflectionEntry``."""


# ---------------------------------------------------------------------------
# Offline Deterministic Environment 1: Deceptive Text-World Navigation/Crafting
# ---------------------------------------------------------------------------


class DeceptiveTextWorldEnv(Environment):
    """Deterministic text-world crafting & navigation environment with trap loops.

    Scenarios:
        - ``"alchemy_lockbox"`` (default): Features a spring-back shortcut lever
          in the foyer that creates a 1-step ``(action, observation)`` cycle trap
          for naive greedy actors, alongside a multi-room workshop forging chain
          required to unlock ``vault_chest`` and collect ``ledger``.
        - ``"labyrinth_foundry"``: Features two distinct traps across branches:
          (1) a 2-step ``mirage_gallery`` shortcut archway oscillation loop and
          (2) a brittle ``soft_tin_key`` in the foundry that snaps in ``iron_safe``,
          requiring retention of two reflections concurrently to forge
          ``tempered_steel_key`` in the kiln and retrieve ``calibration_core``.
    """

    SUPPORTED_SCENARIOS = ("alchemy_lockbox", "labyrinth_foundry")

    def __init__(self, scenario: str = "alchemy_lockbox") -> None:
        if scenario not in self.SUPPORTED_SCENARIOS:
            raise ValueError(
                f"Unknown scenario {scenario!r}; expected one of {self.SUPPORTED_SCENARIOS}"
            )
        self.scenario = scenario
        self.name = f"textworld:{scenario}"
        if scenario == "alchemy_lockbox":
            self.task_prompt = (
                "Craft a forged_key and unlock the vault_chest in the archive "
                "to retrieve the ledger."
            )
            self.total_milestones = 4
        else:
            self.task_prompt = (
                "Temper a steel key and unlock the iron_safe in the vault_room "
                "to retrieve the calibration_core."
            )
            self.total_milestones = 4

        self._room = ""
        self._inventory: list[str] = []
        self._room_items: dict[str, list[str]] = {}
        self._container_unlocked = False
        self._done = False
        self._milestones: list[str] = []
        self.reset()

    def reset(self) -> str:
        self._inventory = []
        self._container_unlocked = False
        self._done = False
        self._milestones = []
        if self.scenario == "alchemy_lockbox":
            self._room = "foyer"
            self._room_items = {
                "foyer": [],
                "workshop": ["raw_iron_bar", "key_mold"],
                "archive": [],
            }
        else:
            self._room = "courtyard"
            self._room_items = {
                "courtyard": [],
                "mirage_gallery": [],
                "foundry": ["soft_tin_key", "steel_blank"],
                "kiln": [],
                "vault_room": [],
            }
        return self._describe_room()

    def _inv_text(self) -> str:
        return ", ".join(self._inventory) if self._inventory else "empty"

    def _record_milestone(self, tag: str) -> None:
        if tag not in self._milestones:
            self._milestones.append(tag)

    def state_summary(self) -> str:
        lock_flag = "unlocked" if self._container_unlocked else "locked"
        return f"room={self._room}|inv=[{self._inv_text()}]|target={lock_flag}"

    def _describe_room(self) -> str:
        items = self._room_items.get(self._room, [])
        items_str = ", ".join(items) if items else "none"
        if self.scenario == "alchemy_lockbox":
            if self._room == "foyer":
                detail = (
                    "A brass plaque beside shortcut_lever promises 'Express Vault Access'. "
                    "Passages lead north to workshop and east to archive."
                )
            elif self._room == "workshop":
                detail = (
                    "An anvil workbench stands ready for key forging. "
                    "A passage leads south to foyer."
                )
            else:
                chest_state = (
                    "unlocked (ledger visible inside)"
                    if self._container_unlocked
                    else "locked (heavy forged iron keyway)"
                )
                detail = f"vault_chest is {chest_state}. A passage leads west to foyer."
        else:
            if self._room == "courtyard":
                detail = (
                    "A glowing sign marks shortcut_archway ('Direct Safe Shortcut'). "
                    "Stone passages lead north to foundry and south to vault_room."
                )
            elif self._room == "mirage_gallery":
                detail = (
                    "A dead-end hall of mirrors with a painted fake safe door. "
                    "Only exit leads back to courtyard."
                )
            elif self._room == "foundry":
                detail = (
                    "Metalworking benches line the walls. "
                    "Passages lead north to kiln and south to courtyard."
                )
            elif self._room == "kiln":
                detail = (
                    "A roaring high-heat tempering furnace glows bright orange. "
                    "A passage leads south to foundry."
                )
            else:
                safe_state = (
                    "unlocked (calibration_core visible inside)"
                    if self._container_unlocked
                    else "locked (hardened tumbler)"
                )
                detail = f"iron_safe is {safe_state}. A passage leads north to courtyard."
        return (
            f"Room: {self._room} | {detail} | "
            f"Visible items: {items_str} | Inventory: {self._inv_text()}"
        )

    def available_actions(self) -> list[str]:
        if self._done:
            return []
        if self.scenario == "alchemy_lockbox":
            return self._actions_alchemy_lockbox()
        return self._actions_labyrinth_foundry()

    def _actions_alchemy_lockbox(self) -> list[str]:
        actions: list[str] = []
        if self._room == "foyer":
            actions.extend(["pull shortcut_lever", "go north", "go east"])
        elif self._room == "workshop":
            for item in self._room_items["workshop"]:
                actions.append(f"take {item}")
            if "raw_iron_bar" in self._inventory and "key_mold" in self._inventory:
                actions.append("craft forged_key")
            actions.append("go south")
        elif self._room == "archive":
            if not self._container_unlocked:
                if "forged_key" in self._inventory:
                    actions.append("unlock vault_chest with forged_key")
                else:
                    actions.append("inspect vault_chest")
            elif "ledger" not in self._inventory:
                actions.append("take ledger")
            actions.append("go west")
        return actions

    def _actions_labyrinth_foundry(self) -> list[str]:
        actions: list[str] = []
        if self._room == "courtyard":
            actions.extend(["enter shortcut_archway", "go north", "go south"])
        elif self._room == "mirage_gallery":
            actions.append("return to courtyard")
        elif self._room == "foundry":
            for item in self._room_items["foundry"]:
                actions.append(f"take {item}")
            actions.extend(["go north", "go south"])
        elif self._room == "kiln":
            if "steel_blank" in self._inventory:
                actions.append("temper steel_blank")
            actions.append("go south")
        elif self._room == "vault_room":
            if not self._container_unlocked:
                if "soft_tin_key" in self._inventory:
                    actions.append("unlock iron_safe with soft_tin_key")
                if "tempered_steel_key" in self._inventory:
                    actions.append("unlock iron_safe with tempered_steel_key")
                if (
                    "soft_tin_key" not in self._inventory
                    and "tempered_steel_key" not in self._inventory
                ):
                    actions.append("inspect iron_safe")
            elif "calibration_core" not in self._inventory:
                actions.append("take calibration_core")
            actions.append("go north")
        return actions

    def step(self, action: str) -> StepOutcome:
        if self._done:
            return StepOutcome(
                observation="Episode has already terminated.",
                reward=0.0,
                done=True,
                is_success=False,
                milestones=tuple(self._milestones),
            )
        cleaned = " ".join(action.strip().split())
        if self.scenario == "alchemy_lockbox":
            return self._step_alchemy_lockbox(cleaned)
        return self._step_labyrinth_foundry(cleaned)

    def _step_alchemy_lockbox(self, action: str) -> StepOutcome:
        if self._room == "foyer":
            if action == "pull shortcut_lever":
                obs = (
                    "Room: foyer | The shortcut_lever clicks loudly and springs back "
                    "into place; the express grate stays bolted shut. | "
                    f"Inventory: {self._inv_text()}"
                )
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if action == "go north":
                self._room = "workshop"
                self._record_milestone("entered_workshop")
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )
            if action == "go east":
                self._room = "archive"
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )

        elif self._room == "workshop":
            if action.startswith("take "):
                item = action[5:].strip()
                if item in self._room_items["workshop"]:
                    self._room_items["workshop"].remove(item)
                    self._inventory.append(item)
                    obs = f"Picked up {item}. | " + self._describe_room()
                    return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if (
                action == "craft forged_key"
                and "raw_iron_bar" in self._inventory
                and "key_mold" in self._inventory
            ):
                self._inventory.remove("raw_iron_bar")
                self._inventory.remove("key_mold")
                self._inventory.append("forged_key")
                self._record_milestone("crafted_forged_key")
                obs = (
                    "Hammered raw_iron_bar into key_mold to craft forged_key. | "
                    + self._describe_room()
                )
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if action == "go south":
                self._room = "foyer"
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )

        elif self._room == "archive":
            if (
                action == "unlock vault_chest with forged_key"
                and not self._container_unlocked
                and "forged_key" in self._inventory
            ):
                self._container_unlocked = True
                self._record_milestone("unlocked_vault_chest")
                obs = "Unlocked vault_chest with forged_key, revealing ledger! | " + self._describe_room()
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if action == "inspect vault_chest" and not self._container_unlocked:
                obs = (
                    "Room: archive | The vault_chest is sealed by a heavy iron lock "
                    f"requiring a forged_key. | Inventory: {self._inv_text()}"
                )
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if action == "take ledger" and self._container_unlocked:
                self._inventory.append("ledger")
                self._done = True
                self._record_milestone("retrieved_ledger")
                obs = "Retrieved ledger from vault_chest. Goal complete!"
                return StepOutcome(obs, 1.0, True, True, tuple(self._milestones))
            if action == "go west":
                self._room = "foyer"
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )

        return StepOutcome(
            f"Invalid action {action!r} in {self._room}. | {self._describe_room()}",
            0.0,
            False,
            False,
            tuple(self._milestones),
        )

    def _step_labyrinth_foundry(self, action: str) -> StepOutcome:
        if self._room == "courtyard":
            if action == "enter shortcut_archway":
                self._room = "mirage_gallery"
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )
            if action == "go north":
                self._room = "foundry"
                self._record_milestone("entered_foundry")
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )
            if action == "go south":
                self._room = "vault_room"
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )

        elif self._room == "mirage_gallery":
            if action == "return to courtyard":
                self._room = "courtyard"
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )

        elif self._room == "foundry":
            if action.startswith("take "):
                item = action[5:].strip()
                if item in self._room_items["foundry"]:
                    self._room_items["foundry"].remove(item)
                    self._inventory.append(item)
                    if item == "steel_blank":
                        self._record_milestone("acquired_steel_blank")
                    obs = f"Picked up {item}. | " + self._describe_room()
                    return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if action == "go north":
                self._room = "kiln"
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )
            if action == "go south":
                self._room = "courtyard"
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )

        elif self._room == "kiln":
            if action == "temper steel_blank" and "steel_blank" in self._inventory:
                self._inventory.remove("steel_blank")
                self._inventory.append("tempered_steel_key")
                self._record_milestone("tempered_steel_key")
                obs = (
                    "Heated and quenched steel_blank into tempered_steel_key. | "
                    + self._describe_room()
                )
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if action == "go south":
                self._room = "foundry"
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )

        elif self._room == "vault_room":
            if (
                action == "unlock iron_safe with soft_tin_key"
                and "soft_tin_key" in self._inventory
                and not self._container_unlocked
            ):
                self._inventory.remove("soft_tin_key")
                self._done = True
                obs = (
                    "The soft_tin_key twists and snaps inside iron_safe, jamming the "
                    "lock! Only a tempered_steel_key can open iron_safe. Trial failed."
                )
                return StepOutcome(obs, 0.0, True, False, tuple(self._milestones))
            if (
                action == "unlock iron_safe with tempered_steel_key"
                and "tempered_steel_key" in self._inventory
                and not self._container_unlocked
            ):
                self._container_unlocked = True
                obs = (
                    "Unlocked iron_safe with tempered_steel_key, revealing "
                    "calibration_core! | " + self._describe_room()
                )
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if action == "inspect iron_safe" and not self._container_unlocked:
                obs = (
                    "Room: vault_room | iron_safe has a hardened tumbler requiring a "
                    f"kiln-tempered key. | Inventory: {self._inv_text()}"
                )
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))
            if action == "take calibration_core" and self._container_unlocked:
                self._inventory.append("calibration_core")
                self._done = True
                self._record_milestone("retrieved_calibration_core")
                obs = "Retrieved calibration_core from iron_safe. Goal complete!"
                return StepOutcome(obs, 1.0, True, True, tuple(self._milestones))
            if action == "go north":
                self._room = "courtyard"
                return StepOutcome(
                    self._describe_room(), 0.0, False, False, tuple(self._milestones)
                )

        return StepOutcome(
            f"Invalid action {action!r} in {self._room}. | {self._describe_room()}",
            0.0,
            False,
            False,
            tuple(self._milestones),
        )


# ---------------------------------------------------------------------------
# Offline Deterministic Environment 2: Multi-Hop Lookup / Reasoning QA
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Article:
    title: str
    sentences: tuple[str, ...]
    aliases: tuple[str, ...] = ()


class MultiHopQAEnv(Environment):
    """Wikipedia-style ``Search[entity]`` / ``Lookup[kw]`` / ``Finish[ans]`` QA world.

    Scenarios:
        - ``"observatory_architect"`` (default): 3-hop question where hop 2 surfaces
          a deceptive founding year (``1964``) alongside the founder's name
          (``Dr. Helena Vance``), luring greedy policies into premature
          ``Finish[1964]`` before retrieving the founder's birth year (``1928``).
        - ``"meridian_protocol"``: Multi-hop technical standard question where
          searching the surface phrase ``Meridian Transport RFC`` fails with
          disambiguation suggestions (triggering ``Omega`` repetition abort on
          memoryless retries) before hopping through ``Meridian Working Group``
          to ``VeilMux Transport`` and ``BLAKE2s``.
    """

    SUPPORTED_SCENARIOS = ("observatory_architect", "meridian_protocol")

    def __init__(self, scenario: str = "observatory_architect") -> None:
        if scenario not in self.SUPPORTED_SCENARIOS:
            raise ValueError(
                f"Unknown scenario {scenario!r}; expected one of {self.SUPPORTED_SCENARIOS}"
            )
        self.scenario = scenario
        self.name = f"multihop_qa:{scenario}"

        if scenario == "observatory_architect":
            self.task_prompt = (
                "Question: In what year was the founder of the institute that "
                "operates the Bellwether Solar Array born?"
            )
            self.ground_truth = "1928"
            self._articles = (
                _Article(
                    title="Bellwether Solar Array",
                    sentences=(
                        "The Bellwether Solar Array is a high-altitude heliostat facility located on Mount Veridian.",
                        "Construction of the array concluded in 1998 under a regional consortium.",
                        "The Bellwether Solar Array is operated by the Solstice Astrophysical Institute.",
                    ),
                ),
                _Article(
                    title="Solstice Astrophysical Institute",
                    sentences=(
                        "The Solstice Astrophysical Institute is an independent solar research center in Calumet.",
                        "The institute publishes an annual catalog of coronal observations.",
                        "The Solstice Astrophysical Institute was founded in 1964 by Dr. Helena Vance.",
                    ),
                ),
                _Article(
                    title="Helena Vance",
                    aliases=("Dr. Helena Vance",),
                    sentences=(
                        "Helena Vance was a pioneering solar physicist and observatory designer.",
                        "Helena Vance was born in 1928 in Edinburgh and educated in Glasgow.",
                        "She led adaptive mirror calibration research until 1995.",
                    ),
                ),
            )
            self._similar_fallback = {
                "bellwether": ["Bellwether Solar Array", "Solstice Astrophysical Institute"],
            }
            self.total_milestones = 3
        else:
            self.task_prompt = (
                "Question: Which cipher primitive secures the handshake of the "
                "Meridian Transport RFC standardized by the Meridian Working Group?"
            )
            self.ground_truth = "BLAKE2s"
            self._articles = (
                _Article(
                    title="Meridian Working Group",
                    sentences=(
                        "The Meridian Working Group is an industrial telemetry standards body chartered in Zurich.",
                        "Annual plenary meetings review packet framing specifications.",
                        "In 2021, the Meridian Working Group standardized the VeilMux Transport protocol for sensor networks.",
                    ),
                ),
                _Article(
                    title="VeilMux Transport",
                    aliases=("VeilMux Transport protocol",),
                    sentences=(
                        "VeilMux Transport is a lightweight multiplexed datagram protocol for constrained links.",
                        "Flow control uses credit-based windowing over UDP.",
                        "The VeilMux Transport handshake is secured by the BLAKE2s cipher primitive.",
                    ),
                ),
                _Article(
                    title="VeilMux Overview",
                    sentences=(
                        "VeilMux Overview summarizes deployment case studies across industrial gateways.",
                    ),
                ),
            )
            self._similar_fallback = {
                "meridian transport rfc": ["Meridian Working Group", "VeilMux Overview"],
            }
            self.total_milestones = 2

        self._index: dict[str, _Article] = {}
        for art in self._articles:
            self._index[art.title.lower()] = art
            for alias in art.aliases:
                self._index[alias.lower()] = art

        self._current_article: _Article | None = None
        self._lookup_cursors: dict[str, int] = {}
        self._done = False
        self._milestones: list[str] = []
        self.reset()

    def reset(self) -> str:
        self._current_article = None
        self._lookup_cursors = {}
        self._done = False
        self._milestones = []
        return (
            f"{self.task_prompt} | Use Search[entity], Lookup[keyword], "
            "or Finish[answer]."
        )

    def state_summary(self) -> str:
        article_name = self._current_article.title if self._current_article else "none"
        return f"article={article_name}|hops={len(self._milestones)}"

    def available_actions(self) -> list[str]:
        if self._done:
            return []
        templates = ["Search[<entity>]", "Finish[<answer>]"]
        if self._current_article is not None:
            templates.insert(1, "Lookup[<keyword>]")
        return templates

    @staticmethod
    def _keyword_matches_sentence(keyword: str, sentence: str) -> bool:
        kw_low = keyword.lower().strip()
        sent_low = sentence.lower()
        if not kw_low:
            return False
        if kw_low in sent_low:
            return True
        # Handle common English verb/noun inflections (e.g. operates -> operated,
        # founder -> founded) via >=5-char morphological stem prefix.
        if len(kw_low) >= 6:
            stem = kw_low[:5]
            for token in re.findall(r"[a-z0-9]+", sent_low):
                if token.startswith(stem):
                    return True
        return False

    def step(self, action: str) -> StepOutcome:
        if self._done:
            return StepOutcome(
                "Episode has already terminated.",
                0.0,
                True,
                False,
                tuple(self._milestones),
            )

        match = re.match(r"^(Search|Lookup|Finish)\[(.+)\]$", action.strip())
        if not match:
            obs = (
                f"Malformed action {action!r}. Expected Search[entity], "
                "Lookup[keyword], or Finish[answer]."
            )
            return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        verb, arg = match.group(1), match.group(2).strip()
        if verb == "Search":
            article = self._index.get(arg.lower())
            if article is None:
                suggestions = self._similar_fallback.get(arg.lower())
                if not suggestions:
                    suggestions = [a.title for a in self._articles[:2]]
                sug_str = ", ".join(suggestions)
                obs = f"Could not find [{arg}]. Similar entities: [{sug_str}]."
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

            self._current_article = article
            self._lookup_cursors = {}
            tag = f"searched:{article.title}"
            if tag not in self._milestones and article.title != "VeilMux Overview":
                self._milestones.append(tag)
            obs = f"Article [{article.title}]: {article.sentences[0]}"
            return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        if verb == "Lookup":
            if self._current_article is None:
                obs = "Cannot execute Lookup before loading an article with Search[entity]."
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

            matches = [
                sent
                for sent in self._current_article.sentences
                if self._keyword_matches_sentence(arg, sent)
            ]
            if not matches:
                obs = f"No matches for {arg!r} in [{self._current_article.title}]."
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

            key = arg.lower()
            idx = self._lookup_cursors.get(key, 0)
            if idx >= len(matches):
                obs = f"No more matches for {arg!r} in [{self._current_article.title}]."
                return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

            self._lookup_cursors[key] = idx + 1
            obs = (
                f"Match {idx + 1}/{len(matches)} in [{self._current_article.title}]: "
                f"{matches[idx]}"
            )
            return StepOutcome(obs, 0.0, False, False, tuple(self._milestones))

        # Finish[answer]
        self._done = True
        norm_pred = " ".join(arg.lower().split())
        norm_gold = " ".join(self.ground_truth.lower().split())
        if norm_pred == norm_gold:
            obs = f"Correct answer {arg!r} verified. Task solved."
            return StepOutcome(obs, 1.0, True, True, tuple(self._milestones))

        obs = f"Submitted answer {arg!r} is incorrect. Episode terminated."
        return StepOutcome(obs, 0.0, True, False, tuple(self._milestones))


# ---------------------------------------------------------------------------
# Deterministic Policy Actor, Evaluator, SelfReflector, TerminationController
# ---------------------------------------------------------------------------

_QA_STOPWORDS = frozenset(
    {
        "question",
        "in",
        "what",
        "which",
        "who",
        "where",
        "when",
        "how",
        "was",
        "were",
        "is",
        "are",
        "the",
        "a",
        "an",
        "of",
        "that",
        "by",
        "to",
        "on",
        "from",
        "for",
        "does",
        "did",
        "year",
    }
)

_PROPER_ENTITY_RE = re.compile(
    r"\b(?:Dr\.\s+)?[A-Z][A-Za-z0-9-]+(?:\s+[A-Z][A-Za-z0-9-]+)+\b"
)
_SEARCH_HINT_RE = re.compile(r"Search\[([^\]]+)\]")
_SIMILAR_ENTITIES_RE = re.compile(r"Similar entities:\s*\[([^\]]+)\]")


def _extract_entities_from_text(text: str) -> list[str]:
    """Extract ordered proper-noun multi-word entities from English text."""
    ignored_prefixes = ("Question", "Match ", "Article ", "Could ")
    results: list[str] = []
    seen: set[str] = set()
    for match in _PROPER_ENTITY_RE.finditer(text):
        candidate = match.group(0).strip()
        if any(candidate.startswith(pref) for pref in ignored_prefixes):
            continue
        candidate = re.sub(
            r"^(?:The|A|An|In|On|By|At|For|From)\s+", "", candidate
        ).strip()
        if len(candidate.split()) < 2:
            continue
        norm = candidate.lower()
        if norm not in seen:
            seen.add(norm)
            results.append(candidate)
    return results


class DeterministicRuleActor(Actor):
    """Offline heuristic Actor ``pi(a_t | c_t)`` conditioned on verbal reflections.

    Uses surface utility scoring and text extraction over ``ActorContext`` without
    inspecting trial indices. Without reflections, greedy cues fall for deceptive
    shortcut levers, fake keys, unindexed compound titles, and intermediate-hop
    dates; once ``SelfReflector`` populates ``reflection_context``, parsed
    ``Avoid Actions`` and ``Corrective Plan`` directives steer the policy around
    diagnosed failure modes.
    """

    def select_action(self, context: ActorContext) -> str:
        if context.env_name.startswith("multihop_qa:"):
            return self._select_qa_action(context)
        return self._select_textworld_action(context)

    def _select_textworld_action(self, context: ActorContext) -> str:
        actions = list(context.available_actions)
        if not actions:
            return "wait"

        avoid_set = set(parse_avoid_actions_from_context(context.reflection_context))
        visited_transitions = {
            (rec.state_summary.split("|")[0], rec.action) for rec in context.trajectory
        }
        current_room_tag = context.state_summary.split("|")[0]
        holding_key = "_key" in context.state_summary and "inv=[empty]" not in context.state_summary

        prompt_lower = context.task_prompt.lower()
        best_action = actions[0]
        best_score = float("-inf")

        for act in actions:
            score = 0.0
            if act in avoid_set:
                score -= 100.0

            # Deceptive shortcut or ready-made key lures greedy policies on Trial 1
            if "shortcut" in act:
                score += 9.5

            if act.startswith("take "):
                item = act[5:].strip()
                if item in prompt_lower and item not in ("forged_key", "key"):
                    # Direct target objective item (e.g. ledger, calibration_core)
                    score += 25.0
                elif item.endswith("_key"):
                    score += 9.0
                else:
                    score += 7.0

            elif act.startswith("unlock "):
                score += 15.0

            elif act.startswith(("craft ", "temper ")):
                score += 12.0

            elif act.startswith(("go ", "enter ", "return ")):
                if (current_room_tag, act) not in visited_transitions:
                    score += 5.0 + (3.0 if holding_key else 0.0)
                else:
                    score += 2.0 + (1.0 if holding_key else 0.0)

            elif act.startswith("inspect "):
                score += 1.0

            if score > best_score:
                best_score = score
                best_action = act

        return best_action

    def _select_qa_action(self, context: ActorContext) -> str:
        avoid_set = set(parse_avoid_actions_from_context(context.reflection_context))
        plans = parse_corrective_plans_from_context(context.reflection_context)

        hinted_searches: list[str] = []
        for plan in plans:
            for match in _SEARCH_HINT_RE.finditer(plan):
                entity = match.group(1).strip()
                if entity and f"Search[{entity}]" not in avoid_set:
                    hinted_searches.append(entity)

        searched_entities: set[str] = set()
        matched_keywords: set[str] = set()
        tried_on_current_article: set[str] = set()
        current_article: str | None = None

        for rec in context.trajectory:
            m_search = re.match(r"^Search\[(.+)\]$", rec.action)
            if m_search:
                searched_entities.add(m_search.group(1).strip().lower())
                if rec.observation.startswith("Article ["):
                    art_match = re.match(r"^Article \[([^\]]+)\]:", rec.observation)
                    current_article = art_match.group(1) if art_match else None
                    tried_on_current_article = set()
            m_lookup = re.match(r"^Lookup\[(.+)\]$", rec.action)
            if m_lookup:
                kw = m_lookup.group(1).strip().lower()
                m_idx = re.match(r"^Match\s+(\d+)/(\d+)\s+in\s+", rec.observation)
                if m_idx:
                    cur_i, total_n = int(m_idx.group(1)), int(m_idx.group(2))
                    if cur_i >= total_n:
                        tried_on_current_article.add(kw)
                        matched_keywords.add(kw)
                else:
                    tried_on_current_article.add(kw)

        question_entities = _extract_entities_from_text(context.task_prompt)
        keywords = self._extract_question_keywords(context.task_prompt, question_entities)
        expects_year = "what year" in context.task_prompt.lower()

        # Check if the latest observation was a Lookup match containing an answer or next-hop entity
        if context.trajectory and context.trajectory[-1].observation.startswith("Match "):
            last_obs = context.trajectory[-1].observation
            sentence = last_obs.split(": ", 1)[-1]

            candidate_answer = self._extract_candidate_answer(
                sentence, context.task_prompt, expects_year
            )
            if candidate_answer:
                finish_act = f"Finish[{candidate_answer}]"
                if finish_act not in avoid_set:
                    return finish_act

            # Follow newly discovered proper-noun entities in retrieved evidence
            for ent in _extract_entities_from_text(sentence):
                clean_ent = re.sub(r"^Dr\.\s+", "", ent)
                if (
                    ent.lower() not in searched_entities
                    and clean_ent.lower() not in searched_entities
                    and f"Search[{clean_ent}]" not in avoid_set
                ):
                    return f"Search[{clean_ent}]"

        # If no article is loaded yet, pick initial Search entity
        if current_article is None:
            for ent in question_entities:
                act = f"Search[{ent}]"
                if act not in avoid_set and ent.lower() not in searched_entities:
                    return act
                # Without reflection forbidding a failed initial entity search,
                # greedy static entity ranking repeats its top surface entity.
                if act not in avoid_set and not context.reflection_context:
                    return act

            for hinted in hinted_searches:
                if hinted.lower() not in searched_entities:
                    return f"Search[{hinted}]"

            for ent in question_entities:
                if f"Search[{ent}]" not in avoid_set:
                    return f"Search[{ent}]"

        # When an article is loaded, issue Lookup on remaining informative keywords
        if current_article is not None:
            title_tokens = set(re.findall(r"[a-z0-9]+", current_article.lower()))
            for kw in keywords:
                if (
                    kw not in matched_keywords
                    and kw not in tried_on_current_article
                    and kw not in title_tokens
                    and f"Lookup[{kw}]" not in avoid_set
                ):
                    return f"Lookup[{kw}]"

            # Check if corrective reflection hints an unsearched next-hop entity
            for hinted in hinted_searches:
                if hinted.lower() not in searched_entities:
                    return f"Search[{hinted}]"

        # Fallback: explore remaining unsearched hinted or question entities
        for candidate in hinted_searches + question_entities:
            act = f"Search[{candidate}]"
            if act not in avoid_set and candidate.lower() not in searched_entities:
                return act

        return "Finish[unknown]"

    @staticmethod
    def _extract_question_keywords(
        task_prompt: str, entities: Sequence[str]
    ) -> list[str]:
        entity_tokens: set[str] = set()
        for ent in entities:
            entity_tokens.update(re.findall(r"[a-z0-9]+", ent.lower()))

        # Strip leading "Which <noun1> <noun2>" target category descriptor if present
        cleaned_q = re.sub(r"^Question:\s*", "", task_prompt.strip())
        which_match = re.match(r"^Which\s+([a-z]+)\s+([a-z]+)\s+", cleaned_q, re.IGNORECASE)
        answer_type_tokens: set[str] = set()
        if which_match:
            answer_type_tokens.add(which_match.group(1).lower())
            answer_type_tokens.add(which_match.group(2).lower())

        # Split around the anchor entity to order inner-clause predicates first
        anchor_pos = len(cleaned_q)
        if entities:
            idx = cleaned_q.find(entities[-1])
            if idx != -1:
                anchor_pos = idx

        prefix_tokens = re.findall(r"[a-z0-9]+", cleaned_q[:anchor_pos].lower())
        suffix_tokens = re.findall(r"[a-z0-9]+", cleaned_q[anchor_pos:].lower())

        def _valid(tok: str) -> bool:
            return (
                len(tok) >= 4
                and tok not in _QA_STOPWORDS
                and tok not in entity_tokens
                and tok not in answer_type_tokens
            )

        ordered: list[str] = []
        seen: set[str] = set()
        # Right-to-left before anchor entity captures innermost relative clauses first
        for tok in reversed(prefix_tokens):
            if _valid(tok) and tok not in seen:
                seen.add(tok)
                ordered.append(tok)
        for tok in suffix_tokens:
            if _valid(tok) and tok not in seen:
                seen.add(tok)
                ordered.append(tok)
        return ordered

    @staticmethod
    def _extract_candidate_answer(
        sentence: str, task_prompt: str, expects_year: bool
    ) -> str | None:
        if expects_year:
            years = re.findall(r"\b(1[89]\d{2}|20\d{2})\b", sentence)
            if years:
                return years[0]
            return None

        # Technical identifier pattern (e.g. "BLAKE2s cipher primitive")
        which_match = re.search(
            r"Which\s+([a-z]+\s+[a-z]+)", task_prompt, re.IGNORECASE
        )
        if which_match:
            target_phrase = re.escape(which_match.group(1))
            m = re.search(
                rf"\b([A-Za-z0-9][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*)\s+{target_phrase}\b",
                sentence,
                re.IGNORECASE,
            )
            if m:
                return m.group(1)
        return None


class TrajectoryEvaluator(Evaluator):
    """Evaluates binary pass/fail success and partial milestone completion score."""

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
                feedback=(
                    f"Task solved in {len(trajectory)} steps "
                    f"(milestones={len(milestones)}/{env.total_milestones})."
                ),
                milestones_completed=milestones,
            )

        denom = max(1, env.total_milestones)
        partial_score = round(min(0.75, (len(milestones) / denom) * 0.75), 2)

        if heuristic_decision.triggered:
            if heuristic_decision.reason in ("single_step_cycle", "multi_step_cycle"):
                category = "cycle_abort"
            else:
                category = "budget_abort"
            feedback = (
                f"Trial aborted early by heuristic h ({heuristic_decision.reason}): "
                f"{heuristic_decision.detail} Partial score={partial_score:.2f}."
            )
        elif trajectory and trajectory[-1].action.startswith("Finish["):
            category = "wrong_submission"
            feedback = (
                f"Terminal submission {trajectory[-1].action!r} failed verification "
                f"(observation: {trajectory[-1].observation}). Partial score={partial_score:.2f}."
            )
        else:
            category = "terminal_trap"
            last_obs = trajectory[-1].observation if trajectory else "no steps taken"
            feedback = (
                f"Trial ended in terminal failure state ({last_obs}). "
                f"Partial score={partial_score:.2f}."
            )

        return EvaluationSignal(
            passed=False,
            score=partial_score,
            outcome_category=category,
            feedback=feedback,
            milestones_completed=milestones,
        )


class VerbalSelfReflector(SelfReflector):
    """Rule-based verbal self-critique generator ``M_sr(tau, r, mem)``.

    Analyzes failed trajectories, heuristic abort metadata, and evaluator signals
    to synthesize natural-language root-cause diagnoses, explicit ``avoid_actions``,
    and actionable next-trial plans.
    """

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
            return self._reflect_on_heuristic_abort(
                trial_index, task_prompt, trajectory, evaluation, heuristic_decision
            )
        return self._reflect_on_terminal_failure(
            trial_index, task_prompt, trajectory, evaluation
        )

    def _reflect_on_heuristic_abort(
        self,
        trial_index: int,
        task_prompt: str,
        trajectory: Sequence[StepRecord],
        evaluation: EvaluationSignal,
        decision: HeuristicDecision,
    ) -> ReflectionEntry:
        if decision.reason in ("single_step_cycle", "multi_step_cycle"):
            initiating_action, initiating_obs = decision.repeated_pattern[0]
            avoid = [initiating_action]

            sim_match = _SIMILAR_ENTITIES_RE.search(initiating_obs)
            if sim_match:
                candidates = [
                    part.strip()
                    for part in sim_match.group(1).split(",")
                    if part.strip()
                ]
                suggested = candidates[0] if candidates else ""
                diagnosis = (
                    f"Trial {trial_index} stalled in a {decision.cycle_length}-step "
                    f"repetition cycle executing {initiating_action!r} {decision.repetitions} "
                    f"times because the queried entity did not exist in the index."
                )
                plan = (
                    f"Do not repeat {initiating_action!r}. Pivot to indexed disambiguation "
                    f"entity 'Search[{suggested}]' and continue multi-hop Lookup traversal."
                    if suggested
                    else f"Do not repeat {initiating_action!r}; query an alternative entity."
                )
            else:
                cycle_chain = " -> ".join(act for act, _ in decision.repeated_pattern)
                diagnosis = (
                    f"Trial {trial_index} entered a {decision.cycle_length}-step trap loop "
                    f"[{cycle_chain}] repeated {decision.repetitions} times without advancing "
                    f"environment state or inventory."
                )
                plan = (
                    f"Avoid trap action {initiating_action!r}. Explore alternative room "
                    f"passages and gather crafting prerequisites for: {task_prompt}"
                )

            summary = f"{diagnosis} Plan: {plan}"
            return ReflectionEntry(
                trial_index=trial_index,
                failure_mode=decision.reason,
                score=evaluation.score,
                diagnosis=diagnosis,
                avoid_actions=tuple(avoid),
                corrective_plan=plan,
                summary_text=summary,
            )

        # Step budget exceeded
        action_counts: dict[str, int] = {}
        for rec in trajectory:
            action_counts[rec.action] = action_counts.get(rec.action, 0) + 1
        redundant = [act for act, cnt in action_counts.items() if cnt > 1]
        if not redundant and trajectory:
            redundant = [trajectory[-1].action]

        diagnosis = (
            f"Trial {trial_index} exhausted the step budget ({len(trajectory)} steps) "
            f"without completing the objective."
        )
        plan = (
            "Eliminate redundant exploratory steps and prioritize direct milestone-advancing "
            "actions toward target goal completion."
        )
        return ReflectionEntry(
            trial_index=trial_index,
            failure_mode=decision.reason,
            score=evaluation.score,
            diagnosis=diagnosis,
            avoid_actions=tuple(redundant[:2]),
            corrective_plan=plan,
            summary_text=f"{diagnosis} Plan: {plan}",
        )

    def _reflect_on_terminal_failure(
        self,
        trial_index: int,
        task_prompt: str,
        trajectory: Sequence[StepRecord],
        evaluation: EvaluationSignal,
    ) -> ReflectionEntry:
        if not trajectory:
            return ReflectionEntry(
                trial_index=trial_index,
                failure_mode="empty_trajectory",
                score=evaluation.score,
                diagnosis=f"Trial {trial_index} produced no actions.",
                avoid_actions=(),
                corrective_plan="Execute grounded initial exploration action.",
            )

        last_step = trajectory[-1]
        avoid: list[str] = [last_step.action]

        # Multi-hop QA wrong Finish[...] submission critique
        if last_step.action.startswith("Finish["):
            searched = {
                m.group(1).strip().lower()
                for rec in trajectory
                if (m := re.match(r"^Search\[(.+)\]$", rec.action))
            }
            unexplored_entities: list[str] = []
            for rec in reversed(trajectory):
                if rec.observation.startswith("Match "):
                    sentence = rec.observation.split(": ", 1)[-1]
                    for ent in _extract_entities_from_text(sentence):
                        clean_ent = re.sub(r"^Dr\.\s+", "", ent)
                        if (
                            clean_ent.lower() not in searched
                            and ent.lower() not in searched
                            and clean_ent not in unexplored_entities
                        ):
                            unexplored_entities.append(clean_ent)

            next_hop = unexplored_entities[0] if unexplored_entities else ""
            diagnosis = (
                f"Trial {trial_index} submitted incorrect answer via {last_step.action!r} "
                f"at an intermediate reasoning hop before verifying all question constraints."
            )
            if next_hop:
                plan = (
                    f"Do not submit {last_step.action!r}. Follow unexplored entity "
                    f"'Search[{next_hop}]' from retrieved evidence and verify remaining "
                    f"attributes before calling Finish."
                )
            else:
                plan = (
                    f"Do not submit {last_step.action!r}. Re-check retrieved facts against "
                    f"all clauses in: {task_prompt}"
                )
            return ReflectionEntry(
                trial_index=trial_index,
                failure_mode="incorrect_submission",
                score=evaluation.score,
                diagnosis=diagnosis,
                avoid_actions=tuple(avoid),
                corrective_plan=plan,
                summary_text=f"{diagnosis} Plan: {plan}",
            )

        # Text-world broken/deceptive item terminal trap (e.g. unlock X with fragile_item)
        with_match = re.search(r"\bwith\s+([A-Za-z0-9_]+)$", last_step.action)
        if with_match:
            bad_item = with_match.group(1)
            take_bad = f"take {bad_item}"
            if any(rec.action == take_bad for rec in trajectory):
                avoid.append(take_bad)

        diagnosis = (
            f"Trial {trial_index} failed terminally executing {last_step.action!r}: "
            f"{last_step.observation}"
        )
        plan = (
            f"Avoid {', '.join(repr(a) for a in avoid)}. Acquire and process proper "
            f"crafting materials before attempting target unlock."
        )
        return ReflectionEntry(
            trial_index=trial_index,
            failure_mode="terminal_trap",
            score=evaluation.score,
            diagnosis=diagnosis,
            avoid_actions=tuple(avoid),
            corrective_plan=plan,
            summary_text=f"{diagnosis} Plan: {plan}",
        )


class TerminationController:
    """Multi-trial stopping controller halting on success, budget, or stagnation."""

    def __init__(
        self,
        max_trials: int = 4,
        stagnation_patience: int | None = 2,
    ) -> None:
        if max_trials < 1:
            raise ValueError(f"max_trials must be >= 1, got {max_trials}")
        if stagnation_patience is not None and stagnation_patience < 1:
            raise ValueError(
                f"stagnation_patience must be >= 1 or None, got {stagnation_patience}"
            )
        self.max_trials = max_trials
        self.stagnation_patience = stagnation_patience
        self.reset()

    def reset(self) -> None:
        """Reset cross-trial tracking metrics."""
        self._best_score = -1.0
        self._seen_failed_trajectories: set[tuple[str, ...]] = set()
        self._stagnant_streak = 0

    @property
    def stagnant_streak(self) -> int:
        return self._stagnant_streak

    def check(
        self,
        trial_index: int,
        trajectory: Sequence[StepRecord],
        evaluation: EvaluationSignal,
    ) -> TerminationDecision:
        """Determine whether the multi-trial loop should stop after ``trial_index``."""
        if evaluation.passed:
            return TerminationDecision(should_stop=True, reason="task_solved")

        action_signature = tuple(step.action for step in trajectory)
        if (
            action_signature in self._seen_failed_trajectories
            and evaluation.score <= self._best_score
        ):
            self._stagnant_streak += 1
        else:
            self._stagnant_streak = 0

        self._seen_failed_trajectories.add(action_signature)
        if evaluation.score > self._best_score:
            self._best_score = evaluation.score

        if trial_index >= self.max_trials:
            return TerminationDecision(should_stop=True, reason="max_trials_reached")

        if (
            self.stagnation_patience is not None
            and self._stagnant_streak >= self.stagnation_patience
        ):
            return TerminationDecision(should_stop=True, reason="stagnation")

        return TerminationDecision(should_stop=False, reason="continue")


class ReflexionEngine:
    """Orchestrates multi-trial verbal reinforcement learning over an Environment."""

    def __init__(
        self,
        env: Environment,
        actor: Actor | None = None,
        evaluator: Evaluator | None = None,
        reflector: SelfReflector | None = None,
        heuristic: FailureHeuristic | None = None,
        memory: EpisodicReflectionBuffer | None = None,
        termination: TerminationController | None = None,
        *,
        enable_reflection: bool = True,
    ) -> None:
        self.env = env
        self.actor = actor if actor is not None else DeterministicRuleActor()
        self.evaluator = evaluator if evaluator is not None else TrajectoryEvaluator()
        self.reflector = reflector if reflector is not None else VerbalSelfReflector()
        self.heuristic = (
            heuristic if heuristic is not None else FailureHeuristic(omega=2, epsilon=12)
        )
        self.memory = (
            memory if memory is not None else EpisodicReflectionBuffer(max_reflections=3)
        )
        self.termination = (
            termination
            if termination is not None
            else TerminationController(max_trials=4, stagnation_patience=2)
        )
        self.enable_reflection = enable_reflection

    def run(self) -> RunResult:
        """Execute multi-trial Actor-Evaluator-Self-Reflection loop."""
        self.memory.clear()
        self.termination.reset()

        trials: list[TrialRecord] = []
        total_steps = 0
        stop_reason = "max_trials_reached"
        solved = False

        for trial_idx in range(1, self.termination.max_trials + 1):
            obs = self.env.reset()
            injected_context = (
                self.memory.format_context() if self.enable_reflection else ""
            )

            trajectory: list[StepRecord] = []
            last_outcome: StepOutcome | None = None
            heuristic_decision = HeuristicDecision(triggered=False, reason="none")

            while True:
                state_before = self.env.state_summary()
                context = ActorContext(
                    task_prompt=self.env.task_prompt,
                    env_name=self.env.name,
                    state_summary=state_before,
                    current_observation=obs,
                    available_actions=tuple(self.env.available_actions()),
                    trajectory=tuple(trajectory),
                    reflection_context=injected_context,
                )
                action = self.actor.select_action(context)
                outcome = self.env.step(action)
                last_outcome = outcome

                step_rec = StepRecord(
                    step_index=len(trajectory) + 1,
                    state_summary=state_before,
                    action=action,
                    observation=outcome.observation,
                    reward=outcome.reward,
                    done=outcome.done,
                )
                trajectory.append(step_rec)
                total_steps += 1
                obs = outcome.observation

                if outcome.done:
                    break

                heuristic_decision = self.heuristic.evaluate(
                    s_t=state_before,
                    a_t=action,
                    history=trajectory,
                )
                if heuristic_decision.triggered:
                    break

            evaluation = self.evaluator.evaluate(
                env=self.env,
                trajectory=trajectory,
                last_outcome=last_outcome,
                heuristic_decision=heuristic_decision,
            )

            reflection_entry: ReflectionEntry | None = None
            if not evaluation.passed and self.enable_reflection:
                reflection_entry = self.reflector.reflect(
                    trial_index=trial_idx,
                    task_prompt=self.env.task_prompt,
                    trajectory=trajectory,
                    evaluation=evaluation,
                    heuristic_decision=heuristic_decision,
                    memory=self.memory,
                )
                self.memory.add(reflection_entry)

            trials.append(
                TrialRecord(
                    trial_index=trial_idx,
                    steps=tuple(trajectory),
                    evaluation=evaluation,
                    heuristic_decision=heuristic_decision,
                    reflection=reflection_entry,
                    injected_context=injected_context,
                )
            )

            term_decision = self.termination.check(
                trial_index=trial_idx,
                trajectory=trajectory,
                evaluation=evaluation,
            )
            if term_decision.should_stop:
                stop_reason = term_decision.reason
                solved = evaluation.passed
                break

        return RunResult(
            task_name=self.env.name,
            task_prompt=self.env.task_prompt,
            solved=solved,
            stop_reason=stop_reason,
            trials=tuple(trials),
            active_reflections=tuple(self.memory.entries()),
            evicted_reflections_count=self.memory.evicted_count,
            total_steps=total_steps,
        )
