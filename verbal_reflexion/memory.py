"""Bounded sliding-window episodic reflection memory buffer.

Stores structured natural-language self-critiques across trials with strict FIFO
eviction capped at ``max_reflections`` (default ``3``, matching Shinn et al. 2023)
and formats retained lessons for injection into the Actor's trial context ``c_t``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ReflectionEntry:
    """Structured verbal critique distilled from a failed trial trajectory."""

    trial_index: int
    failure_mode: str
    score: float
    diagnosis: str
    avoid_actions: tuple[str, ...] = ()
    corrective_plan: str = ""
    summary_text: str = ""

    def format_for_prompt(self) -> str:
        """Render this critique entry as a natural-language context block."""
        avoid_str = "; ".join(self.avoid_actions) if self.avoid_actions else "(none)"
        lines = [
            (
                f"[Trial {self.trial_index} Critique | "
                f"failure={self.failure_mode} | score={self.score:.2f}]"
            ),
            f"Diagnosis: {self.diagnosis}",
            f"Avoid Actions: {avoid_str}",
            f"Corrective Plan: {self.corrective_plan}",
        ]
        if self.summary_text:
            lines.append(f"Summary: {self.summary_text}")
        return "\n".join(lines)


class EpisodicReflectionBuffer:
    """Sliding-window FIFO episodic memory bounded to ``max_reflections`` critiques."""

    def __init__(self, max_reflections: int = 3) -> None:
        if max_reflections < 0:
            raise ValueError(f"max_reflections must be >= 0, got {max_reflections}")
        self._max_reflections = max_reflections
        self._buffer: deque[ReflectionEntry] = deque()
        self._total_added = 0
        self._evicted_count = 0

    @property
    def max_reflections(self) -> int:
        """Maximum number of reflections retained concurrently in context."""
        return self._max_reflections

    @property
    def total_added(self) -> int:
        """Total critiques recorded across all trials (including evicted entries)."""
        return self._total_added

    @property
    def evicted_count(self) -> int:
        """Total critiques evicted by FIFO sliding-window truncation."""
        return self._evicted_count

    def __len__(self) -> int:
        return len(self._buffer)

    def __iter__(self):
        return iter(self._buffer)

    def clear(self) -> None:
        """Reset episodic buffer completely."""
        self._buffer.clear()
        self._total_added = 0
        self._evicted_count = 0

    def add(self, entry: ReflectionEntry) -> ReflectionEntry | None:
        """Append ``entry`` and evict the oldest reflection FIFO if at capacity.

        Returns:
            The evicted ``ReflectionEntry`` if capacity was exceeded, else ``None``.
        """
        self._total_added += 1
        if self._max_reflections == 0:
            self._evicted_count += 1
            return entry

        evicted: ReflectionEntry | None = None
        if len(self._buffer) >= self._max_reflections:
            evicted = self._buffer.popleft()
            self._evicted_count += 1
        self._buffer.append(entry)
        return evicted

    def entries(self) -> list[ReflectionEntry]:
        """Return retained reflections ordered oldest-to-newest within window."""
        return list(self._buffer)

    def trial_indices(self) -> list[int]:
        """Return trial indices of currently retained reflections."""
        return [entry.trial_index for entry in self._buffer]

    def active_avoid_actions(self) -> tuple[str, ...]:
        """Collect unique ``avoid_actions`` strictly from retained window entries."""
        seen: set[str] = set()
        ordered: list[str] = []
        for entry in self._buffer:
            for action in entry.avoid_actions:
                cleaned = action.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    ordered.append(cleaned)
        return tuple(ordered)

    def format_context(self) -> str:
        """Format retained reflections for injection into Actor context ``c_t``."""
        if not self._buffer:
            return ""
        blocks = [entry.format_for_prompt() for entry in self._buffer]
        header = (
            f"=== Episodic Self-Reflections "
            f"({len(self._buffer)}/{self._max_reflections} active) ==="
        )
        return header + "\n" + "\n\n".join(blocks)


_AVOID_LINE_RE = re.compile(r"^Avoid Actions:\s*(.+)$", re.MULTILINE)
_PLAN_LINE_RE = re.compile(r"^Corrective Plan:\s*(.+)$", re.MULTILINE)


def parse_avoid_actions_from_context(reflection_context: str) -> tuple[str, ...]:
    """Extract avoided actions strictly from formatted reflection context text."""
    if not reflection_context.strip():
        return ()
    seen: set[str] = set()
    extracted: list[str] = []
    for match in _AVOID_LINE_RE.finditer(reflection_context):
        raw = match.group(1).strip()
        if not raw or raw == "(none)":
            continue
        for part in raw.split(";"):
            action = part.strip()
            if action and action not in seen:
                seen.add(action)
                extracted.append(action)
    return tuple(extracted)


def parse_corrective_plans_from_context(reflection_context: str) -> tuple[str, ...]:
    """Extract corrective plan lines from formatted reflection context text."""
    if not reflection_context.strip():
        return ()
    return tuple(
        match.group(1).strip()
        for match in _PLAN_LINE_RE.finditer(reflection_context)
        if match.group(1).strip()
    )
