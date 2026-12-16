"""Optional stdlib ``urllib.request`` LLM adapters for Actor and SelfReflector.

Supports OpenAI Chat Completions (``OPENAI_API_KEY``, optional ``OPENAI_MODEL``)
and Anthropic Messages (``ANTHROPIC_API_KEY`` + ``ANTHROPIC_MODEL``) using only
the Python standard library, falling back cleanly to deterministic offline rule
engines when API keys are unset.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import os
import re
from typing import Mapping, Sequence
import urllib.error
import urllib.request

from .engine import (
    Actor,
    ActorContext,
    DeterministicRuleActor,
    EvaluationSignal,
    SelfReflector,
    VerbalSelfReflector,
)
from .heuristics import HeuristicDecision, StepRecord
from .memory import EpisodicReflectionBuffer, ReflectionEntry


class TextCompletionClient(ABC):
    """Minimal synchronous chat completion transport interface."""

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send system + user messages and return raw assistant response text."""


class OpenAIChatClient(TextCompletionClient):
    """Stdlib ``urllib.request`` client for OpenAI-compatible chat completions."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        endpoint: str | None = None,
        timeout: float = 30.0,
        temperature: float = 0.0,
    ) -> None:
        resolved_key = (
            api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY must be provided for OpenAIChatClient.")
        self.api_key = resolved_key
        self.model = (
            model if model is not None else os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        ).strip() or "gpt-4o-mini"
        self.endpoint = (
            endpoint
            if endpoint is not None
            else os.environ.get(
                "OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions"
            )
        ).strip()
        self.timeout = timeout
        self.temperature = temperature

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            raw = response.read().decode("utf-8")
        parsed = json.loads(raw)
        choices = parsed.get("choices") or []
        if not choices:
            raise ValueError("OpenAI response contained no choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError("OpenAI response message missing string content.")
        return content.strip()


class AnthropicMessagesClient(TextCompletionClient):
    """Stdlib ``urllib.request`` client for the Anthropic Messages endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        endpoint: str | None = None,
        timeout: float = 30.0,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        resolved_key = (
            api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        ).strip()
        resolved_model = (
            model if model is not None else os.environ.get("ANTHROPIC_MODEL", "")
        ).strip()
        if not resolved_key:
            raise ValueError("ANTHROPIC_API_KEY must be provided for AnthropicMessagesClient.")
        if not resolved_model:
            raise ValueError(
                "ANTHROPIC_MODEL environment variable must be set when using AnthropicMessagesClient."
            )
        self.api_key = resolved_key
        self.model = resolved_model
        self.endpoint = (
            endpoint
            if endpoint is not None
            else os.environ.get(
                "ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1/messages"
            )
        ).strip()
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            raw = response.read().decode("utf-8")
        parsed = json.loads(raw)
        blocks = parsed.get("content") or []
        texts = [
            blk.get("text", "")
            for blk in blocks
            if isinstance(blk, dict) and blk.get("type") == "text"
        ]
        combined = "\n".join(t for t in texts if t).strip()
        if not combined:
            raise ValueError("Anthropic response contained no text blocks.")
        return combined


_ACTION_PREFIX_RE = re.compile(r"^ACTION:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_QA_COMMAND_RE = re.compile(r"\b(Search|Lookup|Finish)\[[^\]]+\]")
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class LLMActor(Actor):
    """LLM-backed Actor conditioning action generation on episodic reflections."""

    SYSTEM_PROMPT = (
        "You are an autonomous decision-making Actor inside a Reflexion loop. "
        "Carefully obey any Episodic Self-Reflections from prior trials, never "
        "repeat listed Avoid Actions, and output a single line formatted as:\n"
        "ACTION: <valid_action>"
    )

    def __init__(
        self,
        client: TextCompletionClient,
        fallback_actor: Actor | None = None,
        *,
        fallback_on_error: bool = True,
    ) -> None:
        self.client = client
        self.fallback_actor = (
            fallback_actor if fallback_actor is not None else DeterministicRuleActor()
        )
        self.fallback_on_error = fallback_on_error

    def select_action(self, context: ActorContext) -> str:
        user_prompt = (
            context.format_prompt()
            + "\n\nRespond with exactly one valid command using `ACTION: <command>`."
        )
        try:
            raw = self.client.complete(self.SYSTEM_PROMPT, user_prompt)
            parsed = self._parse_and_validate_action(raw, context)
            if parsed is not None:
                return parsed
            if not self.fallback_on_error:
                raise ValueError(f"Could not parse valid action from response: {raw!r}")
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError):
            if not self.fallback_on_error:
                raise
        return self.fallback_actor.select_action(context)

    @staticmethod
    def _parse_and_validate_action(raw: str, context: ActorContext) -> str | None:
        candidate = raw.strip()
        prefix_match = _ACTION_PREFIX_RE.search(candidate)
        if prefix_match:
            candidate = prefix_match.group(1).strip()
        else:
            first_line = next(
                (ln.strip() for ln in candidate.splitlines() if ln.strip()), ""
            )
            candidate = first_line

        if context.env_name.startswith("multihop_qa:"):
            qa_match = _QA_COMMAND_RE.search(candidate)
            return qa_match.group(0) if qa_match else None

        lower_map = {act.lower(): act for act in context.available_actions}
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
        for act in context.available_actions:
            if act.lower() in raw.lower():
                return act
        return None


class LLMSelfReflector(SelfReflector):
    """LLM-backed verbal critique generator returning structured ``ReflectionEntry``."""

    SYSTEM_PROMPT = (
        "You are the Self-Reflection critic in a verbal reinforcement learning loop. "
        "Given a failed trajectory and evaluator feedback, output strict JSON with keys:\n"
        '{"diagnosis": "<concise root cause>", '
        '"avoid_actions": ["<exact trap or premature action>"], '
        '"corrective_plan": "<concrete next-trial instruction>"}'
    )

    def __init__(
        self,
        client: TextCompletionClient,
        fallback_reflector: SelfReflector | None = None,
        *,
        fallback_on_error: bool = True,
    ) -> None:
        self.client = client
        self.fallback_reflector = (
            fallback_reflector
            if fallback_reflector is not None
            else VerbalSelfReflector()
        )
        self.fallback_on_error = fallback_on_error

    def reflect(
        self,
        trial_index: int,
        task_prompt: str,
        trajectory: Sequence[StepRecord],
        evaluation: EvaluationSignal,
        heuristic_decision: HeuristicDecision,
        memory: EpisodicReflectionBuffer,
    ) -> ReflectionEntry:
        traj_lines = [
            f"Step {s.step_index}: state={s.state_summary} | action={s.action!r} -> obs={s.observation}"
            for s in trajectory
        ]
        user_prompt = "\n".join(
            [
                f"Trial: {trial_index}",
                f"Task: {task_prompt}",
                f"Evaluator Feedback: {evaluation.feedback}",
                f"Heuristic Triggered: {heuristic_decision.triggered} ({heuristic_decision.reason})",
                "Trajectory:",
                *traj_lines,
            ]
        )
        try:
            raw = self.client.complete(self.SYSTEM_PROMPT, user_prompt)
            return self._parse_reflection_json(
                raw=raw,
                trial_index=trial_index,
                evaluation=evaluation,
                heuristic_decision=heuristic_decision,
            )
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError):
            if not self.fallback_on_error:
                raise
        return self.fallback_reflector.reflect(
            trial_index=trial_index,
            task_prompt=task_prompt,
            trajectory=trajectory,
            evaluation=evaluation,
            heuristic_decision=heuristic_decision,
            memory=memory,
        )

    @staticmethod
    def _parse_reflection_json(
        raw: str,
        trial_index: int,
        evaluation: EvaluationSignal,
        heuristic_decision: HeuristicDecision,
    ) -> ReflectionEntry:
        payload_text = raw.strip()
        fenced = _FENCED_JSON_RE.search(payload_text)
        if fenced:
            payload_text = fenced.group(1)
        else:
            start = payload_text.find("{")
            end = payload_text.rfind("}")
            if start != -1 and end > start:
                payload_text = payload_text[start : end + 1]

        data = json.loads(payload_text)
        diagnosis = str(data.get("diagnosis", "")).strip()
        if not diagnosis:
            raise ValueError("Reflection JSON missing non-empty 'diagnosis'.")
        raw_avoid = data.get("avoid_actions") or []
        if not isinstance(raw_avoid, list):
            raise ValueError("'avoid_actions' must be a JSON list.")
        avoid_actions = tuple(str(x).strip() for x in raw_avoid if str(x).strip())
        plan = str(data.get("corrective_plan", "")).strip()
        failure_mode = (
            heuristic_decision.reason
            if heuristic_decision.triggered
            else evaluation.outcome_category
        )
        return ReflectionEntry(
            trial_index=trial_index,
            failure_mode=failure_mode,
            score=evaluation.score,
            diagnosis=diagnosis,
            avoid_actions=avoid_actions,
            corrective_plan=plan,
            summary_text=f"{diagnosis} Plan: {plan}",
        )


def resolve_backends(
    *,
    use_llm: bool = False,
    env: Mapping[str, str] | None = None,
) -> tuple[Actor, SelfReflector, str]:
    """Select LLM-backed or deterministic offline Actor + SelfReflector pair."""
    if not use_llm:
        return DeterministicRuleActor(), VerbalSelfReflector(), "deterministic-offline"

    environ = os.environ if env is None else env
    openai_key = environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        client = OpenAIChatClient(
            api_key=openai_key,
            model=environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            endpoint=environ.get(
                "OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions"
            ),
        )
        return LLMActor(client), LLMSelfReflector(client), f"openai:{client.model}"

    anthropic_key = environ.get("ANTHROPIC_API_KEY", "").strip()
    anthropic_model = environ.get("ANTHROPIC_MODEL", "").strip()
    if anthropic_key and anthropic_model:
        client = AnthropicMessagesClient(
            api_key=anthropic_key,
            model=anthropic_model,
            endpoint=environ.get(
                "ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1/messages"
            ),
        )
        return LLMActor(client), LLMSelfReflector(client), f"anthropic:{client.model}"

    return DeterministicRuleActor(), VerbalSelfReflector(), "deterministic-offline"
