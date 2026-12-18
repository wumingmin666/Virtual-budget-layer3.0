"""Translate task prompts and model-specific output boundaries to exact requests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from vbl import GenerationRequest, StructuredOutputConstraint
from vbl.backends import FakeRequest
from vbl.errors import CapacityError
from vbl.models import ModelAdapter
from vbl_tasks import AnswerResolution, Prompt, Task


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0
    top_p: float = 1
    seed: int = 0
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        self.request((0,))

    def request(
        self, ids: tuple[int, ...], constraint: StructuredOutputConstraint | None = None
    ) -> GenerationRequest:
        return GenerationRequest(
            prompt_token_ids=ids,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=self.seed,
            ignore_eos=self.ignore_eos,
            output_constraint=constraint,
        )


class ScriptedModelAdapter:
    """Deterministic FakeBackend scripts, keyed by sample ID. One code point per token."""

    model = "scripted"

    def __init__(
        self,
        reasoning: Mapping[str, str | FakeRequest],
        answers: Mapping[str, str | FakeRequest] | None = None,
        *,
        max_model_len: int = 4096,
        assistant_prefix: str = "",
    ):
        self.scripts = {"reasoning": dict(reasoning), "answer": dict(answers or {})}
        self.max_model_len = max_model_len
        self.assistant_prefix = assistant_prefix

    def request(self, stage: str, sid: str) -> FakeRequest:
        if sid not in self.scripts[stage]:
            raise ValueError(f"no Fake {stage} script for sample {sid!r}")
        script = self.scripts[stage][sid]
        return (
            script
            if isinstance(script, FakeRequest)
            else FakeRequest(token_ids=tuple(map(ord, script)))
        )

    def decode(self, ids: tuple[int, ...]) -> str:
        return "".join(map(chr, ids))


@dataclass(frozen=True)
class OutputProtocol:
    """A template may open a reasoning section before the first generated token."""

    start: str = "<think>"
    end: str = "</think>"

    def __post_init__(self) -> None:
        if (
            any(not isinstance(x, str) or not x.strip() for x in (self.start, self.end))
            or self.start in self.end
            or self.end in self.start
        ):
            raise ValueError("distinct nonempty thinking markers required")

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> OutputProtocol | None:
        """Resolve a model's answer visibility without inspecting its name."""
        rule = config.get("output_protocol", {"mode": "plain"})
        if rule == {"mode": "plain"}:
            return None
        if (
            not isinstance(rule, dict)
            or set(rule) != {"mode", "start", "end"}
            or rule["mode"] != "tagged"
        ):
            raise ValueError("output_protocol requires plain or tagged with start and end")
        return cls(rule["start"], rule["end"])

    def visible(self, text: str, opened: bool) -> str | None:
        if self.start in text:
            text = text.rsplit(self.start, 1)[1]
            opened = True
        if opened and self.end not in text:
            return None
        return text.rsplit(self.end, 1)[-1]


class ModelIO:
    def __init__(
        self,
        adapter: ModelAdapter | ScriptedModelAdapter,
        supported: tuple[str, ...],
        protocol: OutputProtocol | None,
    ):
        self.adapter = adapter
        self.supported = supported
        self.protocol = protocol
        self.limit = (
            adapter.max_model_len
            if isinstance(adapter, ScriptedModelAdapter)
            else adapter.context_window.effective_limit
        )

    def encode(self, text: str) -> tuple[int, ...]:
        if isinstance(self.adapter, ScriptedModelAdapter):
            return tuple(map(ord, text))
        return tuple(self.adapter.tokenizer.encode(text, add_special_tokens=False))

    def render(self, prompt: Prompt) -> tuple[tuple[int, ...], bool]:
        if isinstance(self.adapter, ScriptedModelAdapter):
            text = (prompt.system_prompt or "") + prompt.content + self.adapter.assistant_prefix
        else:
            text = self.adapter.render(
                prompt.content, policy=prompt.policy, system_prompt=prompt.system_prompt
            )
        return self.encode(text), bool(
            self.protocol and text.rstrip().endswith(self.protocol.start)
        )

    def visible(self, text: str, opened: bool) -> str | None:
        return self.protocol.visible(text, opened) if self.protocol else text

    def reasoning_text(self, ids: tuple[int, ...]) -> str:
        if self.protocol and isinstance(self.adapter, ModelAdapter):
            return self.adapter.decode(ids, preserve=(self.protocol.start, self.protocol.end))
        return self.adapter.decode(ids)

    def resolve(self, task: Task, text: str, opened: bool, *, eos: bool = True) -> AnswerResolution:
        visible = self.visible(text, opened)
        if visible is None:
            return AnswerResolution(False, "thinking")
        boundary = getattr(task.contract, "resolve_boundary", None)
        if boundary is not None:
            return boundary(visible, eos=eos)
        return task.contract.resolve_reasoning(visible)

    def suffix(self, instruction: str, thinking: bool) -> tuple[int, ...]:
        end = "\n" + self.protocol.end if thinking and self.protocol else ""
        return self.encode(end + instruction)

    def build(
        self,
        stage: str,
        sid: str,
        ids: tuple[int, ...],
        cap: int,
        sampling: Sampling,
        constraint: StructuredOutputConstraint | None = None,
        *,
        skip: bool = False,
    ) -> object:
        req = sampling.request(ids, constraint)
        if len(ids) + cap > self.limit:
            raise CapacityError(f"{stage} for {sid} exceeds context window {self.limit}")
        if isinstance(self.adapter, ScriptedModelAdapter):
            return None if skip else self.adapter.request(stage, sid)
        self.adapter.prepare(req, cap, self.supported)
        return req
