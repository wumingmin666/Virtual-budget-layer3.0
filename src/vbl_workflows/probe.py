from dataclasses import replace
from types import MappingProxyType
from uuid import uuid4

from vbl import Reason

from .results import ReasoningResult
from .workflow import ReasoningWorkflow


def probe(
    flow: ReasoningWorkflow, first: ReasoningResult, budget: int, *, subset: set[str] | None = None
) -> ReasoningResult:
    """Branch from recorded token IDs without submitting a new reasoning request."""
    io = flow.executor.model
    rows = {}
    answers = {}
    plan = first.plan
    if subset is not None:
        inputs = [t for t in plan.inputs if t.sample_id in subset]
        cap = plan.reasoning_hard_cap
        plan = flow.plan_budget(inputs, reasoning_budget=cap * len(inputs), reasoning_hard_cap=cap)
    for t in plan.inputs:
        sid = t.sample_id
        row = first.stage.rows[sid]
        prefix = row.token_ids[:budget]
        text = io.adapter.decode(prefix)
        rows[sid] = replace(
            row,
            token_ids=prefix,
            text=text,
            reason=row.reason if len(prefix) == len(row.token_ids) else Reason.BUDGET,
        )
        _, opened = io.render(flow.task.build_prompt(t))
        visible = io.visible(text, opened)
        if visible is None:
            from vbl_tasks import AnswerResolution

            answers[sid] = AnswerResolution(False, "thinking")
        else:
            answers[sid] = flow.task.contract.resolve_reasoning(visible)
    return replace(
        first,
        plan=plan,
        stage=replace(first.stage, rows=MappingProxyType(rows), snapshot=None),
        resolutions=MappingProxyType(answers),
        batch_id=uuid4().hex,
    )
