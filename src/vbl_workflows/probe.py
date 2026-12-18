from types import MappingProxyType
from uuid import uuid4

from vbl import Reason

from .results import ReasoningResult, StageResult, StageRun
from .workflow import ReasoningWorkflow


def restore_prefixes(flow: ReasoningWorkflow, inputs, prefixes, cap: int) -> ReasoningResult:
    """Restore only the observed prefix. No call to the reasoning executor or budget ledger."""
    items = tuple(inputs)
    plan = flow.plan_budget(items, reasoning_budget=cap * len(items), reasoning_hard_cap=cap)
    if set(plan.ids) != set(prefixes):
        raise ValueError("mismatched offline prefixes")
    rows = {}
    answers = {}
    io = flow.executor.model
    batch = uuid4().hex
    for item in items:
        sid = item.sample_id
        prompt, tokens, eos = prefixes[sid]
        rendered, opened = io.render(flow.task.build_prompt(item))
        if tuple(prompt) != rendered or len(tokens) > cap or (not tokens and eos):
            raise ValueError("wrong saved prompt or prefix boundary")
        ids = tuple(tokens)
        text = io.adapter.decode(ids)
        visible = io.visible(text, opened)
        if visible is None:
            from vbl_tasks import AnswerResolution

            answers[sid] = AnswerResolution(False, "thinking")
        else:
            answers[sid] = flow.task.contract.resolve_reasoning(visible)
        rows[sid] = StageResult(
            query_id=f"{batch}:{sid}",
            input_ids=rendered,
            token_ids=ids,
            text=text,
            reason=Reason.EOS if eos else Reason.BUDGET,
            allocation=None,
            hard_cap=cap,
            prefill_count=0,
            recomputed_tokens=0,
            preemptions=0,
            request_identity="offline",
        )
    return ReasoningResult(
        plan,
        StageRun(MappingProxyType(rows), None, 0.0),
        MappingProxyType(answers),
        batch,
        flow._owner,
    )
