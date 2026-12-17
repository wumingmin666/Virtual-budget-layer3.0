"""Collect full trajectories. References are used only after reasoning has stopped."""

import json

from vbl import Reason
from vbl_evaluation import NumericScorer
from vbl_workflows import ReasoningWorkflow, Sampling


def sample_batch(flow, batch, scorer, cap, offset, draws):
    plan = flow.plan_budget(
        batch.inputs, reasoning_budget=cap * len(batch.inputs), reasoning_hard_cap=cap
    )
    gold = {ref.key.sample_id: ref.answer for ref in batch.references}
    records = {sid: dict(sample_id=sid, draws=[]) for sid in plan.ids}
    for draw in range(draws):
        seeds = {sid: offset + draw * len(records) + i for i, sid in enumerate(records)}
        result = flow.run_reasoning(batch.inputs, plan, seeds=seeds)
        for sid, record in records.items():
            row = result.stage.rows[sid]
            n = len(row.token_ids)
            eos = row.reason is Reason.EOS
            if not 0 < n <= cap or (
                not eos
                and (
                    n != cap
                    or row.reason not in (Reason.HARD_CAP, Reason.BUDGET, Reason.POOL_BUDGET)
                )
            ):
                raise RuntimeError(f"incomplete LiveCorrect trajectory for {sid}")
            if record.setdefault("prompt", row.input_ids) != row.input_ids:
                raise RuntimeError("prompt changed between draws")
            answer = result.resolutions[sid]
            judgment = scorer.score(answer, gold.get(sid))
            if judgment.correct is None:
                raise ValueError(f"unscorable reference for {sid}")
            record["draws"].append(
                dict(
                    seed=seeds[sid],
                    tokens=row.token_ids,
                    length=n,
                    eos=eos,
                    natural_valid=answer.valid if eos else None,
                    natural_correct=judgment.correct if eos and answer.valid else None,
                    resolution_status=answer.status if eos else "censored",
                )
            )
    return list(records.values())


def collect_samples(runtime, adapter, task, cfg, sets, folder, seed, draws, *, interval):
    workflow = cfg["workflow"]
    flow = ReasoningWorkflow(
        runtime, adapter, task, reasoning_sampling=Sampling(**workflow["reasoning_sampling"])
    )
    scorer = NumericScorer(**cfg["evaluation"])
    for split, batches in sets.items():
        with (folder / f"{split}.jsonl").open("x") as stream:
            for batch in batches:
                rows = sample_batch(
                    flow, batch, scorer, workflow["reasoning_hard_cap"], seed, draws
                )
                runtime.assert_invariants()
                for row in rows:
                    stream.write(json.dumps(row) + "\n")
                seed += draws * len(rows)
                print("live_correct", split, len(rows), "draws", draws, flush=True)
