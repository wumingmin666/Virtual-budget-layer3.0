"""Paired prefix outcomes. Only the scorer receives gold answers."""

import json

from vbl import Reason
from vbl_evaluation import NumericScorer
from vbl_workflows import AnswerBudget, ReasoningWorkflow, Sampling
from vbl_workflows.probe import probe


def sample_batch(flow, batch, scorer, cap, interval, offset, draws, *, retain_tokens=False):
    plan = flow.plan_budget(
        batch.inputs, reasoning_budget=len(batch.inputs) * cap, reasoning_hard_cap=cap
    )
    gold = {r.key.sample_id: r.answer for r in batch.references}
    records = {sid: dict(sample_id=sid, draws=[]) for sid in plan.ids}
    zero = {}
    for draw in range(draws):
        seeds = {sid: offset + draw * len(records) + i for i, sid in enumerate(records)}
        first = flow.run_reasoning(batch.inputs, plan, seeds=seeds)
        for sid, record in records.items():
            row = first.stage.rows[sid]
            n = len(row.token_ids)
            if not (
                0 < n <= cap
                and (
                    row.reason is Reason.EOS
                    or (
                        n == cap
                        and row.reason in (Reason.HARD_CAP, Reason.BUDGET, Reason.POOL_BUDGET)
                    )
                )
            ):
                raise RuntimeError(f"invalid reasoning trajectory for {sid}")
            if record.setdefault("prompt", row.input_ids) != row.input_ids:
                raise RuntimeError("prompt changed within a draw group")
            record["draws"].append(
                dict(
                    seed=seeds[sid],
                    length=n,
                    eos=row.reason is Reason.EOS,
                    success=[],
                    answer_tokens=[],
                    sources=[],
                    requests=0,
                )
            )

            if retain_tokens:
                record["draws"][-1]["tokens"] = row.token_ids

        previous = {}
        for b in range(0, cap + 1, interval):
            # Only the empty prefix and identical post-EOS endpoints are reused.
            active = {
                sid
                for sid, row in first.stage.rows.items()
                if (b == 0 and sid not in zero) or (b > 0 and b - interval < len(row.token_ids))
            }
            if active:
                branch = probe(flow, first, b, subset=active)
                answers = flow.run_finalization(flow.select_candidates(branch), branch.plan)
                result = flow.combine(branch, answers)
                if not result.complete:
                    raise RuntimeError("answer probe failed")
                for p in result.predictions:
                    correct = scorer.score(p.final_answer, gold[p.sample_id]).correct
                    if correct is None:
                        raise ValueError("unscorable reference")
                    previous[p.sample_id] = (
                        int(correct),
                        p.finalization.output_tokens if p.forced else 0,
                        p.answer_source,
                    )
                    records[p.sample_id]["draws"][-1]["requests"] += int(p.forced)
                if b == 0:
                    zero.update(previous)
            for sid, record in records.items():
                y, cost, source = (zero if b == 0 else previous)[sid]
                d = record["draws"][-1]
                d["success"].append(y)
                d["answer_tokens"].append(cost)
                d["sources"].append(source)
    return list(records.values())


def collect_samples(
    runtime, adapter, task, cfg, sets, folder, seed, draws, *, interval, retain_tokens=False
):
    f = cfg["workflow"]
    flow = ReasoningWorkflow(
        runtime,
        adapter,
        task,
        answer_budget=AnswerBudget(**f["answer_budget"]),
        finalization_mode=f["finalization_mode"],
        reasoning_sampling=Sampling(**f["reasoning_sampling"]),
        answer_sampling=Sampling(**f["answer_sampling"]),
        finalize_on_policy_finish=f.get("finalize_on_policy_finish", False),
    )
    scorer = NumericScorer(**cfg["evaluation"])
    for split, batches in sets.items():
        with (folder / f"{split}.jsonl").open("x") as stream:
            for batch in batches:
                rows = sample_batch(
                    flow,
                    batch,
                    scorer,
                    f["reasoning_hard_cap"],
                    interval,
                    seed,
                    draws,
                    retain_tokens=retain_tokens,
                )
                runtime.assert_invariants()
                for row in rows:
                    stream.write(json.dumps(row) + "\n")
                print(split, seed, len(rows), draws, flush=True)
                seed += len(rows) * draws
