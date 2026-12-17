"""Record first EOS length or censoring without reference answers."""

from __future__ import annotations

import json
from pathlib import Path

from vbl import Reason
from vbl_policies import run_fixed
from vbl_workflows import Sampling
from vbl_workflows.model_io import ModelIO


def partition(index):
    ids = index["validation"]["ids"]
    if len(ids) < 2:
        raise ValueError("need separate selection and replay questions")
    split = max(1, len(ids) * 4 // 7)
    return {"selection": ids[:split], "replay": ids[split:]}


def collect_lengths(
    runtime,
    adapter,
    task,
    cfg,
    sets,
    folder: Path,
    seed,
    draws,
    *,
    interval=None,
    retain_tokens=False,
):
    """Group draws by question. Only prefix-based training needs the generated IDs."""
    cap = cfg["workflow"]["reasoning_hard_cap"]
    sampling = cfg["workflow"]["reasoning_sampling"]
    io = ModelIO(adapter, (), None)
    for split, batches in sets.items():
        with (folder / f"{split}.jsonl").open("x") as file:
            for i, batch in enumerate(batches):
                prompts = {t.sample_id: io.render(task.build_prompt(t))[0] for t in batch.inputs}
                outcomes: dict[str, list[dict]] = {sid: [] for sid in prompts}
                for _ in range(draws):
                    requests = {
                        sid: Sampling(**sampling, seed=seed + j).request(ids)
                        for j, (sid, ids) in enumerate(prompts.items())
                    }
                    batch_result = run_fixed(
                        runtime, requests, total_budget=len(prompts) * cap, hard_cap=cap
                    )
                    for sid, r in batch_result.queries.items():
                        eos = r.reason is Reason.EOS
                        length = len(r.token_ids)
                        if not 0 < length <= cap or (
                            not eos
                            and (
                                length != cap
                                or r.reason
                                not in (Reason.HARD_CAP, Reason.BUDGET, Reason.POOL_BUDGET)
                            )
                        ):
                            raise RuntimeError(f"invalid completion for {sid}: {r.reason}")
                        outcome: dict[str, object] = dict(
                            seed=requests[sid].seed, length=length, eos=eos
                        )
                        if retain_tokens:
                            outcome["tokens"] = list(r.token_ids)
                        outcomes[sid].append(outcome)
                    seed += len(requests)
                    runtime.assert_invariants()
                for sid, ids in prompts.items():
                    record = dict(sample_id=sid, prompt=ids, draws=outcomes[sid])
                    file.write(json.dumps(record) + "\n")
                file.flush()
                print(
                    cfg.get("policy", "collection"),
                    split,
                    i + 1,
                    len(batches),
                    "draws",
                    draws,
                    flush=True,
                )


def check(rows, prompts, offset, *, draws, cap):
    if len(rows) != len(prompts):
        raise ValueError("wrong shard length")
    seeds = set()
    for j, (row, (sid, ids)) in enumerate(zip(rows, prompts, strict=True)):
        if row["sample_id"] != sid or row["prompt"] != ids or len(row["draws"]) != draws:
            raise ValueError("question mismatch")
        for draw, outcome in enumerate(row["draws"]):
            expected = offset + draw * len(rows) + j
            if outcome["seed"] != expected or expected in seeds:
                raise ValueError("sampling seed mismatch")
            seeds.add(expected)
            if type(outcome["eos"]) is not bool or not (
                0 < outcome["length"] <= cap and (outcome["eos"] or outcome["length"] == cap)
            ):
                raise ValueError("invalid EOS observation")
