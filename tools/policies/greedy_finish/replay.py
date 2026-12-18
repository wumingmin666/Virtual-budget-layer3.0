"""Replay held-out EOS times with the real policies and a token-counting FakeBackend."""

from __future__ import annotations

import argparse
from pathlib import Path

from vbl import PoolSpec, QuerySpec, Reason, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import Policy, Runner, RunState
from vbl_experiments.manifest import digest, read, write
from vbl_policies import FixedPolicy, RoundRobinPolicy
from vbl_policies.greedy_finish import GreedyFinishPolicy
from vbl_policies.greedy_finish.predictor.checkpoint import load_head
from vbl_policies.greedy_finish.predictor.model import forecast


def rollout(rows, draw, rate, cap, policy):
    with VBLRuntime(FakeBackend(capacity=len(rows))) as rt:
        rt.create_pool(PoolSpec("p", rate * len(rows)))
        for row in rows:
            sample = row["draws"][draw]
            # Reaching the cap without an EOS must never become an artificial EOS.
            length = sample["length"] if sample["eos"] else cap + 1
            rt.add_query(QuerySpec(row["sample_id"], "p", cap), FakeRequest(length))
        with Runner(rt, "p", policy) as runner:
            if runner.run() is RunState.WAITING_FOR_CONTROL:
                raise RuntimeError("replay stalled")
        rt.assert_invariants()
        completed = sum(rt.result(row["sample_id"]).reason is Reason.EOS for row in rows)
        return completed, rt.snapshot("p").consumed


def shared_rows(folder, meta, source=None, config=None, *, include_train=False):
    from tools.policies.shared_replay import verified_source
    from vbl_policies.common.initial_data import lengths
    from vbl_policies.greedy_finish.training.prepare import prompt_features

    context, reader, prompts = verified_source(folder, source, "greedy_finish", config=config)
    data = {
        split: list(
            lengths(
                reader.rows(
                    split, meta["samples_per_question"], meta["hard_cap"], prompts=prompts[split]
                )
            )
        )
        for split in (("train", "validation") if include_train else ("validation",))
    }
    held = set(meta["partition"]["replay"])
    rows = [r for r in data["validation"] if r["sample_id"] in held]
    if not rows or len(rows) != len(held):
        raise ValueError("missing replay questions")
    x, _ = prompt_features(rows, context)
    return data, rows, x


def inputs(folder, source=None, config=None):
    checkpoint = read(folder / "predictor.json")
    meta = checkpoint["metadata"]
    report = read(folder / "selection.json")
    if report["selected"]["mlp"] != checkpoint["model"]:
        raise ValueError("checkpoint and selection disagree")
    _, rows, features = shared_rows(folder, meta, source, config)
    ids = [r["sample_id"] for r in rows]
    curves = {"prior": dict.fromkeys(ids, tuple(report["prior"]))}
    for name, spec in report["selected"].items():
        network = load_head(folder, spec, meta["hard_cap"] // meta["interval"] + 1)
        curves[name] = dict(zip(ids, map(tuple, forecast(network, features).tolist()), strict=True))
    return meta, rows, curves


def replay(folder, rates, quanta, batch_size, capacity, source=None, config=None):
    meta, rows, curves = inputs(folder, source, config)
    cap, draws = meta["hard_cap"], meta["samples_per_question"]
    if min(batch_size, capacity, *quanta, *rates) < 1 or max(rates) > cap:
        raise ValueError("invalid replay settings")
    results = []
    for rate in rates:
        for quantum in quanta:
            for name in ("fixed", "round_robin", *curves):
                if name == "fixed" and quantum != quanta[0]:
                    continue
                counts = []
                for draw in range(draws):
                    hits = tokens = 0
                    for start in range(0, len(rows), batch_size):
                        batch = rows[start : start + batch_size]
                        policy: Policy
                        if name == "fixed":
                            policy = FixedPolicy()
                        elif name == "round_robin":
                            policy = RoundRobinPolicy(quantum, capacity)
                        else:
                            policy = GreedyFinishPolicy(
                                {r["sample_id"]: curves[name][r["sample_id"]] for r in batch},
                                interval=meta["interval"],
                                quantum=quantum,
                                capacity=capacity,
                            )
                        n, cost = rollout(batch, draw, rate, cap, policy)
                        hits += n
                        tokens += cost
                    counts.append(dict(natural_eos=hits, tokens=tokens))
                total = sum(c["natural_eos"] for c in counts)
                used = sum(c["tokens"] for c in counts)
                results.append(
                    dict(
                        method=name,
                        rate=rate,
                        quantum=None if name == "fixed" else quantum,
                        natural_eos=total,
                        tokens=used,
                        eos_per_1k_tokens=1000 * total / used,
                        per_draw=counts,
                    )
                )
                print(name, rate, quantum, total, used, flush=True)
    return dict(
        checkpoint=digest(folder / "predictor.json"),
        questions=len(rows),
        draws=draws,
        capacity=capacity,
        batch_size=batch_size,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rates", nargs="+", type=int, default=[128, 192])
    parser.add_argument("--quanta", nargs="+", type=int, default=[16])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--capacity", type=int, default=32)
    args = parser.parse_args()
    result = replay(
        args.predictor,
        args.rates,
        args.quanta,
        args.batch_size,
        args.capacity,
        args.source,
        args.config,
    )
    write(args.output, result)
