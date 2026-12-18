"""Inspect Decision or Trace archives from a v03 matrix."""

import argparse
import json
from collections import Counter
from pathlib import Path

from vbl_experiments.manifest import read, write


def grant_competition(events, quantum, cap):
    """Count plans where changing candidate order could change grant amounts."""
    decisions = {}
    plans = []
    with events.open("rb") as lines:
        for line in lines:
            if b'"decision"' not in line and b'"plan_applied"' not in line:
                continue
            record = json.loads(line)
            if record["type"] == "decision" and record["result"]["status"] == "applied":
                decisions[record["plan_id"]] = record["diagnostics"]
            if record.get("kind") == "plan_applied":
                plans.append(record["payload"])
    issued: Counter[str] = Counter()
    counts = Counter(plans=len(plans), batches=1, competitive=0, ranked=0, fallback=0, slot_limit=0)
    for plan in plans:
        info = decisions[plan["plan_id"]]
        order = info["ranking"]
        needs = [min(quantum, cap - issued[q]) for q in order]
        # Only open requests with their previous grants exhausted can be candidates.
        if info["candidates"] != len(order) or min(needs) <= 0:
            raise ValueError("invalid GreedyFinish candidate set")
        few_slots = info["slots"] < len(order)
        if len(order) > 1 and (few_slots or info["free"] < sum(needs)):
            counts["competitive"] += 1
            counts["slot_limit"] += int(few_slots)
            counts["fallback" if info["fallback"] else "ranked"] += 1
        expected = []
        free = info["free"]
        for q, need in zip(order[: info["slots"]], needs, strict=False):
            if not free:
                break
            amount = min(free, need)
            expected.append(dict(kind="Grant", query_id=q, amount=amount))
            issued[q] += amount
            free -= amount
        if expected != plan["operations"]:
            raise ValueError("recorded grants do not match candidate order")
    if not plans or len(plans) != len(decisions):
        raise ValueError("incomplete grant trace")
    counts["batches_with_ranking"] = int(counts["ranked"] > 0)
    return counts


def summarize_schedule(root):
    manifest = read(root / "manifest.json")
    cfg = manifest["setting"]
    if cfg.get("record_level") == "basic":
        raise ValueError("rerun with --record-level decision or trace for scheduling diagnostics")
    method = "greedy_finish"
    quantum = manifest["methods"][method]["options"]["quantum"]
    cap = cfg["workflow"]["reasoning_hard_cap"]
    output = {}
    for rate in cfg["reasoning_budgets_per_query"]:
        counts: Counter[str] = Counter()
        for seed in cfg["seeds"]:
            cell = root / manifest["layout"] / method / f"budget-{rate}" / f"seed-{seed}"
            files = list(cell.glob("events/*-reasoning/events.jsonl"))
            if len(files) != len(read(cell / "workflow_summary.json")["batches"]):
                raise ValueError("incomplete scheduling traces")
            for file in files:
                counts.update(grant_competition(file, quantum, cap))
        output[str(rate)] = dict(counts)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, summarize_schedule(args.run))
