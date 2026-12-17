"""Export applied LiveFinish rounds from one scored Decision or Trace cell to JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def rounds(cell: Path):
    config = json.loads((cell / "run_config.json").read_text())
    if config["workflow"]["method_id"] != "live_finish":
        raise ValueError("expected a LiveFinish cell")
    quantum = config["metadata"]["method"]["options"]["quantum"]
    scores = {
        r["key"]["sample_id"]: r["correct"] for r in read_rows(cell / "evaluation/scores.jsonl")
    }
    batches: dict[str, dict] = {}
    for row in read_rows(cell / "predictions.jsonl"):
        batches.setdefault(row["batch_id"], {})[row["reasoning"]["query_id"]] = row
    for batch in json.loads((cell / "workflow_summary.json").read_text())["batches"]:
        rows = batches[batch["batch_id"]]
        path = cell / "events" / batch["reasoning_pool"] / "events.jsonl"
        if not path.exists():
            raise ValueError("requires --record-level decision or trace")
        plans = {}
        decisions = []
        for e in read_rows(path):
            if e.get("kind") == "plan_applied":
                p = e["payload"]
                plans[p["plan_id"]] = {
                    op["query_id"]: op["amount"] for op in p["operations"] if op["kind"] == "Grant"
                }
            elif e["type"] == "decision" and e["result"]["status"] == "applied":
                decisions.append(e)
        if set(plans) != {d["plan_id"] for d in decisions}:
            raise ValueError("incomplete plan archive")
        consumed = dict.fromkeys(rows, 0)
        free = batch["reasoning_budget"]
        for number, d in enumerate(decisions, 1):
            info = d["diagnostics"]
            grants = plans[d["plan_id"]]
            if (
                free != info["free"]
                or grants != info["grants"]
                or sum(info["planned"].values()) > free
                or len(grants) > info["slots"]
            ):
                raise ValueError("planning or grant mismatch")
            queries = {}
            for qid, planned in info["planned"].items():
                row = rows[qid]
                sid = row["key"]["sample_id"]
                r = row["reasoning"]
                age = consumed[qid]
                pos = info["positions"].get(qid)
                if d["expected_consumed"][qid] != age or (
                    pos is not None and pos != len(r["input_ids"]) + age - 1
                ):
                    raise ValueError("committed position mismatch")
                grant = grants.get(qid, 0)
                if (
                    planned > min(info["free"], r["hard_cap"] - age)
                    or planned % info["interval"]
                    or grant > min(quantum, planned)
                ):
                    raise ValueError("infeasible grant or horizon")
                # A round ends only after all grants are spent or their requests terminate.
                spent = min(grant, len(r["token_ids"]) - age)
                consumed[qid] += spent
                free -= spent
                queries[sid] = dict(
                    age=age,
                    position=pos,
                    updated=qid in info["updated"],
                    curve=info["curves"].get(qid),
                    planned=planned,
                    grant=grant,
                    spent=spent,
                    recycled=grant - spent,
                    eos=bool(
                        grant
                        and consumed[qid] == len(r["token_ids"])
                        and r["reason"] == "natural_eos"
                    ),
                )
            yield dict(
                batch=batch["batch_id"],
                round=number,
                free=info["free"],
                after=free,
                interval=info["interval"],
                updated=info["prediction_rows"],
                stop=info.get("stop"),
                queries=queries,
            )
        if free != batch["unused_reasoning_budget"] or any(
            n != len(rows[k]["reasoning"]["token_ids"]) for k, n in consumed.items()
        ):
            raise ValueError("rounds do not reconcile with final outputs")
        for row in rows.values():
            sid = row["key"]["sample_id"]
            answer = row["finalization"]
            yield dict(
                batch=batch["batch_id"],
                sample_id=sid,
                reason=row["reasoning"]["reason"],
                forced=answer is not None,
                answer_tokens=len(answer["token_ids"]) if answer else 0,
                correct=scores[sid],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", type=Path)
    for record in rounds(parser.parse_args().cell):
        print(json.dumps(record, ensure_ascii=False))
