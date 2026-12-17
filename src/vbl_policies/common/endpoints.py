"""Validate the paired observations before collapsing the draw dimension."""

import torch


def outcomes(rows, meta):
    cap, interval = meta["hard_cap"], meta["interval"]
    size = cap // interval + 1
    seeds = set()
    for row in rows:
        if len(row["draws"]) != meta["samples_per_question"]:
            raise ValueError("incomplete draw group")
        for d in row["draws"]:
            if d["seed"] in seeds:
                raise ValueError("duplicate draw seed")
            seeds.add(d["seed"])
            n = d["length"]
            if type(d["eos"]) is not bool or not (0 < n <= cap and (d["eos"] or n == cap)):
                raise ValueError("invalid reasoning length")
            if any(len(d[k]) != size for k in ("success", "answer_tokens", "sources")):
                raise ValueError("incomplete endpoint group")
            for y, cost, source in zip(d["success"], d["answer_tokens"], d["sources"], strict=True):
                if (
                    y not in (0, 1)
                    or not 0 <= cost <= meta["answer_cap"]
                    or source not in ("natural", "forced", "unanswered")
                    or (source == "unanswered" and y)
                    or (source == "natural" and cost)
                ):
                    raise ValueError("invalid endpoint observation")
            for key in ("success", "answer_tokens", "sources"):
                if (
                    d[key][0] != row["draws"][0][key][0]
                    or len(set(d[key][(n + interval - 1) // interval :])) != 1
                ):
                    raise ValueError("inconsistent identical prefixes")
    return torch.tensor([[d["success"] for d in row["draws"]] for row in rows], dtype=torch.float32)
