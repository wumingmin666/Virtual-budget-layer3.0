"""Per-owner answer probes. Never submit a reasoning request or read another head."""

from vbl_tasks import AnswerResolution


def probe_batch(rows, meta, run):
    cap, step = meta["hard_cap"], meta["interval"]
    zero = {}
    output: dict[str, list[dict]] = {r["sample_id"]: [] for r in rows}
    for i in range(meta["samples_per_question"]):
        previous = {}
        for row in rows:
            output[row["sample_id"]].append(
                dict(
                    seed=row["draws"][i]["seed"],
                    canonical=[],
                    sources=[],
                    answer_tokens=[],
                    requests=0,
                    spent_tokens=0,
                )
            )
        for b in range(0, cap + 1, step):
            active = {}
            for row in rows:
                sid = row["sample_id"]
                d = row["draws"][i]
                if (b == 0 and sid in zero) or b - step >= d["length"]:
                    continue
                active[sid] = (row["prompt"], d["tokens"][:b], d["eos"] and b >= d["length"])
            if active:
                values = run(active)
                if set(values) != set(active):
                    raise ValueError("missing answer observations")
                previous.update(values)
                if b == 0:
                    zero.update(values)
            for sid, draws in output.items():
                canonical, source, cost, forced = (zero if b == 0 else previous)[sid]
                draw = draws[-1]
                draw["canonical"].append(canonical)
                draw["sources"].append(source)
                draw["answer_tokens"].append(cost)
                if sid in active and forced:
                    draw["requests"] += 1
                    draw["spent_tokens"] += cost
    return list(output.values())


def merge(batch, values):
    for row, records in zip(batch, values, strict=True):
        for d, fields in zip(row["draws"], records, strict=True):
            if d["seed"] != fields["seed"]:
                raise ValueError("misaligned endpoint annotations")
            d.update(fields)


def score_batch(rows, answers):
    def score(sid, value):
        answer = AnswerResolution(value is not None, "offline", canonical=value)
        return int(answers.correct(sid, answer))

    return [
        [
            dict(seed=d["seed"], success=[score(r["sample_id"], v) for v in d["canonical"]])
            for d in r["draws"]
        ]
        for r in rows
    ]


def label_endpoints(rows, context):
    meta, cfg = context.meta, context.cfg
    key = dict(
        schema="prefix_answers_v1",
        interval=meta["interval"],
        task=cfg["task"],
        workflow={k: v for k, v in cfg["workflow"].items() if k != "reasoning_hard_cap"},
        model=meta["model_sha256"],
        output_protocol=cfg["model"].get("output_protocol", {"mode": "plain"}),
        backend=cfg["model"]["backend"],
    )
    with context.answers.finalizer() as run:

        def generate(batch):
            return probe_batch(batch, meta, run)

        for batch, values in context.batches("answers", key, rows, generate):
            merge(batch, values)
    key = dict(
        schema="paired_scores_v1",
        answers=meta["caches"]["answers"]["sha256"],
        evaluation=cfg["evaluation"],
        references=[meta["dataset_sha256"], meta["validation_sha256"]],
    )
    for batch, values in context.batches(
        "derived", key, rows, lambda b: score_batch(b, context.answers)
    ):
        merge(batch, values)
        for row in batch:
            for d in row["draws"]:
                del d["canonical"]
    meta["probe_cost"] = {
        k: sum(d[k] for r in rows for d in r["draws"]) for k in ("requests", "spent_tokens")
    }
