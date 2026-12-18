"""Project a verified view into the trajectory fields used by private training."""


def token_rows(view):
    for row in view:
        yield dict(
            sample_id=row["sample_id"],
            prompt=row["prompt"]["token_ids"],
            draws=[
                dict(seed=d["seed"], length=d["length"], eos=d["eos"], tokens=d["token_ids"])
                for d in row["draws"]
            ],
        )


def training_groups(rows, meta):
    n = meta["train_count"]
    if len(rows) != n + len(meta["partition"]["selection"]) or {
        r["sample_id"] for r in rows[n:]
    } != set(meta["partition"]["selection"]):
        raise ValueError("invalid training/selection view")
    return {"train": rows[:n], "selection": rows[n:]}
