"""Stateless helpers. Only the calling method can access its own caches."""

from .feature_identity import verified_feature


def lengths(rows):
    # Discard generated IDs immediately, including on long raw trajectory streams.
    for r in rows:
        yield dict(
            sample_id=r["sample_id"],
            prompt=r["prompt"]["token_ids"],
            draws=[{k: d[k] for k in ("length", "eos", "seed")} for d in r["draws"]],
        )


def initial_states(rows, context, encoder_type, feature):
    import torch

    meta = context.meta
    prompts = [(r["sample_id"], r["prompt"]) for r in rows]
    meta["feature_sequences"] = len(prompts)

    spec = verified_feature(meta)
    if spec.name != feature:
        raise ValueError("unexpected prompt feature")
    feature_key = dict(feature=spec.identity(), model=meta["model_sha256"], prompts=prompts)

    def validate(x):
        if (
            x.shape != (len(prompts), spec.width)
            or x.dtype != torch.bfloat16
            or not torch.isfinite(x).all()
        ):
            raise ValueError("invalid prompt hidden states")
        return x

    def encode():
        meta["forward_sequences"] = len(prompts)
        encoder = encoder_type(context.model_dir)
        size = context.batch_size
        ids = [p for _, p in prompts]
        return validate(torch.cat([encoder(ids[i : i + size]) for i in range(0, len(ids), size)]))

    states, path = context.tensor("features", "states", feature_key, encode)
    return validate(states), path


def finish_data(view, context, params, encoder_type, feature, targets):
    meta = context.meta
    rows = list(lengths(view))
    label_key = dict(
        schema="eos_bins_v1",
        interval=params["interval"],
        cap=meta["hard_cap"],
        count=meta["samples_per_question"],
        observations=[(r["sample_id"], r["draws"]) for r in rows],
    )
    x, cache = initial_states(rows, context, encoder_type, feature)
    y, _ = context.tensor(
        "derived",
        "labels",
        label_key,
        lambda: targets(rows, meta["hard_cap"], params["interval"], meta["samples_per_question"]),
    )
    if len(x) != len(y) or len(y) != len(rows):
        raise ValueError("inconsistent completion preparation")
    return x.float(), y, cache
