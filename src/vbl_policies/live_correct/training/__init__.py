from vbl.models import LAST_HIDDEN

from ..protocol import protocol

__all__ = ["protocol", "fit_prepared", "preparation_spec", "prepare"]


def preparation_spec(cfg, params):
    if params["feature"] != LAST_HIDDEN or cfg["workflow"]["reasoning_sampling"]["ignore_eos"]:
        raise ValueError("LiveCorrect requires last hidden states and natural EOS")
    return dict(
        representation=LAST_HIDDEN,
        trajectory_format="natural_answer_tokens_v1",
        forecast_protocol=protocol(cfg),
    )


def natural_labels(rows, answers):
    results = []
    for row in rows:
        sid = row["sample_id"]
        labels = []
        for draw in row["draws"]:
            answer = answers.natural(sid, draw["tokens"]) if draw["eos"] else None
            labels.append(
                dict(
                    seed=draw["seed"],
                    natural_valid=answer.valid if answer else None,
                    natural_correct=answers.correct(sid, answer)
                    if answer and answer.valid
                    else None,
                    resolution_status=answer.status if answer else "censored",
                )
            )
        results.append(labels)
    return results


def label_rows(rows, context):
    meta = context.meta
    key = dict(
        schema="natural_eos_v1",
        selection=meta["partition"]["selection"],
        protocol=meta["forecast_protocol"],
        references=[meta["dataset_sha256"], meta["validation_sha256"]],
    )
    for batch, labels in context.batches(
        "derived", key, rows, lambda b: natural_labels(b, context.answers)
    ):
        for row, values in zip(batch, labels, strict=True):
            for draw, value in zip(row["draws"], values, strict=True):
                if value["seed"] != draw["seed"]:
                    raise ValueError("misaligned natural labels")
                draw.update(value)


def prepare(view, context, params):
    from ...common.prefix_states import private_prefixes
    from ...common.training_rows import token_rows, training_groups
    from .labels import annotate

    rows = list(token_rows(view))
    groups = training_groups(rows, context.meta)
    label_rows(rows, context)
    data = private_prefixes(groups, context)
    return {k: annotate(v, groups[k], params["interval"]) for k, v in data.items()}


def fit_prepared(target, prepared, meta, params):
    from .trainer import train

    meta["fit"] = params
    return train(target, prepared, meta)
