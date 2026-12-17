"""LiveCorrect owns its trajectories, labels, forecast protocol and selected weights."""

from vbl.models import LAST_HIDDEN

from ...common.eos_collection import partition
from ..protocol import protocol
from .collection import collect_samples

__all__ = ["collect_samples", "collection_spec", "fit"]


def collection_spec(cfg, params, index):
    if params["feature"] != LAST_HIDDEN or cfg["workflow"]["reasoning_sampling"]["ignore_eos"]:
        raise ValueError("LiveCorrect requires last hidden states and natural EOS")
    return dict(
        representation=LAST_HIDDEN,
        trajectory_format="natural_answer_tokens_v1",
        samples_per_question=params["samples_per_question"],
        partition=partition(index),
        forecast_protocol=protocol(cfg),
    )


def fit(target, records, meta, cfg, params, model_dir, index, features):
    from .features import extract
    from .trainer import train

    meta["fit"] = params
    data = extract(records, meta, model_dir, features, cfg["batch_size"])
    return train(target, data, meta)
