from functools import partial

from ..protocol import FEATURE, protocol
from .collection import check, partition


def collection_spec(cfg, params, index):
    if params["feature"] != FEATURE or cfg["workflow"]["reasoning_sampling"]["ignore_eos"]:
        raise ValueError("incompatible training features or sampling")
    return dict(
        representation="last_hidden_state",
        samples_per_question=params["samples_per_question"],
        partition=partition(index),
        forecast_protocol=protocol(cfg),
    )


def length_checker(meta):
    return partial(check, draws=meta["samples_per_question"], cap=meta["hard_cap"])


def fit(target, records, meta, cfg, params, model_dir, index, features):
    from .encoder import PromptEncoder
    from .trainer import fit_hidden

    if (
        meta["forecast_protocol"] != protocol(cfg)
        or meta["partition"] != partition(index)
        or params["feature"] != FEATURE
        or meta["samples_per_question"] != params["samples_per_question"]
    ):
        raise ValueError("KnapsackFinish protocol, split or feature mismatch")
    meta["fit"] = params
    encoder = PromptEncoder(model_dir, meta["model_sha256"])
    return fit_hidden(target, records, meta, encoder, cfg["batch_size"], features)
