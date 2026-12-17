from ...common.eos_collection import partition
from ..protocol import FEATURE, protocol
from .collection import collect_samples

__all__ = ["collect_samples", "collection_spec", "fit"]


def collection_spec(cfg, params, index):
    f = cfg["workflow"]
    if (
        params["feature"] != FEATURE
        or f["reasoning_sampling"]["ignore_eos"]
        or f["answer_sampling"]["temperature"] != 0
        or f["answer_budget"]["mode"] != "guaranteed"
        or params["hard_cap"] < params["interval"] * 3
    ):
        raise ValueError("incompatible feature, grid or sampling protocol")
    return dict(
        representation="last_hidden_state",
        samples_per_question=params["samples_per_question"],
        partition=partition(index),
        forecast_protocol=protocol(cfg),
        answer_cap=f["answer_budget"]["max_tokens"],
        seed_stride=cfg["batch_size"],
    )


def fit(target, records, meta, cfg, params, model_dir, index, features):
    from .encoder import PromptEncoder
    from .trainer import fit_hidden

    if meta["seed"] != params["seed"]:
        raise ValueError("GreedyGain collection seed changed")
    offset = meta["seed"]
    stride = meta["seed_stride"]
    for rows in records.values():
        for start in range(0, len(rows), stride):
            batch = rows[start : start + stride]
            for i, row in enumerate(batch):
                for j, draw in enumerate(row["draws"]):
                    if draw["seed"] != offset + i + j * len(batch):
                        raise ValueError("GreedyGain draw seed mismatch")
            offset += len(batch) * meta["samples_per_question"]
    meta["fit"] = params
    encoder = PromptEncoder(model_dir, meta["model_sha256"])
    return fit_hidden(target, records, meta, encoder, cfg["batch_size"], features)
