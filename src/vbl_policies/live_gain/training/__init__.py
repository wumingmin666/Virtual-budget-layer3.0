"""Private trajectory, observation and final-answer protocol for LiveGain."""

from vbl.models import LAST_HIDDEN

from ...common.eos_collection import partition
from ..protocol import protocol
from .collection import collect_samples

__all__ = ["collect_samples", "collection_spec", "fit"]


def collection_spec(cfg, params, index):
    flow = cfg["workflow"]
    if (
        params["feature"] != LAST_HIDDEN
        or flow["reasoning_sampling"]["ignore_eos"]
        or flow["answer_sampling"]["temperature"] != 0
        or flow["answer_budget"]["mode"] != "guaranteed"
        or not flow.get("finalize_on_policy_finish")
    ):
        raise ValueError("LiveGain needs natural EOS and guaranteed greedy answers on policy stop")
    return dict(
        representation=LAST_HIDDEN,
        trajectory_format="prefix_endpoints_v1",
        samples_per_question=params["samples_per_question"],
        partition=partition(index),
        forecast_protocol=protocol(cfg),
        answer_cap=flow["answer_budget"]["max_tokens"],
    )


def fit(target, records, meta, cfg, params, model_dir, index, features):
    from ...common.prefix_states import extract_groups, split_rows
    from .labels import annotate
    from .trainer import train

    if meta["seed"] != params["seed"]:
        raise ValueError("LiveGain collection seed changed")
    meta["fit"] = params
    groups = split_rows(records, meta)
    prefixes = extract_groups(groups, meta, model_dir, features, cfg["batch_size"])
    data = {k: annotate(v, groups[k], meta) for k, v in prefixes.items()}
    return train(target, data, meta)
