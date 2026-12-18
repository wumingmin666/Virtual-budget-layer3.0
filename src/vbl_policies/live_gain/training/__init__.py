from vbl.models import LAST_HIDDEN

from ..protocol import protocol

__all__ = ["protocol", "fit_prepared", "preparation_spec", "prepare"]


def preparation_spec(cfg, params):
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
        forecast_protocol=protocol(cfg),
        answer_cap=flow["answer_budget"]["max_tokens"],
    )


def prepare(view, context, params):
    from ...common.answer_data import label_endpoints
    from ...common.prefix_states import private_prefixes
    from ...common.training_rows import token_rows, training_groups
    from .labels import annotate

    rows = list(token_rows(view))
    groups = training_groups(rows, context.meta)
    label_endpoints(rows, context)
    data = private_prefixes(groups, context)
    return {k: annotate(v, groups[k], context.meta) for k, v in data.items()}


def fit_prepared(target, prepared, meta, params):
    from .trainer import train

    meta["fit"] = params
    return train(target, prepared, meta)
