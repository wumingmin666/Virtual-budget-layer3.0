from ..protocol import FEATURE, protocol

__all__ = ["protocol", "fit_prepared", "preparation_spec", "prepare"]


def preparation_spec(cfg, params):
    f = cfg["workflow"]
    if (
        params["feature"] != FEATURE
        or f["reasoning_sampling"]["ignore_eos"]
        or f["answer_sampling"]["temperature"] != 0
        or f["answer_budget"]["mode"] != "guaranteed"
        or params["data"]["hard_cap"] < params["interval"] * 3
    ):
        raise ValueError("incompatible feature, grid or sampling protocol")
    return dict(
        representation="last_hidden_state",
        forecast_protocol=protocol(cfg),
        answer_cap=f["answer_budget"]["max_tokens"],
    )


def prepare(view, context, params):
    from ...common.answer_data import label_endpoints
    from ...common.hidden import PromptEncoder
    from ...common.initial_data import initial_states
    from ...common.training_rows import token_rows
    from .labels import outcomes

    rows = list(token_rows(view))
    label_endpoints(rows, context)
    observed = outcomes(rows, context.meta)
    x, cache = initial_states(rows, context, PromptEncoder, FEATURE)
    return x.float(), observed, cache


def fit_prepared(target, prepared, meta, params):
    from .trainer import fit_observed

    meta["fit"] = params
    x, observed, cache = prepared
    return fit_observed(target, x, observed, cache, meta, meta["train_count"])
