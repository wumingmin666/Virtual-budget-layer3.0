from vbl.models import LAST_HIDDEN

from ..protocol import protocol

__all__ = ["protocol", "fit_prepared", "preparation_spec", "prepare"]


def preparation_spec(cfg, params):
    if params["feature"] != LAST_HIDDEN or cfg["workflow"]["reasoning_sampling"]["ignore_eos"]:
        raise ValueError("LiveFinish requires last hidden states and natural EOS")
    return dict(
        representation=LAST_HIDDEN,
        trajectory_format="prefix_tokens_v1",
        forecast_protocol=protocol(cfg),
    )


def prepare(view, context, params):
    from ...common.prefix_states import private_prefixes
    from ...common.training_rows import token_rows, training_groups

    groups = training_groups(list(token_rows(view)), context.meta)
    return private_prefixes(groups, context)


def fit_prepared(target, prepared, meta, params):
    from .trainer import train

    meta["fit"] = params
    return train(target, prepared, meta)
