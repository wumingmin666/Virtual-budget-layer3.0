"""GreedyFinish uses only prompt positions and censored lengths from shared draws."""

from ...common.initial_data import finish_data, initial_states
from ..protocol import FEATURE, protocol


def preparation_spec(cfg, params):
    if params["feature"] != FEATURE or cfg["workflow"]["reasoning_sampling"]["ignore_eos"]:
        raise ValueError("GreedyFinish needs post-norm prompt features and natural EOS")
    return dict(representation="last_hidden_state", forecast_protocol=protocol(cfg))


def prompt_features(rows, context):
    from ...common.hidden import PromptEncoder

    return initial_states(rows, context, PromptEncoder, FEATURE)


def prepare(view, context, params):
    from ...common.hidden import PromptEncoder
    from .labels import targets

    return finish_data(view, context, params, PromptEncoder, FEATURE, targets)


def fit_prepared(target, prepared, meta, params):
    from .trainer import fit_tensors

    meta["fit"] = params
    x, y, cache = prepared
    return fit_tensors(target, x, y, cache, meta)
