from ...common.hidden_cache import cached_features as cache
from ..protocol import FEATURE


def cached_features(folder, rows, meta, encoder, batch_size):
    return cache(folder, rows, meta, encoder, batch_size, FEATURE)
