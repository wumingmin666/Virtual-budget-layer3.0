"""Build LiveFinish survival examples on its private training and selection draws."""

from ...common.prefix_states import Prefixes, boundaries, examples, extract_groups, split_rows

__all__ = ["Prefixes", "boundaries", "examples", "extract"]


def extract(records, meta, model_dir, folder, batch_size):
    return extract_groups(split_rows(records, meta), meta, model_dir, folder, batch_size)
