"""Extract only the training and selection prefixes in this method's feature directory."""

from ...common.prefix_states import extract_groups, split_rows
from .labels import annotate


def extract(records, meta, model_dir, folder, batch_size):
    groups = split_rows(records, meta)
    data = extract_groups(groups, meta, model_dir, folder, batch_size)
    return {k: annotate(v, groups[k], meta["interval"]) for k, v in data.items()}
