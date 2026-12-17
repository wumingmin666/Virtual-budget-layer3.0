"""Store every original reasoning token alongside the paired endpoint outcomes."""

from functools import partial

from ...common.endpoint_collection import collect_samples as collect
from ...common.endpoint_collection import sample_batch as sample

collect_samples = partial(collect, retain_tokens=True)
sample_batch = partial(sample, retain_tokens=True)
