"""Model portability at extraction, private cache, and predictor boundaries."""

from importlib import import_module
from types import SimpleNamespace

import pytest

from vbl.models import FeatureSpec
from vbl_policies.common.feature_identity import verified_feature

INITIAL = ("greedy_finish", "knapsack_finish", "greedy_gain")
LIVE = {"live_finish": 16, "live_correct": 33, "live_gain": 17}


@pytest.mark.parametrize("method", [*INITIAL, *LIVE])
@pytest.mark.parametrize("width", [64, 768, 1536, 2048, 3584, 4096])
def test_head_input_is_decoder_width(method, width):
    torch = pytest.importorskip("torch")
    head = import_module(f"vbl_policies.{method}.predictor.model").head
    classes = LIVE.get(method, 17)
    network = head("mlp", width, classes, 8, 0.0) if method in INITIAL else head(width, 16, 8, 0.0)
    assert network(torch.zeros(2, width)).shape == (2, classes)


@pytest.mark.parametrize("change", [{"name": "other"}, {"width": 768}, {"dtype": "float16"}])
def test_private_feature_metadata_cannot_drift(change):
    record = FeatureSpec(256).identity()
    assert verified_feature(dict(feature_spec=record), 256) == FeatureSpec(256)
    with pytest.raises(ValueError, match="feature"):
        verified_feature(dict(feature_spec={**record, **change}), 256)


def test_rows_validate_decoder_and_position():
    torch = pytest.importorskip("torch")
    from vbl_policies.common.hidden import hidden_rows

    class Decoder:
        device = "cpu"
        config = {"text_config": {"n_embd": 3}}

        def __call__(self, input_ids, attention_mask, use_cache):
            return SimpleNamespace(last_hidden_state=input_ids[..., None].expand(-1, -1, 3).float())

    decoder = Decoder()
    sequences = [[0, 7], [8]]
    rows = hidden_rows(decoder, sequences, [(0, 1), (1, 0)])
    assert rows.dtype == torch.bfloat16 and rows.tolist() == [[7] * 3, [8] * 3]
    with pytest.raises(ValueError, match="position"):
        hidden_rows(decoder, sequences, [(1, 1)])
    decoder.config = {"d_model": 5}
    with pytest.raises(ValueError, match="dimensions"):
        hidden_rows(decoder, sequences, [(0, 1)])


def test_hidden_rows_microbatch_preserves_values_and_order(monkeypatch):
    torch = pytest.importorskip("torch")
    from vbl_policies.common.hidden import hidden_rows

    seen_shapes: list[tuple[int, int]] = []

    class Decoder:
        device = "cpu"
        config = {"text_config": {"n_embd": 3}}

        def __call__(self, input_ids, attention_mask, use_cache):
            seen_shapes.append(tuple(input_ids.shape))
            return SimpleNamespace(last_hidden_state=input_ids[..., None].expand(-1, -1, 3).float())

    decoder = Decoder()
    sequences = [[1, 2, 3, 4, 5], [10, 11], [20, 21, 22], [30, 31, 32, 33, 34, 35]]
    indices = [(3, 5), (0, 2), (1, 1), (3, 0), (2, 2), (0, 4)]

    monkeypatch.delenv("VBL_HIDDEN_MAX_TOKENS", raising=False)
    expected = hidden_rows(decoder, sequences, indices)
    assert len(seen_shapes) == 1

    seen_shapes.clear()
    monkeypatch.setenv("VBL_HIDDEN_MAX_TOKENS", "6")
    chunked = hidden_rows(decoder, sequences, indices)
    assert len(seen_shapes) >= 3
    assert all(b == 1 or b * seq_len <= 6 for b, seq_len in seen_shapes)
    assert torch.equal(chunked, expected)


@pytest.mark.parametrize("live", [False, True])
def test_feature_cache_is_private_to_model_and_width(tmp_path, monkeypatch, live):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from vbl_experiments.resources import roots
    from vbl_experiments.training.preparation import Preparation
    from vbl_policies.common import prefix_states
    from vbl_policies.common.initial_data import initial_states

    paths = roots({"artifact_root": tmp_path})
    rows = [
        dict(sample_id="q", prompt=[7, 0], draws=[dict(tokens=[3, 4], eos=True, length=2, seed=1)])
    ]
    calls = []

    def read(sha, width):
        meta = dict(
            model_sha256=sha,
            source_sha256="a" * 64,
            source_version="raw",
            method_id="live_finish" if live else "greedy_finish",
            dataset_id="d",
            model_id="m",
            smoke=True,
            caches={},
            feature_spec=FeatureSpec(width).identity(),
            hard_cap=2,
            interval=1,
            samples_per_question=1,
        )
        context = Preparation(paths, meta, tmp_path, 2)

        def load(_):
            calls.append(sha)
            return lambda prompts: torch.ones(len(prompts), width, dtype=torch.bfloat16)

        if live:
            monkeypatch.setattr(prefix_states, "load_backbone", load)
            monkeypatch.setattr(prefix_states, "boundaries", lambda enc, paths, step: enc([1, 2]))
            states = prefix_states.private_prefixes({"train": rows}, context)["train"].states
        else:
            states, _ = initial_states(rows, context, load, FeatureSpec(width).name)
        assert states.shape == (2 if live else 1, width)
        return meta["caches"]["features"]["id"]

    original = read("A", 4)
    assert read("A", 4) == original
    assert len({original, read("B", 4), read("A", 8)}) == 3
    assert calls == ["A", "B", "A"]


def test_predictor_without_feature_identity_requires_retraining():
    with pytest.raises(ValueError, match="retrain"):
        verified_feature({}, 1536)
