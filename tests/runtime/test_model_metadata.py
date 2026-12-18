import json
from types import SimpleNamespace

import pytest

from vbl.backends.transformers import kv_bytes_per_token
from vbl.errors import CapabilityError
from vbl.models import ModelMetadata, hidden_spec
from vbl_experiments.manifest import model_files

TOKENIZER = SimpleNamespace(model_max_length=8192, eos_token_id=9)


@pytest.mark.parametrize("key", ["hidden_size", "n_embd", "d_model"])
@pytest.mark.parametrize("nested", [False, True])
def test_decoder_metadata(key, nested):
    text = {
        key: 384,
        "vocab_size": 1024,
        "n_positions": 2048,
        "eos_token_id": [1, 2],
        "torch_dtype": "bfloat16",
        "model_type": "test_decoder",
    }
    cfg = {"text_config": text, "hidden_size": 999, "vocab_size": 99} if nested else text
    info = ModelMetadata.resolve(cfg, TOKENIZER)
    assert info.hidden_size == hidden_spec(cfg).width == 384 and info.vocab_size == 1024
    assert info.declared_dtype == "bfloat16" and info.model_type == "test_decoder"
    assert info.eos_token_ids == {1, 2} and info.context.effective_limit == 2048
    assert ModelMetadata.resolve(cfg, TOKENIZER, {"eos_token_id": 0}).eos_token_ids == {0}
    with pytest.raises(ValueError, match="exceeds"):
        ModelMetadata.resolve(cfg, TOKENIZER, max_model_len=2049)


def test_generation_can_work_without_hidden_features():
    config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(vocab_size=12))
    info = ModelMetadata.resolve(config, TOKENIZER)
    assert info.hidden_size is None and info.eos_token_ids == {9}
    with pytest.raises(CapabilityError, match="width"):
        hidden_spec(config)
    for cfg in (
        {},
        {"vocab_size": 0},
        {"vocab_size": 8},
        {"vocab_size": 15, "hidden_size": True},
        {"decoder": {}, "text_config": {}},
    ):
        with pytest.raises(ValueError):
            ModelMetadata.resolve(cfg, TOKENIZER)


@pytest.mark.parametrize(
    "name", ["ForSequenceClassification", "ForProcessRewardModel", "ForMaskedLM"]
)
def test_reject_non_generation_before_weights(tmp_path, name):
    cfg = {"architectures": ["Other" + name]}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(CapabilityError, match="causal"):
        model_files(tmp_path)
    with pytest.raises(CapabilityError, match="causal"):
        ModelMetadata.resolve(cfg, TOKENIZER)


def test_kv_layout_checks_and_explicit_head_dimension():
    config = dict(num_hidden_layers=4, num_key_value_heads=2, head_dim=16)
    assert kv_bytes_per_token(config, 2) == 512
    assert (
        kv_bytes_per_token(dict(config, head_dim=None, num_attention_heads=4, n_embd=64), 2) == 512
    )
    for invalid in (
        {},
        dict(config, kv_lora_rank=8),
        dict(config, layer_types=["linear_attention"]),
    ):
        with pytest.raises(CapabilityError, match="kv_capacity_tokens"):
            kv_bytes_per_token(invalid, 2)


def test_fingerprint_includes_tokenizer_templates_and_shards(tmp_path):
    import shutil

    a = tmp_path / "a"
    a.mkdir()
    (a / "config.json").write_text("{}")
    (a / "vocab.tiktoken").write_text("tokens")
    (a / "pytorch_model.bin.index.json").write_text('{"weight_map":{"a":"part.bin"}}')
    with pytest.raises(ValueError, match="shards"):
        model_files(a)
    (a / "part.bin").write_bytes(b"weights")
    (a / "chat_templates").mkdir()
    template = a / "chat_templates/default.jinja"
    template.write_text("v1")
    b = shutil.copytree(a, tmp_path / "b")
    assert model_files(a) == model_files(b)
    template.write_text("v2")
    assert model_files(a) != model_files(b)
    (a / "vocab.tiktoken").write_text("different")
    assert model_files(a)["vocab.tiktoken"] != model_files(b)["vocab.tiktoken"]


def test_render_prompt_chat_template_kwargs():
    from vbl.models import ModelAdapter, validate_chat_template_kwargs
    from vbl.models.adapter import render_prompt

    seen = []

    class FakeTokenizer:
        chat_template = "stub"

        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, enable_thinking=True
        ):
            seen.append((messages, tokenize, add_generation_prompt, enable_thinking))
            return "THINK" if enable_thinking else "NOTHINK"

    tok = FakeTokenizer()
    assert render_prompt(tok, "hi", use_chat_template=True, policy="native_default") == "THINK"
    assert (
        render_prompt(
            tok,
            "hi",
            use_chat_template=True,
            policy="native_default",
            chat_template_kwargs={"enable_thinking": False},
        )
        == "NOTHINK"
    )
    assert seen[-1][3] is False

    adapter = ModelAdapter.__new__(ModelAdapter)
    adapter.tokenizer = tok
    adapter.chat_template_kwargs = validate_chat_template_kwargs({"enable_thinking": False})
    assert adapter.render("hi") == "NOTHINK"

    with pytest.raises(ValueError, match="chat template rendering"):
        render_prompt(
            tok,
            "raw",
            use_chat_template=False,
            policy="preformatted",
            chat_template_kwargs={"enable_thinking": False},
        )
    for bad in (
        ["enable_thinking"],
        {"tokenize": True},
        {"add_generation_prompt": False},
        {"conversation": []},
        {"": True},
        {"enable_thinking": None},
        {"enable_thinking": [True]},
        {"temp": float("nan")},
    ):
        with pytest.raises(ValueError, match="chat_template_kwargs"):
            validate_chat_template_kwargs(bad)
