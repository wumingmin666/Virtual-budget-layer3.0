import subprocess
import sys
from types import SimpleNamespace

import pytest

from examples.generation import build_requests, load_samples
from vbl.models import GenerationRequest, StructuredOutputConstraint, resolve_context_window
from vbl.models.adapter import render_prompt


def test_dependency_direction():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import vbl,vbl.control,sys\n"
            "assert not {'vbl_policies','transformers','torch','numpy','vllm'}&sys.modules.keys()",
        ],
        check=True,
    )


def test_no_reference_in_generation(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text('{"id":"x","problem":"Solve","solution":"secret"}\n')
    samples = load_samples("custom", path)
    adapter = SimpleNamespace(render=lambda q: q)
    assert build_requests(adapter, samples) == {"x": GenerationRequest("Solve")}
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_samples("custom", path)


def test_context_and_prompt_contract():
    config = SimpleNamespace(max_position_embeddings=8192)
    tokenizer = SimpleNamespace(model_max_length=2048)
    window = resolve_context_window(config, tokenizer)
    assert window.effective_limit == 2048
    window.require_capacity(1024, 1024)
    with pytest.raises(ValueError):
        window.require_capacity(1025, 1024)
    with pytest.raises(ValueError):
        resolve_context_window(config, tokenizer, 4096)
    assert (
        render_prompt(tokenizer, "literal", use_chat_template=False, policy="preformatted")
        == "literal"
    )
    with pytest.raises(ValueError, match="chat template"):
        render_prompt(tokenizer, "question", use_chat_template=True, policy="native_default")


@pytest.mark.parametrize(
    "bad",
    [
        {},
        dict(prompt=""),
        dict(prompt="q", prompt_token_ids=(4,)),
        dict(prompt_token_ids=()),
        dict(prompt_token_ids=(True,)),
        dict(prompt_token_ids=(-1,)),
        dict(prompt="q", top_p=0),
        dict(prompt="q", temperature=-1),
    ],
)
def test_invalid_model_input(bad):
    with pytest.raises(ValueError):
        GenerationRequest(**bad)


def test_request_uses_immutable_exact_ids():
    ids = [1, 3]
    constraint = StructuredOutputConstraint("choice", ("A", "B"))
    request = GenerationRequest(prompt_token_ids=ids, output_constraint=constraint)
    ids.append(4)
    assert request.prompt_token_ids == (1, 3)
    assert StructuredOutputConstraint.from_dict(constraint.to_dict()) == constraint
