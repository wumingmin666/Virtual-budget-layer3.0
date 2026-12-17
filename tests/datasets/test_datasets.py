import json
import subprocess
import sys
from pathlib import Path

import pytest

from vbl_datasets import GSM8KAdapter, JsonlAdapter

DATA = Path(__file__).parents[2] / "examples" / "data"


def test_dataset_switch():
    batches = [
        next(d.iter_batches(2))
        for d in (
            GSM8KAdapter(DATA / "gsm8k_sample.jsonl"),
            JsonlAdapter(DATA / "custom_sample.jsonl"),
        )
    ]
    assert [t.inputs for t in batches[0].inputs] == [t.inputs for t in batches[1].inputs]
    assert [[r.answer for r in b.references] for b in batches] == [["56", "120"]] * 2


def test_stream_and_labels(tmp_path):
    path = tmp_path / "raw.jsonl"
    path.write_text('{"question":"q","answer":"secret #### 0"}\n' * 5)
    batches = list(GSM8KAdapter(path).iter_batches(2))
    assert [len(b.inputs) for b in batches] == [2, 2, 1]
    assert batches[0].references[0].answer == "0"
    assert batches[2].inputs[0].sample_id == "line-5"
    path.write_text('{"question":"q"}\n')
    sample = next(iter(GSM8KAdapter(path)))
    assert sample.reference is None and sample.task_input == batches[0].inputs[0]
    with pytest.raises(TypeError):
        sample.task_input.inputs["question"] = "other"


@pytest.mark.parametrize("bad", ["{", '{"id":"b"}', '{"id":"a","problem":"q"}'])
def test_malformed_or_duplicate_across_batches(tmp_path, bad):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(dict(id="a", problem="ask", solution=0)) + "\n" + bad)
    batches = JsonlAdapter(path).iter_batches(1)
    assert next(batches).references[0].answer == "0"
    with pytest.raises(ValueError, match="data.jsonl:2"):
        next(batches)


def test_mapping(tmp_path):
    path = tmp_path / "rows"
    path.write_text('{"k":1,"q":"Ask","a":3.125}')
    item = next(
        iter(JsonlAdapter(path, id_field="k", input_fields={"question": "q"}, answer_field="a"))
    )
    assert item.task_input.inputs == {"question": "Ask"} and item.reference.answer == "3.125"
    with pytest.raises(ValueError):
        JsonlAdapter(path, input_fields={"question": "solution"})


def test_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys,vbl\n"
            "upper = {'vbl_tasks','vbl_workflows','vbl_evaluation','vbl_datasets'}\n"
            "assert not upper & sys.modules.keys()\nimport vbl_datasets\n"
            "assert not {'transformers','torch','vllm'} & sys.modules.keys()",
        ],
        check=True,
    )
