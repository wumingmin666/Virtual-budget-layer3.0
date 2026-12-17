import json
import sys
from types import SimpleNamespace

import pytest

from vbl_experiments import evaluate, runner
from vbl_experiments.config import resolve
from vbl_experiments.dataset import load_data
from vbl_experiments.manifest import DEFAULT, digest, model_files, read
from vbl_experiments.resources import child, existing, protect_output, roots
from vbl_experiments.training.storage import collect_shards


def test_resource_precedence_and_readonly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path.parent)
    monkeypatch.delenv("VBL_MODEL_ROOT", raising=False)
    assert roots(project=tmp_path)["model_root"] == tmp_path / "models"
    local = tmp_path / "configs/paths.local.json"
    local.parent.mkdir()
    local.write_text('{"model_root":"local"}')
    assert roots(project=tmp_path)["model_root"] == tmp_path / "local"
    monkeypatch.setenv("VBL_MODEL_ROOT", "env")
    assert roots(project=tmp_path)["model_root"] == tmp_path / "env"
    paths = roots({"model_root": "cli"}, project=tmp_path)
    assert paths["model_root"] == tmp_path / "cli"
    target = paths["model_root"] / "llm" / "example"
    target.mkdir(parents=True)
    with pytest.raises(ValueError, match="overlaps"):
        protect_output(target / "nested", paths)
    with pytest.raises(ValueError):
        child(target, "../bad")
    alias = paths["model_root"] / "llm" / "other"
    shared = tmp_path / "shared"
    shared.mkdir()
    alias.symlink_to(shared, target_is_directory=True)
    with pytest.raises(ValueError, match="overlaps"):
        protect_output(shared / "nested", paths)
    for n, src in [("cycle", "cycle"), ("broken", "missing")]:
        p = tmp_path / n
        p.symlink_to(src)
        with pytest.raises(ValueError, match="resource"):
            existing(p)


def test_default_directories_accept_local_files(tmp_path, monkeypatch):
    for key in ("VBL_MODEL_ROOT", "VBL_DATA_ROOT"):
        monkeypatch.delenv(key, raising=False)
    paths = roots(project=tmp_path)
    cfg = resolve(DEFAULT, paths)
    questions = tmp_path / "data/gsm8k/processed/v1/test.jsonl"
    model = tmp_path / "models/llm/Qwen2.5-1.5B-Instruct"
    assert cfg["dataset"]["path"] == str(questions)
    assert cfg["model"]["path"] == str(model)
    questions.parent.mkdir(parents=True)
    questions.write_text('{"question":"1+1","answer":"#### 2"}\n')
    cfg["dataset"].update(sha256=digest(questions), samples=1)
    batches, refs = load_data(cfg)
    assert len(batches) == len(refs) == 1
    model.mkdir(parents=True)
    for filename in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (model / filename).write_text("{}")
    weights = model / "model.safetensors"
    weights.write_bytes(b"fixture")
    assert model_files(model)[weights.name] == digest(weights)
    for resource in (questions, model):
        with pytest.raises(ValueError, match="overlaps"):
            protect_output(resource.parent / "run", paths)


def test_atomic_batch_resume_and_integrity(tmp_path):
    batches = {
        "train": [SimpleNamespace(inputs=[SimpleNamespace(sample_id=str(i))]) for i in range(3)]
    }
    calls = []

    def sample(part, stage, seed):
        calls.append(seed)
        if len(calls) == 2:
            raise InterruptedError
        row = dict(sample_id=part["train"][0].inputs[0].sample_id)
        (stage / "train.jsonl").write_text(json.dumps(row) + "\n")

    args = (batches, tmp_path, dict(seed=20, samples_per_question=5), sample)
    with pytest.raises(InterruptedError):
        collect_shards(*args)
    assert not (tmp_path / "train.jsonl").exists()
    collect_shards(*args)
    assert calls == [20, 25, 25, 30]
    assert len((tmp_path / "train.jsonl").read_text().splitlines()) == 3
    (tmp_path / "shards/train-001.jsonl").write_text("")
    with pytest.raises(ValueError, match="changed"):
        collect_shards(*args)


@pytest.fixture
def matrix(tmp_path, monkeypatch):
    cfg = resolve(DEFAULT.parent / "fake.json")
    p = tmp_path / "questions.jsonl"
    p.write_text('{"question":"one","answer":"#### 1"}\n' * 3)
    cfg["dataset"].update(path=str(p), sha256=digest(p), samples=3)
    cfg.update(batch_size=2, seeds=[0], reasoning_budgets_per_query=[16])
    monkeypatch.setattr(runner, "resolve", lambda *args: cfg)
    monkeypatch.setattr(evaluate, "resolve", lambda *args: cfg)
    return cfg


def test_three_levels(tmp_path, matrix, monkeypatch):
    snapshots = []
    for level in ["basic", "decision", "trace"]:
        out = tmp_path / level
        monkeypatch.setattr(sys, "argv", ["run.py", "--output", str(out), "--record-level", level])
        runner.main()
        cell = out / "runs/round_robin/budget-16/seed-0"
        rows = map(json.loads, (cell / "predictions.jsonl").read_text().splitlines())
        snapshots.append(
            [
                (r["reasoning"]["token_ids"], r["reasoning"]["reason"], r["answer_source"])
                for r in rows
            ]
        )
        events = [
            json.loads(line)
            for f in cell.glob("events/*/events.jsonl")
            for line in f.read_text().splitlines()
        ]
        kinds = {e.get("kind", e["type"]) for e in events}
        if level == "basic":
            assert not events
        if level == "decision":
            assert kinds == {"decision", "plan_applied"}
        if level == "trace":
            assert "query_terminal" in kinds
    assert snapshots[0] == snapshots[1] == snapshots[2]


def test_cli_resume_and_rescore(tmp_path, monkeypatch, matrix):
    out = tmp_path / "results"
    argv = ["run.py", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    assert read(out / "completed.json")["cells"] == 2
    path = out / "runs/fixed/budget-16/seed-0"
    before = digest(path / "predictions.jsonl")
    other = out / "runs/round_robin/budget-16/seed-0"
    (other / "completed.json").rename(tmp_path / "incomplete")
    (out / "completed.json").rename(tmp_path / "pending")
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    runner.main()
    assert before == digest(path / "predictions.jsonl")
    assert (other / "completed.json").exists()
    matrix["seeds"] = [2]
    with pytest.raises(ValueError, match="resume"):
        runner.main()
    matrix["seeds"] = [0]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--config",
            str(DEFAULT),
            "--cell",
            str(path),
            "--output",
            str(tmp_path / "scores"),
        ],
    )
    evaluate.main()
    assert digest(tmp_path / "scores/scores.jsonl") == digest(path / "evaluation/scores.jsonl")
    (path / "predictions.jsonl").write_text("")
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    with pytest.raises(ValueError, match="checksums"):
        runner.main()


def test_paths_do_not_change_identity(matrix):
    from vbl_experiments.manifest import identity

    sha = identity(matrix)
    matrix["dataset"]["path"] = "/another/disk/test.jsonl"
    matrix["model"]["path"] = "/another/disk/model"
    assert sha == identity(matrix)
    matrix["dataset"]["sha256"] = "different"
    assert sha != identity(matrix)


def test_clean_import_graph():
    import subprocess

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import vbl_policies
import vbl_experiments.runner
import vbl_policies.greedy_finish,vbl_policies.greedy_gain,vbl_policies.knapsack_finish
import vbl_policies.live_correct,vbl_policies.live_finish,vbl_policies.live_gain
loaded=set(sys.modules)
assert not {"torch","numpy","transformers","vllm","tools","scripts","examples"} & loaded
assert not any(".training" in n for n in loaded if n.startswith("vbl"))
assert not hasattr(vbl_policies, "StaticPolicy")
assert not hasattr(vbl_policies, "run_static")
""",
        ],
        check=True,
    )


def test_versioned_feature_and_shard_contract():
    from vbl_policies.greedy_finish.training import length_checker

    validate = length_checker(dict(samples_per_question=2, hard_cap=256))
    samples = [{"seed": 5, "length": 256, "eos": True}, {"seed": 6, "length": 256, "eos": False}]
    rows = [dict(sample_id="a", prompt=[12], draws=samples)]
    validate(rows, [("a", [12])], 5)
    with pytest.raises(ValueError, match="seed"):
        validate(rows, [("a", [12])], 4)
    samples[-1]["length"] = 255
    with pytest.raises(ValueError, match="EOS"):
        validate(rows, [("a", [12])], 5)


def test_native_batch_processing_without_gpu(tmp_path, monkeypatch):
    from collections import deque
    from types import ModuleType

    from vbl_experiments.training.native import sample
    from vbl_policies.greedy_finish.training import length_checker

    module = ModuleType("vllm")
    module.SamplingParams = SimpleNamespace
    params = ModuleType("vllm.sampling_params")
    params.RequestOutputKind = SimpleNamespace(FINAL_ONLY="last")
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", params)

    class Engine:
        def __init__(self):
            self.pending = []

        def add_request(self, rid, prompt, options):
            assert options.max_tokens == 4 and int(rid) == options.seed
            self.pending.append(rid)

        def step(self):
            item = SimpleNamespace(token_ids=[5, 6], finish_reason="stop")
            return [SimpleNamespace(finished=True, request_id=self.pending.pop(), outputs=[item])]

    path = tmp_path / "train-000.jsonl"
    jobs = deque([(path, [("a", [12]), ("b", [22])], 5)])
    sample(
        Engine(), jobs, 4, {6}, {}, 2, 4, length_checker(dict(samples_per_question=2, hard_cap=4))
    )
    records = list(map(json.loads, path.read_text().splitlines()))
    assert [s["seed"] for s in records[0]["draws"]] == [5, 7]
    assert read(path.with_suffix(".sha256")) == digest(path)
