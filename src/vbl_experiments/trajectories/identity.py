"""Stable sample identities. Neither minibatch boundaries nor method settings enter seeds."""

from pathlib import Path

from vbl.models import ModelAdapter

from ..dataset import batches_for, questions
from ..execution import make_task
from ..manifest import fingerprint, model_files
from ..protocol import partition, training_identity
from .config import SPLITS

SEED_SCHEME = "sha256-json-63-v1"


def seed_for(protocol, split, sid, draw):
    identity = [protocol[k] for k in ("seed", "dataset_id", "dataset_version")]
    return int(fingerprint([*identity, split, sid, draw])[:16], 16) >> 1


def describe(cfg, spec, smoke):
    """Render prompts from the local resources and verify the supervised question sets."""
    model = cfg["model"]
    files = model_files(Path(model["path"]))
    adapter = ModelAdapter(
        model["path"],
        model["max_model_len"],
        chat_template_kwargs=model.get("chat_template_kwargs"),
    )
    if model["max_model_len"] is None:
        model["max_model_len"] = adapter.context_window.effective_limit
    if not adapter.eos_ids:
        raise ValueError("raw trajectories require at least one EOS token")
    task = make_task(cfg)
    prompts, index = {}, {}
    inputs: dict[str, dict] = {}
    for split in SPLITS:
        batches = batches_for(cfg["splits"][split], cfg["batch_size"], spec["splits"][split])
        index[split] = questions(batches)
        rows = {}
        inputs[split] = {}
        for batch in batches:
            for item in batch.inputs:
                p = task.build_prompt(item)
                text = adapter.render(p.content, policy=p.policy, system_prompt=p.system_prompt)
                ids = list(adapter.tokenizer.encode(text, add_special_tokens=False))
                adapter.context_window.require_capacity(len(ids), spec["hard_cap"])
                rows[item.sample_id] = dict(token_ids=ids, length=len(ids))
                if spec["save_text"]:
                    rows[item.sample_id]["text"] = text
                inputs[split][item.sample_id] = dict(item.inputs)
        prompts[split] = rows
    if prompts["train"].keys() & prompts["validation"].keys():
        raise ValueError("training and validation overlap")
    if not smoke and training_identity(index, partition(index)) != cfg["training_identity"]:
        raise ValueError("training data differs from the frozen manifest")
    protocol = dict(
        dataset_id=cfg["dataset_id"],
        dataset_version=cfg["splits"]["train"]["version"],
        model_id=cfg["model_id"],
        model_sha256=fingerprint(files),
        tokenizer_sha256=fingerprint(
            {k: v for k, v in files.items() if not k.endswith((".bin", ".safetensors"))}
        ),
        dtype=model["dtype"],
        backend=model["backend"],
        sampling=cfg["workflow"]["reasoning_sampling"],
        question_sha256=fingerprint(inputs),
        prompt_sha256=prompt_digest(prompts),
        eos_ids=sorted(adapter.eos_ids),
        seed_scheme=SEED_SCHEME,
        seed=spec["seed"],
        hard_cap=spec["hard_cap"],
        splits=spec["splits"],
        smoke=smoke,
    )
    return protocol, prompts, index, adapter


def prompt_digest(prompts):
    return fingerprint(
        {k: [(sid, p["token_ids"]) for sid, p in rows.items()] for k, rows in prompts.items()}
    )
