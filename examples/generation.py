"""Small application layer shared by the four local-model examples."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from vbl import GenerationRequest, VBLRuntime
from vbl_datasets import JsonlAdapter
from vbl_policies import run_fixed


@dataclass(frozen=True)
class Sample:
    id: str
    question: str
    reference: str | None


FIELDS = {
    "gsm8k": ("problem_id", "question", "gold_answer"),
    "custom": ("id", "problem", "solution"),
}


def load_samples(fmt: str, path: Path | None = None) -> list[Sample]:
    source = path or Path(__file__).parent / "data" / f"{fmt}_sample.jsonl"
    key, question, reference = FIELDS[fmt]
    rows = JsonlAdapter(
        source, id_field=key, input_fields={"question": question}, answer_field=reference
    )
    return [
        Sample(
            row.task_input.sample_id,
            row.task_input.inputs["question"],
            row.reference.answer if row.reference else None,
        )
        for row in rows
    ]


def make_engine(backend: str, model: str):
    if backend == "vllm":
        from vbl.backends.vllm import VLLMBackend

        return VLLMBackend(model, max_model_len=2048)
    from vbl.backends.transformers import TransformersBackend

    return TransformersBackend(model, max_model_len=2048)


def build_requests(adapter, samples):
    return {s.id: GenerationRequest(prompt=adapter.render(s.question)) for s in samples}


def parse_args(default_backend="transformers", *, compare_formats=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["transformers", "vllm"], default=default_backend)
    parser.add_argument(
        "--model", default=os.getenv("VBL_MODEL"), required=not os.getenv("VBL_MODEL")
    )
    parser.add_argument("--format", choices=FIELDS, default=None if compare_formats else "gsm8k")
    parser.add_argument("--data", type=Path, help="Small, single batch of JSONL records")
    parser.add_argument("--budget", type=int, default=64, help="Total output tokens in this batch")
    parser.add_argument("--hard-cap", type=int, default=128)
    args = parser.parse_args()
    if args.data and not args.format:
        parser.error("specify --format with --data")
    return args


def generate(runtime, adapter, samples, args):
    requests = build_requests(adapter, samples)
    batch = run_fixed(runtime, requests, total_budget=args.budget, hard_cap=args.hard_cap)
    for qid, result in batch.queries.items():
        print(qid, len(result.token_ids), result.reason.value, adapter.decode(result.token_ids))
    print("consumed", batch.snapshot.consumed, "unused", batch.snapshot.unallocated)
    return batch


def main(default_backend):
    args = parse_args(default_backend)
    samples = load_samples(args.format, args.data)
    backend = make_engine(args.backend, args.model)
    with VBLRuntime(backend) as runtime:
        generate(runtime, backend.model_adapter, samples, args)
