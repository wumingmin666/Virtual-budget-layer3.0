"""Generate, archive and independently evaluate a numeric dataset."""

import argparse
import os
from importlib.metadata import version
from pathlib import Path

from generation import make_engine
from numeric_data import CONFIGS, batches, data_config, dataset, load, references, sha256

from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl_evaluation import Evaluator, NumericScorer
from vbl_tasks import FinalizationSpec, MathPromptBuilder, NumericAnswerContract, NumericTask
from vbl_workflows import (
    AnswerBudget,
    OutputProtocol,
    ReasoningWorkflow,
    RunWriter,
    Sampling,
    ScriptedModelAdapter,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--backend", default="fake", choices=["fake", "transformers", "vllm"])
    parser.add_argument("--model-config", type=Path, help="model JSON for output_protocol")
    parser.add_argument("--model", default=os.getenv("VBL_MODEL"))
    parser.add_argument("--dataset", type=Path, default=CONFIGS / "datasets/gsm8k-demo.json")
    parser.add_argument("--data", type=Path, help="override data path relative to the project root")
    parser.add_argument("--task", type=Path, default=CONFIGS / "tasks/numeric.json")
    parser.add_argument("--workflow", type=Path, default=CONFIGS / "workflows/fixed.json")
    parser.add_argument("--evaluation", type=Path, default=CONFIGS / "evaluation/numeric.json")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--events", action="store_true")
    parser.add_argument("--finalization-mode", choices=["prompt_only", "constrained"])
    args = parser.parse_args()
    if args.backend != "fake" and not args.model:
        parser.error("--model or VBL_MODEL required")
    return args


def main():
    args = parse_args()
    data = data_config(args.dataset, args.data)
    protocol = OutputProtocol.from_config(load(args.model_config) if args.model_config else {})
    source = dataset(data)
    tc = load(args.task)
    task = NumericTask(
        MathPromptBuilder(tc["template"], tc["policy"], tc.get("system_prompt")),
        NumericAnswerContract(tc["contract"]),
        FinalizationSpec(tc["instruction"]),
    )
    cfg = load(args.workflow)
    if args.finalization_mode:
        cfg["finalization_mode"] = args.finalization_mode
    size = args.batch_size if args.batch_size is not None else cfg["batch_size"]
    kinds = [k for k in ("reasoning_budget", "total_budget") if k + "_per_query" in cfg]
    if len(kinds) != 1:
        raise ValueError("specify exactly one per-query budget")
    kind = kinds[0]
    rate = cfg[kind + "_per_query"]
    if type(rate) is not int or rate < 0:
        raise ValueError("invalid per-query budget")
    scorer = NumericScorer(**load(args.evaluation))
    meta = {
        "dataset": data,
        "sha256": sha256(source.path),
        "limit": args.limit,
        "task": tc,
        "backend": args.backend,
        "backend_version": version(args.backend) if args.backend != "fake" else "builtin",
        "batch_size": size,
        "budget_kind": kind,
        "per_query": rate,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.backend == "fake":
        # Demonstrate one natural answer and one finalization. No labels are read here.
        backend = FakeBackend()
        adapter = ScriptedModelAdapter(
            {"demo-1": r"\boxed{56}", "demo-2": "unfinished"}, {"demo-2": "120"}
        )
    else:
        backend = make_engine(args.backend, args.model)
        adapter = backend.model_adapter
    with VBLRuntime(backend) as runtime, RunWriter(args.output, metadata=meta) as writer:
        workflow = ReasoningWorkflow(
            runtime,
            adapter,
            task,
            output_protocol=protocol,
            answer_budget=AnswerBudget(**cfg["answer_budget"]),
            finalization_mode=cfg["finalization_mode"],
            reasoning_sampling=Sampling(**cfg["reasoning_sampling"]),
            answer_sampling=Sampling(**cfg["answer_sampling"]),
            event_dir=args.output / "events" if args.events else None,
        )
        for batch in batches(source, size, args.limit):
            result = workflow.run(
                batch.inputs,
                reasoning_hard_cap=cfg["reasoning_hard_cap"],
                **{kind: rate * len(batch.inputs)},
            )
            writer.append(result)
            print("tokens", result.total_output_tokens, "budget", result.plan.total_budget)
            for row in result.predictions:
                print(
                    row.sample_id,
                    row.answer_source,
                    row.final_answer.rendered,
                    row.unanswered_reason or "",
                )
    if sha256(source.path) != meta["sha256"]:
        raise ValueError("dataset changed during generation")
    report = Evaluator(scorer).evaluate_run(args.output, references(source, args.limit))
    report.save(args.output / "evaluation")
    print("metrics", report.metrics)


if __name__ == "__main__":
    main()
