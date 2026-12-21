"""Run and score one numeric experiment cell with an independent policy factory."""

from __future__ import annotations

import time

from vbl_evaluation import Evaluator, build_scorer
from vbl_tasks import (
    CodeAnswerContract,
    CodeTask,
    FinalizationSpec,
    MathAnswerContract,
    MathPromptBuilder,
    MathTask,
    MultipleChoiceAnswerContract,
    MultipleChoiceTask,
    NumericAnswerContract,
    NumericTask,
)
from vbl_workflows import AnswerBudget, OutputProtocol, ReasoningWorkflow, RunWriter, Sampling

from .manifest import digest, read, write
from .validation import audit


def run_cell(runtime, adapter, task, batches, refs, manifest, out, rate, seed, factory=None):
    start = time.perf_counter()
    cfg = manifest["setting"]
    f = cfg["workflow"]
    path = out / f"budget-{rate}" / f"seed-{seed}"
    metadata = {
        "experiment_id": manifest.get("experiment_id"),
        "setting_sha256": manifest["setting_sha256"],
        "setting_id": cfg["setting_id"],
        "dataset": {k: v for k, v in cfg["dataset"].items() if k not in ("samples", "sha256")},
        "sha256": cfg["dataset"]["sha256"],
        "limit": cfg.get("limit"),
        "policy": manifest.get("policy", "fixed"),
        "task": cfg["task"],
        "batch_size": cfg["batch_size"],
        "budget_kind": "reasoning_budget",
        "per_query": rate,
        "backend": cfg["model"]["backend"],
        "backend_version": manifest["dependencies"][cfg["model"]["backend"]],
    }
    if "methods" in manifest:
        metadata["method"] = manifest["methods"][metadata["policy"]]
    flow = ReasoningWorkflow(
        runtime,
        adapter,
        task,
        reasoning_policy_factory=factory,
        output_protocol=OutputProtocol.from_config(cfg["model"]),
        finalize_on_policy_finish=f.get("finalize_on_policy_finish", False),
        answer_budget=AnswerBudget(**f["answer_budget"]),
        finalization_mode=f["finalization_mode"],
        reasoning_sampling=Sampling(seed=seed, **f["reasoning_sampling"]),
        answer_sampling=Sampling(**f["answer_sampling"]),
        decisions_only=cfg["record_level"] == "decision",
        event_dir=path / "events" if cfg["record_level"] != "basic" else None,
    )
    print(f"START budget={rate} seed={seed}", flush=True)
    with RunWriter(path, metadata=metadata) as writer:
        for index, batch in enumerate(batches, 1):
            inputs = batch.inputs
            result = flow.run(
                inputs,
                reasoning_budget=rate * len(inputs),
                reasoning_hard_cap=f["reasoning_hard_cap"],
            )
            writer.append(result)
            audit(result, rate, f["answer_budget"]["max_tokens"])
            runtime.assert_invariants()
            print(
                f"budget={rate} seed={seed} batch={index}/{len(batches)} "
                f"n={len(inputs)} tokens={result.total_output_tokens}/{result.plan.total_budget} "
                f"forced={len(result.answering.rows)} elapsed={time.perf_counter() - start:.1f}s",
                flush=True,
            )
    generated = time.perf_counter()
    report = Evaluator(build_scorer(cfg["evaluation"])).evaluate_run(path, refs)
    if report.counts["scorable"] != len(refs) or report.extra_references:
        raise RuntimeError("incomplete score coverage")
    report.save(path / "evaluation")
    write(
        path / "timing.json",
        {
            "generation_and_archive_seconds": generated - start,
            "cell_wall_seconds": time.perf_counter() - start,
        },
    )
    write(
        path / "completed.json",
        {
            "files": {str(p.relative_to(path)): digest(p) for p in path.rglob("*") if p.is_file()},
            "run_id": read(path / "run_config.json")["run_id"],
            "setting_sha256": manifest["setting_sha256"],
        },
    )
    print(
        f"DONE budget={rate} seed={seed} correct={report.counts['correct']}/{len(refs)} "
        f"accuracy={report.accuracy:.4%}",
        flush=True,
    )


def make_task(cfg):
    tc = cfg["task"]
    builder = MathPromptBuilder(tc["template"], tc["policy"], tc.get("system_prompt"))
    finalization = FinalizationSpec(tc["instruction"])
    if tc["contract"].startswith("math_"):
        return MathTask(builder, MathAnswerContract(tc["contract"]), finalization)
    if tc["contract"].startswith("code_"):
        return CodeTask(builder, CodeAnswerContract(tc["contract"]), finalization)
    if tc["contract"].startswith("choice_"):
        return MultipleChoiceTask(
            builder, MultipleChoiceAnswerContract(tc["contract"]), finalization
        )
    return NumericTask(builder, NumericAnswerContract(tc["contract"]), finalization)
