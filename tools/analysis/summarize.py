"""Verify completed cells and compare policies from one experiment. CPU only."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

from vbl_evaluation.artifacts import read_run
from vbl_experiments.manifest import comparison_identity, identity, read, write
from vbl_experiments.protocol import EDITION
from vbl_experiments.validation import validate_cell


def cell(path, manifest, method, rate, seed):
    cfg = manifest["setting"]
    done = read(path / "completed.json")
    archive = read(path / "workflow_summary.json")
    options = read(path / "run_config.json")
    report = read(path / "evaluation/evaluation_summary.json")
    counts = report["counts"]
    run_id, total, rows = read_run(path)
    n = cfg.get("limit", cfg["dataset"]["samples"])
    a = cfg["workflow"]["answer_budget"]["max_tokens"]
    t = archive["totals"]
    metadata = options["metadata"]
    if (
        run_id != done["run_id"]
        or run_id != report["run_id"]
        or done["setting_sha256"] != manifest["setting_sha256"]
        or metadata["setting_sha256"] != manifest["setting_sha256"]
        or metadata["policy"] != method
        or metadata["per_query"] != rate
        or ("method" in metadata and metadata["method"] != manifest["methods"][method])
        or options["workflow"]["method_id"] != method
        or options["workflow"]["reasoning_sampling"]["seed"] != seed
        or len(rows) != n
        or len({p.key for p in rows}) != n
        or counts["scorable"] != n
        or counts["tokens"] != t["total_output_tokens"]
        or t["reasoning_budget"] != n * rate
        or t["answer_budget"] != n * a
        or t["reasoning_tokens"] > n * rate
        or t["answer_tokens"] > n * a
        or t["failed_queries"]
        or t["total_output_tokens"] > total
    ):
        raise ValueError(f"inconsistent run: {path}")
    hits = 0
    with (path / "evaluation/scores.jsonl").open() as f:
        for pred, line in zip(rows, f, strict=True):
            score = json.loads(line)
            expected = {
                "sample_id": pred.key.sample_id,
                "dataset_id": pred.key.dataset_id,
                "split": pred.key.split,
            }
            if score["key"] != expected or not score["scorable"]:
                raise ValueError("score/key mismatch")
            hits += int(score["correct"])
    if hits != counts["correct"]:
        raise ValueError("score/total mismatch")
    data = Counter()
    for b in archive["batches"]:
        if (
            not b["complete"]
            or b["reasoning_budget"] != b["samples"] * rate
            or b["answer_budget"] != b["samples"] * a
            or b["reasoning_tokens"] > b["reasoning_budget"]
            or b["answer_tokens"] > b["answer_budget"]
        ):
            raise ValueError("inconsistent batch budget")
        data.update(b["policy_stats"])
    with (path / "predictions.jsonl").open() as f:
        for line in f:
            p = json.loads(line)
            r = p["reasoning"]
            for stage in (r, p["finalization"]):
                if stage and (
                    stage["granted"] - stage["recycled"] != len(stage["token_ids"])
                    or len(stage["token_ids"]) > stage["hard_cap"]
                ):
                    raise ValueError("credit mismatch")
            data.update(
                zero_reasoning=int(not r["token_ids"]),
                grant_count=r["grant_count"],
                recycled=r["recycled"],
                waits=r["waits"],
                policy_stop=int(r["reason"] == "policy_finished"),
            )
    return dict(
        method=method,
        rate=rate,
        seed=seed,
        samples=n,
        correct=hits,
        direct_correct=hits - counts["forced_correct"],
        unused_reasoning=t["reasoning_budget"] - t["reasoning_tokens"],
        accuracy=hits / n,
        natural_eos=counts["natural_eos"],
        valid=counts["valid"],
        forced=counts["forced"],
        forced_correct=counts["forced_correct"],
        reasoning_budget=t["reasoning_budget"],
        answer_budget=t["answer_budget"],
        reasoning_tokens=t["reasoning_tokens"],
        answer_tokens=t["answer_tokens"],
        tokens=counts["tokens"],
        answer_prefill=t["answer_prefill_input_tokens"],
        reasoning_runner_seconds=t["reasoning_runner_seconds"],
        answer_runner_seconds=t["answer_runner_seconds"],
        wall_seconds=read(path / "timing.json")["cell_wall_seconds"],
        **data,
    )


def aggregate(runs):
    total = Counter()
    for row in runs:
        total.update(
            {k: v for k, v in row.items() if k not in ("method", "seed", "accuracy", "rate")}
        )
    n = total["samples"]
    tokens = total["tokens"]
    scores = [r["accuracy"] for r in runs]
    return dict(
        total,
        accuracy=total["correct"] / n,
        sd_pp=statistics.stdev(scores) * 100 if len(scores) > 1 else None,
        forced_rate=total["forced"] / n,
        forced_accuracy=total["forced_correct"] / total["forced"] if total["forced"] else None,
        zero_rate=total["zero_reasoning"] / n,
        policy_stop_rate=total["policy_stop"] / n,
        utilization=tokens / (total["reasoning_budget"] + total["answer_budget"]),
        reasoning_utilization=total["reasoning_tokens"] / total["reasoning_budget"],
        answer_utilization=total["answer_tokens"] / total["answer_budget"],
        tokens_per_query=tokens / n,
        correct_per_1k=1000 * total["correct"] / tokens if tokens else None,
    )


def summarize(root):
    manifest = read(root / "manifest.json")
    cfg = manifest["setting"]
    if manifest.get("layout") != "runs" or cfg.get("edition") != EDITION:
        raise ValueError("unexpected archive edition")
    if (
        identity(cfg) != manifest["setting_sha256"]
        or comparison_identity(manifest) != manifest["comparison_sha256"]
    ):
        raise ValueError("wrong settings fingerprint")
    if set(manifest["methods"]) != {m["policy"] for m in cfg["methods"]}:
        raise ValueError("unexpected method coverage")
    runs = []
    missing = []
    groups = {}
    for rate in cfg["reasoning_budgets_per_query"]:
        table = {}
        for method in manifest["methods"]:
            cells = []
            for seed in cfg["seeds"]:
                path = (
                    root / manifest.get("layout", "") / method / f"budget-{rate}" / f"seed-{seed}"
                )
                if not (path / "completed.json").exists():
                    missing.append(str(path.relative_to(root)))
                    continue
                validate_cell(path, manifest, method, rate, seed)
                cells.append(cell(path, manifest, method, rate, seed))
            runs.extend(cells)
            if len(cells) == len(cfg["seeds"]):
                table[method] = aggregate(cells)
        for row in table.values():
            row["delta_vs_fixed_pp"] = (
                (row["accuracy"] - table["fixed"]["accuracy"]) * 100 if "fixed" in table else None
            )
            row["delta_vs_round_robin_pp"] = (
                (row["accuracy"] - table["round_robin"]["accuracy"]) * 100
                if "round_robin" in table
                else None
            )
        groups[str(rate)] = table
    complete = (root / "completed.json").exists()
    if complete and (
        read(root / "completed.json").get("experiment_id") != manifest["experiment_id"]
        or read(root / "completed.json")["setting_sha256"] != manifest["setting_sha256"]
    ):
        raise ValueError("wrong completion metadata")
    if complete and read(root / "completed.json")["cells"] != len(runs) + len(missing):
        raise ValueError("wrong cell count")
    return dict(
        comparison_sha256=manifest["comparison_sha256"],
        split=cfg["dataset"]["split"],
        setting_sha256=manifest["setting_sha256"],
        status="complete" if complete and not missing else "partial",
        limit=cfg.get("limit"),
        methods=manifest["methods"],
        seeds=cfg["seeds"],
        groups=groups if complete and not missing else {},
        missing=missing,
        runs=runs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--compare-with",
        type=Path,
        action="append",
        default=[],
        help="verify shared conditions with another complete run",
    )
    args = parser.parse_args()
    result = summarize(args.directory)
    for folder in args.compare_with:
        other = summarize(folder)
        if (
            other["status"] != "complete"
            or result["status"] != "complete"
            or other["comparison_sha256"] != result["comparison_sha256"]
        ):
            raise ValueError("incomplete or incompatible comparison")

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    write(out / "summary.json", result)
    runs = result["runs"]
    if runs:
        with (out / "runs.csv").open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(runs[0]))
            writer.writeheader()
            writer.writerows(runs)
    lines = [
        "# 策略实验结果",
        "",
        f"归档状态 {result['status']}，运行单元 {len(runs)}，缺失 {len(result['missing'])}。",
    ]
    if result["split"] == "development":
        lines.append("开发分区，仅用于流程验证。")
    if result["limit"]:
        lines.append(f"本次为前 {result['limit']} 题的流程验证，不能作为正式排名。")
    lines += [
        "",
        "| 平均预算 | 方法 | 准确率 | 对 Fixed（百分点） | Token / 题 | "
        "补答率 | 零推理率 | 预测耗时合计（秒） |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rate, table in result["groups"].items():
        for method, row in table.items():
            delta = row["delta_vs_fixed_pp"]
            diff = f"{delta:+.2f}" if delta is not None else "—"
            lines.append(
                f"| {rate} | {method} | {row['accuracy']:.2%} | {diff} | "
                f"{row['tokens_per_query']:.2f} | {row['forced_rate']:.2%} | "
                f"{row['zero_rate']:.2%} | {row['prediction_seconds']:.3f} |"
            )
    lines += [
        "",
        "## 跨种子波动与预算使用",
        "",
        "| 预算 | 方法 | 准确率标准差（百分点） | 对 RoundRobin（百分点） | 每千 Token 答对 | "
        "总利用率 | 策略结束率 | 总耗时（秒） |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rate, table in result["groups"].items():
        for method, row in table.items():
            sd = row["sd_pp"]
            delta = row["delta_vs_round_robin_pp"]
            eff = row["correct_per_1k"]
            lines.append(
                f"| {rate} | {method} | {f'{sd:.2f}' if sd is not None else '—'} | "
                f"{f'{delta:+.2f}' if delta is not None else '—'} | "
                f"{f'{eff:.2f}' if eff is not None else '—'} | {row['utilization']:.2%} | "
                f"{row['policy_stop_rate']:.2%} | {row['wall_seconds']:.2f} |"
            )
    lines += [
        "",
        "各方法只汇总本档所有种子已完成的结果。单种子无样本标准差。预测耗时包含初始预测与轮次重估。",
        "逐次结果见 [CSV](runs.csv)，方法配置、训练记录和成本明细见 [JSON](summary.json)。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
