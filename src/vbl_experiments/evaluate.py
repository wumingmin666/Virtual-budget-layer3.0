"""Re-score one cell independently of the inference environment."""

import argparse
from pathlib import Path

from vbl_evaluation import Evaluator, NumericScorer

from .config import resolve
from .dataset import load_data
from .manifest import read
from .resources import add_paths, protect_output, roots


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--cell", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--scorer", type=Path)
    add_paths(p)
    args = p.parse_args()
    paths = roots(vars(args))
    metadata = read(args.cell / "run_config.json")["metadata"]
    split = metadata["dataset"]["split"]
    if split not in ("test", "development"):
        raise ValueError("unexpected evaluation partition")
    cfg = resolve(args.config, paths, split, inspection=True)
    if metadata["sha256"] != cfg["dataset"]["sha256"]:
        raise ValueError("wrong evaluation dataset")
    if metadata.get("limit"):
        cfg["limit"] = metadata["limit"]
    _, refs = load_data(cfg)
    evaluator = Evaluator(
        NumericScorer(**(read(args.scorer) if args.scorer else cfg["evaluation"]))
    )
    report = evaluator.evaluate_run(args.cell, refs)
    if report.counts["scorable"] != len(refs) or report.extra_references:
        raise ValueError("incomplete evaluation")
    target = protect_output(args.output, paths)
    if target.exists() or target.resolve().is_relative_to(args.cell.resolve()):
        raise ValueError("choose a new evaluation directory outside the original cell")
    report.save(target)
    print(report.accuracy)
