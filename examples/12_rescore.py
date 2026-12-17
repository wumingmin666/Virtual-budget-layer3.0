"""Re-evaluate a recorded run without importing a model or runtime."""

import argparse
from pathlib import Path

from numeric_data import CONFIGS, dataset, load, references, sha256

from vbl_evaluation import Evaluator, NumericScorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, default=CONFIGS / "evaluation/numeric.json")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--data", type=Path, help="relocated copy of the original JSONL")
    args = parser.parse_args()
    metadata = load(args.run / "run_config.json")["metadata"]
    data = metadata["dataset"]
    if args.data:
        data["path"] = str(args.data)
    source = dataset(data)
    if sha256(source.path) != metadata["sha256"]:
        raise ValueError("dataset content differs from this run")
    options = load(args.evaluation)
    if args.strict:
        options["strict"] = True
    report = Evaluator(NumericScorer(**options)).evaluate_run(
        args.run, references(source, metadata["limit"])
    )
    report.save(args.output)
    print("metrics", report.metrics)


if __name__ == "__main__":
    main()
