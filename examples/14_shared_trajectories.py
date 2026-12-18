"""Inspect a read-only trajectory view. No model, reference answers or training needed."""

import argparse
from pathlib import Path

from vbl_experiments.trajectories.reader import TrajectoryReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="published raw version directory")
    parser.add_argument("--draws", type=int, help="use the first N draws per question")
    parser.add_argument("--cap", type=int, help="truncate observations at this token limit")
    args = parser.parse_args()
    reader = TrajectoryReader(args.source)
    draws = args.draws if args.draws is not None else reader.meta["samples_per_question"]
    cap = args.cap if args.cap is not None else reader.protocol["hard_cap"]
    for split in ("train", "validation"):
        questions = count = tokens = eos = 0
        for row in reader.rows(split, draws, cap):
            questions += 1
            for draw in row["draws"]:
                count += 1
                tokens += draw["length"]
                eos += int(draw["eos"])
        print(
            split,
            dict(questions=questions, draws=count, tokens=tokens, eos=eos, censored=count - eos),
        )


if __name__ == "__main__":
    main()
