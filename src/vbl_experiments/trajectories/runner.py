"""Collect full, unscored trajectories using the shared experiment collect.json."""

import argparse
from pathlib import Path

from ..resources import add_paths, roots
from .collector import collect
from .config import collection_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--version", help="new trajectory version")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--engine", choices=["vbl", "native"])
    parser.add_argument("--sequences", type=int, default=1152)
    parser.add_argument("--memory", type=float, default=0.45)
    parser.add_argument("--smoke", type=int, nargs=2, metavar=("TRAIN", "VALIDATION"))
    add_paths(parser)
    args = parser.parse_args()
    paths = roots(vars(args))
    cfg = collection_config(
        args.config, paths, engine=args.engine, version=args.version, smoke=args.smoke
    )
    collect(cfg, paths, check=args.check, sequences=args.sequences, memory=args.memory)
