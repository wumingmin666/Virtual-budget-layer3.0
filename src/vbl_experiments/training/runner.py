"""Prepare private data and fit one predictor from a versioned shared trajectory library."""

import argparse
from importlib import import_module
from pathlib import Path

from vbl_policies.registry import LEARNED

from ..config import resolve
from ..manifest import ROOT, read
from ..resources import add_paths, child, roots
from .preparation import check_params, train_shared


def train():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--predictor-config-root",
        type=Path,
        default=ROOT / "configs/predictors",
        help="model-specific predictor JSON directory, independent of output storage",
    )
    parser.add_argument("--source-version", help="override the shared trajectory version")
    parser.add_argument("--version", help="new predictor version")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--auto-collect", type=Path, nargs="?", const=True, metavar="COLLECT_CONFIG"
    )
    parser.add_argument("--smoke", type=int, nargs=2, metavar=("TRAIN", "VALIDATION"))
    add_paths(parser)
    args = parser.parse_args()
    if args.auto_collect is True:
        args.auto_collect = args.config.parent.parent / "collect.json"
    paths = roots(vars(args))
    cfg = resolve(args.config, paths, split="training")
    name = cfg["policy"]
    if name not in LEARNED or cfg["model"]["backend"] != "vllm":
        parser.error("expected a learned policy and vllm configuration")
    params = read(child(args.predictor_config_root, cfg["training"] + ".json"))
    if params["method_id"] != name or params["model"] != cfg["model_id"]:
        parser.error("wrong model or training owner")
    method = import_module("vbl_policies." + name + ".training")
    check_params(method, cfg, params)
    train_shared(args, cfg, params, method, paths)
