"""Collect unscored, fully funded continuations with stable per-draw seeds."""

from contextlib import ExitStack
from importlib.metadata import version

from vbl import Reason, VBLRuntime
from vbl_policies import run_fixed
from vbl_workflows import Sampling

from ..manifest import ROOT, digest
from ..resources import protect_output, trajectory_path
from ..runner import engine
from .identity import describe, seed_for
from .native import native_requests
from .reader import TrajectoryReader
from .schema import observation
from .storage import publish


def runtime_requests(rt, protocol, batch_size):
    from itertools import islice

    cap = protocol["hard_cap"]

    def run(jobs):
        jobs = iter(jobs)
        while batch := list(islice(jobs, batch_size)):
            requests = {
                str(i): Sampling(**protocol["sampling"], seed=seed).request(tuple(ids))
                for i, (_, _, ids, seed) in enumerate(batch)
            }
            result = run_fixed(rt, requests, total_budget=len(batch) * cap, hard_cap=cap)
            rt.assert_invariants()
            for i, (sid, draw, _, _) in enumerate(batch):
                row = result.queries[str(i)]
                if row.reason not in (
                    Reason.EOS,
                    Reason.HARD_CAP,
                    Reason.BUDGET,
                    Reason.POOL_BUDGET,
                ):
                    raise RuntimeError(f"incomplete VBL generation for {sid}: {row.reason}")
                yield sid, draw, row.token_ids, row.reason is Reason.EOS

    return run


def sample_batch(run, protocol, split, batch, start, end, decode=None):
    rows = {sid: dict(sample_id=sid, split=split, draws=[]) for sid in batch}
    jobs = (
        (sid, i, p["token_ids"], seed_for(protocol, split, sid, i))
        for i in range(start, end)
        for sid, p in batch.items()
    )
    for sid, draw, tokens, stopped in run(jobs):
        obs = observation(
            tokens,
            seed_for(protocol, split, sid, draw),
            draw,
            protocol["eos_ids"],
            protocol["hard_cap"],
            decode,
        )
        if stopped != obs["eos"] and (stopped or len(tokens) != protocol["hard_cap"]):
            raise ValueError("inconsistent EOS and finish reason")
        rows[sid]["draws"].append(obs)
    for sid, row in rows.items():
        if not start:
            row["prompt"] = batch[sid]
        row["draws"].sort(key=lambda d: d["draw_id"])
    return list(rows.values())


def acquisition(cfg, sequences, memory):
    spec, model = cfg["collection"], cfg["model"]
    native = spec["engine"] == "native"
    if sequences <= 0 or not 0 < memory <= 1:
        raise ValueError("invalid native engine settings")
    patch = ROOT / "adapters/vllm/vllm-0.31.0.patch"
    return dict(
        engine=spec["engine"],
        vllm=version("vllm"),
        patch_sha256=None if native else digest(patch),
        batch_size=cfg["batch_size"],
        max_model_len=model["max_model_len"],
        prefix_caching=native,
        max_num_seqs=sequences if native else model["resident_capacity"],
        memory=memory if native else model["gpu_memory_utilization"],
    )


def collect(cfg, paths, *, check=False, sequences=1152, memory=0.45):
    spec = cfg["collection"]
    target = protect_output(
        trajectory_path(paths, cfg["dataset_id"], cfg["model_id"], cfg["version"]), paths
    )
    if cfg["smoke"] and target.resolve().is_relative_to(ROOT) and not check:
        raise ValueError("use --artifact-root outside the project for trial collection")
    if target.exists() and not check:
        raise FileExistsError(f"choose an unused trajectory version: {target}")
    protocol, prompts, _, adapter = describe(cfg, spec, cfg["smoke"])
    acq = acquisition(cfg, sequences, memory)
    end = spec["samples_per_question"]
    start, parent = 0, None
    if "parent_version" in spec:
        base = TrajectoryReader(target.parent / spec["parent_version"])
        if (
            base.protocol != protocol
            or base.meta["acquisition"] != acq
            or base.meta["save_text"] != spec["save_text"]
        ):
            raise ValueError("incompatible parent protocol")
        base.verify(prompts)
        start = base.meta["samples_per_question"]
        if start >= end:
            raise ValueError("child must add new draws")
        parent = dict(version=base.folder.name, sha256=base.sha)

    seeds = set()
    for split, rows in prompts.items():
        for sid in rows:
            for draw in range(end):
                seed = seed_for(protocol, split, sid, draw)
                if seed in seeds:
                    raise ValueError("duplicate sampling seed")
                seeds.add(seed)
    plan = dict(
        version=target.name,
        prompt_settings={k: cfg["task"].get(k) for k in ("template", "system_prompt", "policy")},
        protocol=protocol,
        acquisition=acq,
        save_text=spec["save_text"],
        samples_per_question=end,
        start=start,
        parent=parent,
    )
    print(
        target,
        spec["splits"],
        "draws",
        end,
        "new",
        sum(spec["splits"].values()) * (end - start),
        "cap",
        spec["hard_cap"],
        acq,
        flush=True,
    )
    if check:
        if target.exists():
            existing = TrajectoryReader(target)
            if any(existing.meta[k] != v for k, v in plan.items()):
                raise ValueError("existing version conflicts with requested plan")
            existing.verify(prompts)
            print("verified existing version")
        return
    decode = adapter.decode if spec["save_text"] else None
    with ExitStack() as stack:
        run = None

        def generate(split, batch, first, last):
            nonlocal run
            if run is None:
                if spec["engine"] == "native":
                    run = stack.enter_context(native_requests(cfg["model"], acq, protocol))
                else:
                    backend, _ = engine(cfg, [])
                    rt = stack.enter_context(VBLRuntime(backend))
                    run = runtime_requests(rt, protocol, cfg["batch_size"])
            return sample_batch(run, protocol, split, batch, first, last, decode)

        publish(target, plan, prompts, generate)
    print("published", target)
