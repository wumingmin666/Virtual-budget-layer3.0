"""Batched native vLLM execution for independent length draws."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any

from vbl.models import ModelAdapter
from vbl_workflows.model_io import ModelIO

from ..manifest import digest, read
from .storage import bind, commit

Prompts = list[tuple[str, list[int]]]
Shard = tuple[Path, Prompts, int]
Record = dict[str, Any]


def sample(engine, jobs, max_active, eos_ids, sampling, draws, cap, check):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    pending: dict[str, tuple[Path, Record, int]] = {}
    remaining = {}
    submitted: deque[tuple[Path, list[Record], Prompts, int]] = deque()
    started = time.perf_counter()
    tokens = count = 0
    while jobs or pending:
        while jobs and len(pending) < max_active * 2:
            path, prompts, offset = jobs.popleft()
            rows: list[Record] = [
                dict(sample_id=sid, prompt=ids, draws=[None] * draws) for sid, ids in prompts
            ]
            submitted.append((path, rows, prompts, offset))
            remaining[path] = len(rows) * draws
            for j, row in enumerate(rows):
                for draw in range(draws):
                    seed = offset + draw * len(rows) + j
                    rid = str(seed)
                    pending[rid] = (path, row, draw)
                    engine.add_request(
                        rid,
                        {"prompt_token_ids": row["prompt"]},
                        SamplingParams(
                            **sampling,
                            seed=seed,
                            max_tokens=cap,
                            detokenize=False,
                            output_kind=RequestOutputKind.FINAL_ONLY,
                        ),
                    )
        for result in engine.step():
            if not result.finished:
                continue
            path, row, draw = pending.pop(result.request_id)
            out = result.outputs[0]
            ids = out.token_ids
            eos = bool(ids) and ids[-1] in eos_ids
            if (
                out.finish_reason not in ("length", "stop")
                or not 0 < len(ids) <= cap
                or (not eos and (len(ids) != cap or out.finish_reason != "length"))
            ):
                raise RuntimeError(f"invalid result {result.request_id}: {out.finish_reason}")
            row["draws"][draw] = dict(seed=int(result.request_id), length=len(ids), eos=eos)
            tokens += len(ids)
            count += 1
            remaining[path] -= 1
        while submitted and not remaining[submitted[0][0]]:
            path, rows, prompts, offset = submitted.popleft()
            check(rows, prompts, offset)
            commit(path, "".join(json.dumps(r) + "\n" for r in rows))
            bind(path.with_suffix(".sha256"), digest(path))
            elapsed = time.perf_counter() - started
            print(
                f"COMMIT {path.name} completed_in_process={count} tokens={tokens} "
                f"tokens/s={tokens / elapsed:.1f} elapsed={elapsed:.1f}",
                flush=True,
            )


def collect_native(args, cfg, task, sets, folder, meta, check):
    model = cfg["model"]
    model_dir = Path(model["path"])
    sampling = cfg["workflow"]["reasoning_sampling"]
    draws = meta["samples_per_question"]
    cap = meta["hard_cap"]
    shards = folder / "shards"
    shards.mkdir(exist_ok=True)
    adapter = ModelAdapter(str(model_dir), model["max_model_len"])
    io = ModelIO(adapter, (), None)
    offset = meta["seed"]
    batches: dict[str, list[Shard]] = {s: [] for s in sets}
    jobs: deque[Shard] = deque()
    for split, part in sets.items():
        for i, batch in enumerate(part):
            prompts = [
                (t.sample_id, list(io.render(task.build_prompt(t))[0])) for t in batch.inputs
            ]
            path = shards / f"{split}-{i:03d}.jsonl"
            batches[split].append((path, prompts, offset))
            marker = path.with_suffix(".sha256")
            if marker.exists():
                if read(marker) != digest(path):
                    raise ValueError(f"changed native shard {path}")
                with path.open() as f:
                    check(list(map(json.loads, f)), prompts, offset)
            else:
                jobs.append((path, prompts, offset))
            offset += draws * len(prompts)
    print(f"pending shards={len(jobs)}", flush=True)
    if jobs:
        from vllm.engine.arg_utils import EngineArgs
        from vllm.v1.engine.llm_engine import LLMEngine

        engine = LLMEngine.from_engine_args(
            EngineArgs(
                model=str(model_dir),
                dtype="bfloat16",
                max_model_len=model["max_model_len"],
                max_num_seqs=args.sequences,
                max_num_batched_tokens=4096,
                gpu_memory_utilization=args.memory,
                enforce_eager=True,
                enable_prefix_caching=True,
                async_scheduling=False,
                disable_log_stats=True,
            ),
            enable_multiprocessing=False,
        )
        try:
            sample(engine, jobs, args.sequences, adapter.eos_ids, sampling, draws, cap, check)
        finally:
            engine.engine_core.shutdown()
    for split, parts in batches.items():
        lines = []
        for path, prompts, offset in parts:
            with path.open() as f:
                check(list(map(json.loads, f)), prompts, offset)
            lines.append(path.read_text())
        commit(folder / f"{split}.jsonl", "".join(lines))
