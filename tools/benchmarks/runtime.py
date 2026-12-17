"""Measure execution and lightweight counting after admission, in separate processes."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from vbl import GenerationRequest, Grant, Observation, Permit, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest


def micro():
    """Per-operation averages on the local interpreter. Excludes model execution."""
    with VBLRuntime(FakeBackend()) as runtime:
        runtime.create_pool(PoolSpec("p", 32000))
        for i in range(32):
            runtime.add_query(QuerySpec(str(i), "p", 1000), FakeRequest())
            runtime.apply("p", Grant(str(i), 1000))

        def gate():
            permit = runtime.gate.reserve("0")
            assert isinstance(permit, Permit)
            runtime.gate.settle(permit.permit_id, 1, Observation((1,)))

        durations = {}
        for name, op in (
            ("gate_pair", gate),
            ("snapshot", lambda: runtime.snapshot("p")),
            ("counts", lambda: runtime.token_counts("p")),
        ):
            start = perf_counter()
            for _ in range(1000):
                op()
            durations[name] = (perf_counter() - start) * 1000
        return durations


def worker(args):
    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    from vbl.backends.vllm import VLLMBackend
    from vbl.models import ModelAdapter

    native = args.mode.startswith("native")
    if native:
        adapter = ModelAdapter(args.model, 2048)
        engine = LLMEngine.from_engine_args(
            EngineArgs(
                model=args.model,
                dtype="bfloat16",
                max_model_len=2048,
                max_num_seqs=32,
                max_num_batched_tokens=4096,
                gpu_memory_utilization=0.45,
                enforce_eager=True,
                enable_prefix_caching=False,
                async_scheduling=False,
                disable_log_stats=True,
            ),
            enable_multiprocessing=False,
        )
    else:
        backend = VLLMBackend(args.model, max_model_len=2048)
        adapter = backend.model_adapter
        runtime = VBLRuntime(backend)
    prompt = adapter.render("Explain long multiplication in detail.")
    ids = adapter.tokenizer.encode(prompt, add_special_tokens=False)
    rows = []
    try:
        for n in (1, 8, 32):
            for trial in range(args.warmup + args.rounds):
                qids = [f"q-{j}" for j in range(n)]
                if native:
                    for qid in qids:
                        engine.add_request(
                            qid,
                            {"prompt_token_ids": ids},
                            SamplingParams(
                                n=1, temperature=0, seed=0, ignore_eos=True, max_tokens=args.tokens
                            ),
                        )
                else:
                    runtime.create_pool(PoolSpec("p", n * args.tokens))
                    for qid in qids:
                        runtime.add_query(
                            QuerySpec(qid, "p", args.tokens),
                            GenerationRequest(prompt_token_ids=tuple(ids), ignore_eos=True),
                        )
                    runtime.apply("p", *(Grant(q, args.tokens) for q in qids))
                    engine = backend._engine
                torch.cuda.synchronize()
                steps = []
                start = last = perf_counter()
                # Short equal-length prompts fit one prefill step for this matrix.
                for expected in range(1, args.tokens + 1):
                    if native:
                        outputs = engine.step()
                        counts = {o.request_id: len(o.outputs[0].token_ids) for o in outputs}
                    else:
                        runtime.step()
                        counts = runtime.token_counts("p").counts
                    assert len(counts) == n and all(k == expected for k in counts.values())
                    now = perf_counter()
                    steps.append(1000 * (now - last))
                    last = now
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                if native:
                    engine.step()
                else:
                    for qid in qids:
                        result = runtime.result(qid)
                        assert len(result.token_ids) == args.tokens and result.prefill_count == 1
                        assert result.preemptions == result.recomputed_tokens == 0
                    runtime.close_pool("p")
                    runtime.release_pool("p")
                    assert not backend._hooks.permits and not backend._hooks.pending_compute
                scheduler = engine.engine_core.engine_core.scheduler
                assert not scheduler.requests
                rows.append(
                    dict(
                        concurrency=n,
                        trial=trial,
                        warmup=trial < args.warmup,
                        tokens_per_second=n * args.tokens / elapsed,
                        ttft_ms=steps[0],
                        p95_itl_ms=statistics.quantiles(steps[1:], n=100, method="inclusive")[94],
                        kv_free=scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
                        step_ms=steps,
                    )
                )
    finally:
        if native:
            engine.engine_core.shutdown()
        else:
            runtime.shutdown()
    (args.output / f"{args.mode}.json").write_text(json.dumps(rows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("native", "vbl", "native-tail"))
    parser.add_argument("--warmup", default=1, type=int)
    parser.add_argument("--rounds", default=3, type=int)
    parser.add_argument("--tokens", default=64, type=int)
    args = parser.parse_args()
    if args.tokens < 3 or args.rounds < 1 or args.warmup < 0:
        parser.error("require tokens>=3, rounds>=1, warmup>=0")
    if args.mode:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    report = dict(
        model=args.model,
        warmup=args.warmup,
        rounds=args.rounds,
        tokens=args.tokens,
        cpu_microseconds=micro(),
        modes={},
    )
    for mode in ("native", "vbl", "native-tail"):
        source = root / ".deps" / ("vllm" if mode == "vbl" else "vllm-clean")
        env = dict(
            os.environ,
            PYTHONPATH=f"{source}:{root / 'src'}",
            OMP_NUM_THREADS="1",
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
            HF_HUB_OFFLINE="1",
        )
        with (args.output / f"{mode}.log").open("w") as log:
            subprocess.run(["nvidia-smi"], stdout=log, check=True)
            subprocess.run(
                [sys.executable, *sys.argv, "--mode", mode],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        rows = json.loads((args.output / f"{mode}.json").read_text())
        report["modes"][mode] = {}
        for n in (1, 8, 32):
            samples = [r for r in rows if not r["warmup"] and r["concurrency"] == n]
            assert len({r["kv_free"] for r in samples}) == 1
            report["modes"][mode][n] = {
                key: round(statistics.mean(r[key] for r in samples), 3)
                for key in ("tokens_per_second", "ttft_ms", "p95_itl_ms", "kv_free")
            }
    summary = json.dumps(report, indent=2)
    (args.output / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
