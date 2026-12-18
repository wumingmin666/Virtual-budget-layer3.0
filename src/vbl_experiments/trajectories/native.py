"""Native vLLM execution for the shared unscored trajectory collector."""

from contextlib import contextmanager
from itertools import count

from vbl.backends.vllm import termination_options


@contextmanager
def native_requests(model, acquisition, protocol):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.llm_engine import LLMEngine

    sampling = dict(protocol["sampling"])
    sampling.update(termination_options(protocol["eos_ids"], sampling["ignore_eos"]))
    limit = acquisition["max_num_seqs"]
    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=model["path"],
            dtype=model["dtype"],
            max_model_len=model["max_model_len"],
            max_num_seqs=limit,
            max_num_batched_tokens=4096,
            gpu_memory_utilization=acquisition["memory"],
            enforce_eager=True,
            enable_prefix_caching=True,
            async_scheduling=False,
            disable_log_stats=True,
        ),
        enable_multiprocessing=False,
    )
    serial = count()

    def run(jobs):
        pending: dict[str, tuple[str, int]] = {}
        jobs = iter(jobs)
        drained = False
        while pending or not drained:
            while not drained and len(pending) < limit:
                job = next(jobs, None)
                if job is None:
                    drained = True
                    break
                sid, draw, prompt, seed = job
                rid = str(next(serial))
                pending[rid] = (sid, draw)
                engine.add_request(
                    rid,
                    {"prompt_token_ids": prompt},
                    SamplingParams(
                        **sampling,
                        seed=seed,
                        max_tokens=protocol["hard_cap"],
                        detokenize=False,
                        output_kind=RequestOutputKind.FINAL_ONLY,
                    ),
                )
            if pending:
                for result in engine.step():
                    if not result.finished:
                        continue
                    if not isinstance(result.outputs, list) or len(result.outputs) != 1:
                        raise RuntimeError("expected one native completion")
                    out = result.outputs[0]
                    key = pending.pop(result.request_id)
                    if out.finish_reason not in ("stop", "length"):
                        raise RuntimeError(f"failed native generation: {key}")
                    yield (*key, out.token_ids, out.finish_reason == "stop")

    try:
        yield run
    finally:
        engine.engine_core.shutdown()
