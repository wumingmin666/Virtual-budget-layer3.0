"""Reproduce batch-size sensitivity in a clean vLLM process, without VBL hooks."""

import argparse
import inspect
import json
from pathlib import Path

from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.engine.llm_engine import LLMEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert "vbl_gate" not in inspect.signature(LLMEngine.from_engine_args).parameters
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain step by step why 37 times 24 equals 888."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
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
    rows = {}
    try:
        for name, keys in (("single", ["q"]), ("two", ["a", "b"])):
            for q in keys:
                engine.add_request(
                    q,
                    {"prompt_token_ids": ids},
                    SamplingParams(n=1, seed=42, temperature=0, ignore_eos=True, max_tokens=256),
                )
            for _ in range(64):
                outputs = engine.step()
            rows[name] = list(outputs[0].outputs[0].token_ids)
            assert len(rows[name]) == 64
            for _ in range(192):
                engine.step()
            engine.step()
    finally:
        engine.engine_core.shutdown()
    rows["differences"] = [
        i for i, (x, y) in enumerate(zip(rows["single"], rows["two"], strict=True)) if x != y
    ]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
