"""Check exact token positions against independent, sequential GPU processes."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


def _generate(model, path, gpu_memory_utilization="0.3"):
    import torch

    from vbl import GenerationRequest, Grant, PoolSpec, QuerySpec, VBLRuntime
    from vbl.backends.vllm import VLLMBackend
    from vbl.models import FeatureRequest

    backend = VLLMBackend(
        model, max_model_len=2048, gpu_memory_utilization=float(gpu_memory_utilization)
    )
    prompts = ("Explain 12 + 31 step by step.", "List the colors of a rainbow. Begin with red")
    inputs = {
        str(i): backend.model_adapter.tokenizer.encode(text, add_special_tokens=False)
        for i, text in enumerate(prompts)
    }
    states = {}
    with VBLRuntime(backend) as r:
        r.create_pool(PoolSpec("p", 64))
        for q, ids in inputs.items():
            r.add_query(
                QuerySpec(q, "p", 32),
                GenerationRequest(prompt_token_ids=tuple(ids), ignore_eos=True),
            )
        for a in range(18):
            if a in (0, 1, 15, 16, 17):
                order = list(inputs)[::-1] if a % 2 else list(inputs)
                with r.observe("p", [FeatureRequest(q, a) for q in order]) as batch:
                    for q, pos, h in zip(order, batch.positions, batch.values, strict=True):
                        assert pos == len(inputs[q]) + a - 1
                        states[q, a] = h.cpu()
            if not a:
                r.apply("p", *(Grant(q, 18) for q in inputs))
            r.step()
        torch.save((inputs, states, {q: list(r.result(q).token_ids) for q in inputs}), path)


def _reference(model, path):
    import torch

    from vbl_policies.common.hidden import last_hidden, load_backbone
    from vbl_policies.common.prefix_states import boundaries

    ids, states, outputs = torch.load(path, weights_only=True)
    with torch.inference_mode():
        hf = load_backbone(model, "cuda")

        def run(seq):
            return (
                hf(torch.tensor([seq], device="cuda"), use_cache=False)
                .last_hidden_state[0]
                .cpu()
                .float()
            )

        def matches(a, b):
            return torch.cosine_similarity(a, b, 0) >= 0.999 and (a - b).abs().mean() <= 0.12

        full = {q: run(ids[q] + outputs[q]) for q in ids}
        prompts = last_hidden(hf, list(ids.values()))
        paths = [(ids[q], outputs[q]) for q in ids]
        prefixes = boundaries(hf, paths, 1).split([len(t) for _, t in paths])
        for i, q in enumerate(ids):
            assert matches(prompts[i].float(), states[q, 0].float())
            for n in (0, 1, 15, 16, 17):
                assert matches(prefixes[i][n].float(), states[q, n].float()), (q, n)
        for (q, n), row in states.items():
            end = len(ids[q]) + n
            h = row.float()
            assert h.shape == full[q][-1].shape and torch.isfinite(h).all()
            assert matches(h, run(ids[q] + outputs[q][:n])[-1]), (q, n)
            assert matches(h, full[q][end - 1]), (q, n)
            assert not matches(h, full[q][end - 2]), (q, n)
        assert not matches(states["0", 0].float(), full["1"][len(ids["1"]) - 1])


def test_exact_prefix_alignment(request, tmp_path):
    if (
        request.config.getoption("--backend") != "vllm"
        or os.getenv("VLLM_USE_V2_MODEL_RUNNER") != "0"
    ):
        pytest.skip("requires explicit vLLM V1 runner")
    gpu_mem = str(request.config.getoption("--gpu-memory-utilization"))
    with TemporaryDirectory(dir=tmp_path) as folder:
        for task in ("generate", "reference"):
            cmd = [
                sys.executable,
                __file__,
                task,
                request.config.getoption("--model"),
                str(Path(folder) / "rows.pt"),
            ]
            if task == "generate":
                cmd.append(gpu_mem)
            subprocess.run(cmd, check=True, timeout=300)


if __name__ == "__main__":
    {"generate": _generate, "reference": _reference}[sys.argv[1]](*sys.argv[2:])
