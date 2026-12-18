import os


def pytest_addoption(parser):
    parser.addoption("--backend", default="fake", choices=["fake", "transformers", "vllm"])
    parser.addoption("--model", default=os.environ.get("VBL_MODEL"))
    parser.addoption(
        "--gpu-memory-utilization",
        type=float,
        default=float(os.environ.get("VBL_GPU_MEMORY_UTILIZATION", "0.3")),
    )
