import os


def pytest_addoption(parser):
    parser.addoption("--backend", default="fake", choices=["fake", "transformers", "vllm"])
    parser.addoption("--model", default=os.environ.get("VBL_MODEL"))
