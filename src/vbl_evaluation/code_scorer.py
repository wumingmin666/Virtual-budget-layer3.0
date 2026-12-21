"""Isolated subprocess unit-test scorer for Python code generation tasks (e.g. MBPP)."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache
from tempfile import TemporaryDirectory
from typing import Any

from vbl_tasks import AnswerResolution

from .scorers import Judgment

_MAX_STDIO_BYTES = 65_536

# Executed inside a fresh, isolated subprocess (`python -I -B -c ...`) per cache miss.
_SANDBOX_HARNESS = r"""
import builtins
import io
import json
import os
import resource
import shutil
import socket
import subprocess
import sys
import traceback

def _blocked(*_args, **_kwargs):
    raise PermissionError("operation disabled in code evaluation sandbox")

def _apply_limits(memory_limit_mb: int, cpu_seconds: int) -> None:
    mem_bytes = memory_limit_mb * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except (ValueError, OSError):
        pass
    try:
        # Leave +1s headroom above wall timeout so TimeoutExpired fires cleanly.
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds + 1, cpu_seconds + 2))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    except (ValueError, OSError):
        pass

def _install_guards() -> None:
    builtins.input = _blocked
    for attr in ("system", "popen", "fork", "forkpty", "kill", "killpg",
                 "remove", "unlink", "rmdir", "rename", "replace",
                 "execl", "execle", "execlp", "execlpe", "execv", "execve",
                 "execvp", "execvpe", "spawnl", "spawnle", "spawnv", "spawnve"):
        if hasattr(os, attr):
            setattr(os, attr, _blocked)
    shutil.rmtree = _blocked
    subprocess.Popen = _blocked
    subprocess.run = _blocked
    subprocess.call = _blocked
    subprocess.check_call = _blocked
    subprocess.check_output = _blocked
    socket.socket = _blocked

def main() -> None:
    payload = json.loads(sys.stdin.read())
    _apply_limits(int(payload["memory_limit_mb"]), int(payload["cpu_seconds"]))
    _install_guards()

    real_stdout = sys.stdout
    real_stderr = sys.stderr
    sys.stdin = io.StringIO("")
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()

    ns = {"__name__": "__main__", "__builtins__": builtins}
    status = "passed"
    try:
        setup = payload.get("setup") or ""
        if setup:
            exec(compile(setup, "<setup>", "exec"), ns)
        exec(compile(payload["code"], "<solution>", "exec"), ns)
        for idx, test in enumerate(payload["tests"]):
            exec(compile(test, f"<test_{idx}>", "exec"), ns)
    except AssertionError:
        status = "assertion_failed"
    except MemoryError:
        status = "memory_error"
    except SyntaxError:
        status = "syntax_error"
    except RecursionError:
        status = "recursion_error"
    except PermissionError:
        status = "sandbox_violation"
    except BaseException:
        status = "runtime_error"
    finally:
        sys.stdout = real_stdout
        sys.stderr = real_stderr

    real_stdout.write(json.dumps({"status": status}) + "\n")
    real_stdout.flush()

if __name__ == "__main__":
    main()
"""


def parse_code_reference(reference: str | None) -> tuple[str, tuple[str, ...]] | None:
    """Validate and unpack a JSON-encoded unit-test specification."""
    if not isinstance(reference, str) or not reference.strip():
        return None
    try:
        data: Any = json.loads(reference)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    tests = data.get("tests")
    setup = data.get("setup", "")
    if (
        not isinstance(tests, list)
        or not tests
        or not isinstance(setup, str)
        or any(not isinstance(t, str) or not t.strip() for t in tests)
    ):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            if setup.strip():
                ast.parse(setup)
            for test in tests:
                ast.parse(test)
    except (SyntaxError, ValueError):
        return None
    return setup, tuple(tests)


def _execute_in_sandbox(
    code: str,
    setup: str,
    tests: tuple[str, ...],
    timeout_seconds: float,
    memory_limit_mb: int,
) -> Judgment:
    payload = json.dumps(
        {
            "code": code,
            "setup": setup,
            "tests": list(tests),
            "memory_limit_mb": memory_limit_mb,
            "cpu_seconds": max(1, math.ceil(timeout_seconds)),
        },
        ensure_ascii=False,
    )
    env = {
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATH": os.environ.get("PATH", ""),
    }
    with TemporaryDirectory(prefix="vbl-code-eval-") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-c", _SANDBOX_HARNESS],
                input=payload,
                text=True,
                capture_output=True,
                cwd=tmpdir,
                env=env,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Judgment(False, "timeout")
        except OSError:
            return Judgment(False, "sandbox_launch_error")

    stdout = (proc.stdout or "")[-_MAX_STDIO_BYTES:].strip()
    if proc.returncode != 0:
        if proc.returncode < 0:
            return Judgment(False, f"signal_{-proc.returncode}")
        if not stdout:
            return Judgment(False, "runtime_error")
    last_line = stdout.splitlines()[-1] if stdout else ""
    try:
        result = json.loads(last_line)
    except json.JSONDecodeError:
        return Judgment(False, "sandbox_protocol_error")
    status = result.get("status")
    if status == "passed":
        return Judgment(True)
    if isinstance(status, str) and status:
        return Judgment(False, status)
    return Judgment(False, "runtime_error")


@lru_cache(maxsize=16_384)
def _cached_execute(
    code_sha: str,
    ref_sha: str,
    code: str,
    setup: str,
    tests: tuple[str, ...],
    timeout_seconds: float,
    memory_limit_mb: int,
) -> Judgment:
    del code_sha, ref_sha
    return _execute_in_sandbox(code, setup, tests, timeout_seconds, memory_limit_mb)


@dataclass(frozen=True)
class CodeExecutionScorer:
    """Deterministic, process-isolated unit-test scorer for Python code tasks."""

    timeout_seconds: float = 3.0
    memory_limit_mb: int = 1024

    def __post_init__(self) -> None:
        if (
            isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("positive finite timeout_seconds required")
        if type(self.memory_limit_mb) is not int or self.memory_limit_mb < 128:
            raise ValueError("integer memory_limit_mb >= 128 required")

    def configuration(self) -> dict[str, object]:
        return {
            "method": "code_execution",
            "timeout_seconds": float(self.timeout_seconds),
            "memory_limit_mb": self.memory_limit_mb,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        }

    def can_score_reference(self, reference: str | None) -> bool:
        return parse_code_reference(reference) is not None

    def score(self, answer: AnswerResolution, reference: str | None) -> Judgment:
        if reference is None:
            return Judgment(None, "missing_reference")
        parsed = parse_code_reference(reference)
        if parsed is None:
            return Judgment(None, "invalid_reference")
        if not answer.valid or answer.canonical is None:
            return Judgment(False, "invalid_prediction")
        code = answer.canonical
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
            if not tree.body:
                return Judgment(False, "syntax_error")
        except (SyntaxError, ValueError):
            return Judgment(False, "syntax_error")
        setup, tests = parsed
        code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
        ref_sha = hashlib.sha256(reference.encode("utf-8")).hexdigest()
        return _cached_execute(
            code_sha,
            ref_sha,
            code,
            setup,
            tests,
            float(self.timeout_seconds),
            self.memory_limit_mb,
        )
