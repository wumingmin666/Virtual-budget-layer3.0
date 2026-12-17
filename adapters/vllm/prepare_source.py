"""Apply the pinned patch to a verified release archive in the current project."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SOURCE_SHA = "78c3845812bfbe98675740aa679ab678f1b3769db3a7c7d855c07e64fae7486a"
ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("vllm-0.31.0.patch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    archive = parser.parse_args().archive
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("expected the pinned vLLM v0.31.0 release ZIP")
    wheel = metadata.distribution("vllm")
    binaries = Path(str(wheel.locate_file("vllm"))).resolve()
    if wheel.version != "0.31.0+cu129" or not binaries.is_relative_to((ROOT / ".venv").resolve()):
        raise ValueError("install the pinned vLLM +cu129 wheel in this project's .venv")
    deps = ROOT / ".deps"
    deps.mkdir(exist_ok=True)
    info = dict(
        source_sha256=SOURCE_SHA,
        patch_sha256=hashlib.sha256(PATCH.read_bytes()).hexdigest(),
        wheel=wheel.version,
        python=sys.executable,
    )
    for name in ("vllm", "vllm-clean"):
        if (deps / name).exists():
            raise FileExistsError(f"refusing to replace {deps / name}")
    with tempfile.TemporaryDirectory(dir=deps) as work:
        clean = Path(work) / "vllm-clean"
        patched = Path(work) / "vllm"
        with zipfile.ZipFile(archive) as src:
            for member in src.infolist():
                parts = Path(member.filename).parts[1:]
                if not parts or member.is_dir():
                    continue
                if ".." in parts or Path(*parts).is_absolute():
                    raise ValueError("invalid source path")
                dest = clean.joinpath(*parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with src.open(member) as data, dest.open("wb") as out:
                    shutil.copyfileobj(data, out)
        for binary in binaries.rglob("*.so*"):
            target = clean / "vllm" / binary.relative_to(binaries)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(binary)
        shutil.copy2(binaries / "_version.py", clean / "vllm/_version.py")
        shutil.copytree(clean, patched, symlinks=True)
        subprocess.run(
            ["patch", "-p1", "--batch", "--fuzz=0", "-i", str(PATCH.resolve())],
            cwd=patched,
            check=True,
        )
        for line in PATCH.read_text().splitlines():
            if line.startswith("+++ b/vllm/"):
                with (patched / line[6:]).open("a", encoding="utf-8") as modified:
                    modified.write(
                        "\n# Modified by VBL Runtime for budget control and observation.\n"
                    )
        clean.rename(deps / clean.name)
        patched.rename(deps / patched.name)
        (deps / "source-manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
