"""Stage a static site or a tagged release locally. No GitHub API calls."""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs/developer-site"


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def check_tag(tag):
    if sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11+ for release packaging")
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    version = project["version"]
    if not re.fullmatch(r"v\d+\.\d+\.\d+(?:(?:a|b|rc)\d+|\.dev\d+)?", tag) or tag != "v" + version:
        raise SystemExit("Expected tag v" + version)
    citation = (ROOT / "CITATION.cff").read_text().splitlines()
    if f'version: "{version}"' not in citation or "license: " + project["license"] not in citation:
        raise SystemExit("CITATION.cff version or license mismatch")
    return version


def stage_site(output):
    run(sys.executable, SITE / "sync_examples.py")
    run("git", "diff", "--exit-code", "HEAD", "--", "docs/developer-site/dist")
    files = SITE / "dist"
    tracked = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--", "docs/developer-site/dist"], cwd=ROOT
        )
        .decode()
        .split("\0")
    )
    if {ROOT / p for p in tracked if p} != set(files.iterdir()):
        raise SystemExit("Unexpected or missing site files")
    for p in files.iterdir():
        if (
            not p.is_file()
            or p.is_symlink()
            or p.suffix not in {".html", ".js", ".css", ".svg", ".woff2", ".txt"}
        ):
            raise SystemExit(f"Unexpected site asset: {p}")
    if not (files / "index.html").is_file():
        raise SystemExit("Missing site entry point")
    shutil.copytree(files, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="omit to build Pages only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error("choose a new output directory")
    version = check_tag(args.tag) if args.tag else None
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        stage_site(stage / "site")
        if not version:
            (stage / "site").rename(out)
            return
        run("git", "diff", "--exit-code", "HEAD")
        assets = stage / "assets"
        assets.mkdir()
        packages = stage / "packages"
        run("uv", "build", "--out-dir", packages)
        for suffix in ("tar.gz", "py3-none-any.whl"):
            sep = "-" if suffix.endswith(".whl") else "."
            package = packages / f"vbl_runtime-{version}{sep}{suffix}"
            if not package.is_file() or package.is_symlink():
                raise SystemExit(f"Missing package {package.name}")
            package.rename(assets / package.name)
        run(sys.executable, SITE / "export_guide.py")
        for name in ("VBL-Runtime-Guide.html", "VBL-Runtime-Site.zip"):
            shutil.copyfile(ROOT / "docs" / name, assets / name)
        files = sorted(assets.iterdir())
        if len(files) != 4 or any(not p.is_file() or p.is_symlink() for p in files):
            raise SystemExit("Unexpected release contents")
        (assets / "SHA256SUMS").write_text(
            "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files)
        )
        assets.rename(out)


if __name__ == "__main__":
    main()
