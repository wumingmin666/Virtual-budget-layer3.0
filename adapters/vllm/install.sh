#!/usr/bin/env bash
# Install a pinned wheel and apply the VBL patch in a fresh checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
assets=${1:?Usage: bash adapters/vllm/install.sh /absolute/path/to/vllm-assets}
wheel="$assets/wheels/vllm-0.31.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"
archive="$assets/vllm-0.31.0.zip"
for path in .venv .deps/vllm .deps/vllm-clean; do
  if [[ -e "$path" || -L "$path" ]]; then
    echo "Use a fresh checkout. Existing path: $path" >&2
    exit 1
  fi
done
command -v patch >/dev/null
printf '%s  %s\n' '5176ab746f4e736c4a354a11d0620abf0a941de287cad937ac34039293ca6f5f' "$wheel" \
  '78c3845812bfbe98675740aa679ab678f1b3769db3a7c7d855c07e64fae7486a' "$archive" | sha256sum -c -
uv sync --locked --extra dev --python 3.12
mkdir -p .deps
lock=adapters/vllm/gpu-requirements.lock
grep -Ev '([+]cu129|^triton==)' "$lock" > .deps/pypi.txt
grep -E '([+]cu129|^triton==)' "$lock" > .deps/cu129.txt
uv pip install --python .venv/bin/python --no-deps -r .deps/pypi.txt
uv pip install --python .venv/bin/python --no-deps -r .deps/cu129.txt \
  --index-url https://download.pytorch.org/whl/cu129
uv pip install --python .venv/bin/python --no-deps "$wheel"
uv pip check --python .venv/bin/python
.venv/bin/python adapters/vllm/prepare_source.py --archive "$archive"
