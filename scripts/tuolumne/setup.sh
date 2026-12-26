#!/bin/bash -l
# Install into .venv with the ROCm build of PyTorch and mpi4py built for Cray MPICH.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
source scripts/tuolumne/env.sh || exit 1
set -euo pipefail

# Builds fail on Lustre, so the cache stays on the local disk.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/var/tmp/$USER/uv-cache}" UV_LINK_MODE=copy

requirements="$(mktemp)"
trap 'rm -f "$requirements"' EXIT
uv export --frozen --quiet --all-extras --no-hashes --prune torch --prune torchvision -o "$requirements"

uv venv --clear --python 3.11
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/rocm6.3
CC=mpicc uv pip install --no-binary mpi4py -r "$requirements"
