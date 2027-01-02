#!/bin/bash
# Runs the whole suite on the last commit, on Linux and with the C kernels.
#
#     bash <this folder>/linux.sh    # from the origam repo, with Docker running
set -e
git archive HEAD | docker run --rm -i -v origam-uv:/root/.cache/uv \
    ghcr.io/astral-sh/uv:python3.13-bookworm bash -ec '
mkdir /w && cd /w && tar x
uv sync -q --locked --all-extras
export OPENBLAS_NUM_THREADS=1 ORIGAM_REQUIRE_NATIVE=1
uv run --no-sync pytest -q origam/tests \
    --ignore=origam/tests/test_perf_m3.py --ignore=origam/tests/test_sparse_core.py \
    --ignore=origam/tests/test_gridsearch_memory.py --ignore=origam/tests/test_benchmarks.py
for t in sparse_core perf_m3 benchmarks gridsearch_memory; do
    uv run --no-sync pytest -q origam/tests/test_$t.py
done'
