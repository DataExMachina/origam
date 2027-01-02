# Contributing to origam

Thanks for your interest in improving origam. This document covers the
development setup, the test workflow, and the conventions the project
follows.

## Development setup

The project uses [uv](https://docs.astral.sh/uv/) for dependency and
environment management, and the full dependency resolution is tracked
in `uv.lock` — any dependency change shows up as a reviewable lock
diff.

```
git clone <your fork>
cd origam
uv sync --all-extras
uv run --no-sync pytest origam/tests -q
```

## Running the test suite

The suite is memory-sensitive. Run the main subset first, then the
heavy files individually:

```
uv run --no-sync pytest origam/tests -q \
    --ignore=origam/tests/test_perf_m3.py \
    --ignore=origam/tests/test_sparse_core.py \
    --ignore=origam/tests/test_gridsearch_memory.py \
    --ignore=origam/tests/test_benchmarks.py

# then, one at a time:
uv run --no-sync pytest origam/tests/test_sparse_core.py
uv run --no-sync pytest origam/tests/test_perf_m3.py
uv run --no-sync pytest origam/tests/test_benchmarks.py
uv run --no-sync pytest origam/tests/test_gridsearch_memory.py
```

`test_gridsearch_memory.py` is memory-hungry by design: under memory
pressure the OS may kill it (SIGKILL). Retry it on a quiet machine
before treating a failure as real.

Lint before submitting:

```
uvx ruff check origam
```

## Speed

Every pull request that changes the code is timed against its base, on one
machine and in turns. The table is in the summary of the `Speed` check, which
fails when an operation takes 25% more time or 10% more memory: fix it, or say
in the pull request why it is worth it.

To do the same on your machine, with the base in another worktree:

```
git worktree add --detach ../before main
uv sync --locked --project ../before
OPENBLAS_NUM_THREADS=1 .venv/bin/python benchmarks/compare_versions.py ../before/.venv/bin/python .venv/bin/python
```

The comparison with pyGAM is another measurement, which a maintainer starts:
see [docs/benchmarks.md](docs/benchmarks.md).

## Documentation

Zensical builds the site from `mkdocs.yml` and `docs/`:

```
uv run --no-sync zensical serve           # http://localhost:8000
uv run --no-sync zensical build --strict  # what the CI runs
```

- **Data go through matplotlib.** A figure comes from a script of
  `examples/`, which uses `examples/origam.mplstyle` and draws an effect with
  its 95% band. Run it from the root of the repository to write the figure
  again.
- **Ideas go through [Excalidraw](https://excalidraw.com).** A drawing is one
  file, `docs/figures/<name>.excalidraw.svg`: the picture and its source.
  Open it on excalidraw.com or with the Excalidraw extension of VS Code, and
  export it as SVG with the background and the embedded scene. Keep it under
  700 px wide, with texts of 20 px or more, so that a phone can show it.
- Both have a white page: `docs/assets/extra.css` turns them over on the dark
  theme.

## Conventions

- **One branch per change**, merged with `--no-ff` after review and
  the maintainer's ok. Keep commits surgical: every changed line
  should trace to the change's purpose.
- **Conventional Commits**: `feat(scope): summary`, `fix:`, `docs:`,
  `perf:`, `chore:`, with the issue number in the body.
- **Tests first (TDD)** for anything with behavior: write the test
  that pins the bug or the new contract, watch it fail, then implement.
  Statistical features get a short design brief first (what the paper
  specifies, what mgcv does as the reference behavior).
- **Never weaken, skip, or delete a test** to get a green suite. If a
  test is wrong, fix the test and say why in the commit message.
- Match the existing style of the file; do not reformat unrelated
  code.

## Reporting issues

Include:

- the origam version (`python -c "import origam; print(origam.__version__)"`),
- the full traceback,
- a minimal reproducing snippet (data generation + fit + the
  unexpected output).

## Code of conduct

By participating in this project you agree to abide by
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
