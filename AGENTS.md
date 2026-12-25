# AGENTS.md

Rules for AI coding agents in this repo; human-facing conventions live
in [CONTRIBUTING.md](CONTRIBUTING.md), which wins on any disagreement.

## Verify before claiming

- Setup: `uv sync --all-extras`. Dependencies are pinned in `uv.lock`:
  a dependency change is a reviewable lock diff; never add a dependency
  without justification and review.
- Tests: the suite is memory-sensitive. Run the main subset first,
  then the heavy files individually:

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

  `test_gridsearch_memory.py` may be killed by the OS under memory
  pressure (SIGKILL): retry it on a quiet machine before treating a
  failure as real.
- Lint: `uvx ruff check origam`. Fix findings on the lines you touched;
  leave the pre-existing baseline alone.
- Never report success without fresh command output from the current
  session.

## The laws

- **Tests first (TDD).** No production code before a failing test has
  been observed failing. Write no more test than needed to pin the
  behavior, and no more code than needed to pass it.
- **Never weaken, skip, or delete a test** to get a green suite. If a
  test is wrong, fix it and say why in the commit message. On a red
  suite: diagnose and retry, at most three attempts per failure
  cluster, then stop and report instead of forcing green.
- **Statistical changes** get a short design brief first: what the
  paper specifies, what mgcv does as the reference. **mgcv is a
  black-box oracle only** — behavior is verified against it, never
  reimplemented from guesses.
- **Surgical diffs.** Every changed line traces to the change's
  purpose; match the file's style; do not reformat or "improve"
  unrelated code. Report defects you notice elsewhere; do not fix them
  in this change.
- No speculative flexibility — no configurability or abstractions
  beyond the change's purpose.

## The C extension twins

`origam/_kernels.c` and `origam/_kernels_py.py` are contract twins: they
change together, or not at all. The contract = the public kernel
functions: same names, same signatures, same numerics — what
`origam/tests/test_kernels.py` enforces by parametrizing over both. A
change to any of those (a new or changed kernel, a signature change,
different math) lands in both files in the same commit; a pure C-side fix
that changes no observable behavior may skip the twin, but says so in the
commit message.

After editing `_kernels.c` (or anything that changes how the extension
builds, e.g. `setup.py`), rebuild and re-verify before claiming anything:

```bash
rm -f origam/_kernels.abi3.so origam/_kernels.cpython-*.so
uv run --no-sync --with setuptools python setup.py build_ext --inplace
ORIGAM_REQUIRE_NATIVE=1 uv run --no-sync pytest origam/tests/test_kernels.py
```

A build failure is silent (`optional=True`): without the variable, the
NumPy twin keeps the suite green. `ORIGAM_REQUIRE_NATIVE=1` is what turns
that into an error.

## Workflow

- **One branch per change**, merged into `main` with `--no-ff` after
  independent review and the maintainer's ok. Do not commit directly
  to `main`, and never certify your own work: correctness, security,
  and clarity findings come from review, not self-assessment.
- **Conventional Commits** (`feat(scope): summary`, `fix:`, `docs:`,
  ...) with the issue reference in the body.
- **Never force-push, rewrite history, or bypass hooks or signing.**
- **Never push** unless the maintainer asks in the current
  instruction; `main` stays local until then.
- Commit identity: the repo-local `user.name` / `user.email`, per
  [docs/maintainer-identity.md](docs/maintainer-identity.md). Verify
  your commit's author before reporting done.

## Hard lines

- No secrets, tokens, or credentials in code, docs, or logs.
- Fail closed on error paths; no swallowed exceptions; no debug
  scaffolding in shipped code.
- Statistical claims in docs, changelog entries, and docstrings must
  match the implementation — no invented numbers, versions, or
  citations.
