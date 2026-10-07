# QA and dependency workflow

Local commands and CI share the same recipes ([`Makefile`](../Makefile)).

## Commands

| Target | What it runs | CI counterpart |
|--------|--------------|----------------|
| `make qa-fast` | `git diff --check $(BASE_SHA)`, `ruff check`, `ruff format --check` | Tests / `unit-tests` (inside `make qa`) |
| `make qa-types` | pyright (standard mode) on `fairlib/` against `scripts/pyright-baseline.txt` (see Type gate) | Tests / `unit-tests` (inside `make qa`) |
| `make qa` | `qa-fast` + `qa-types` + `pip check` + pytest with `--cov-fail-under=85` | Tests / `unit-tests` |
| `make install-security-cli` | Pinned checksummed gitleaks + actionlint into `.tools/bin` | Security / `gitleaks-and-actionlint` |
| `make qa-gitleaks` | `gitleaks detect --redact` (history scan when `BASE_SHA` set; the whole git history with `GITLEAKS_FULL_HISTORY=1`, which a manual `workflow_dispatch` security run uses) | Security / `gitleaks-and-actionlint` |
| `make qa-actionlint` | `actionlint` on `.github/workflows` | Security / `gitleaks-and-actionlint` |
| `make qa-semgrep` | `semgrep scan --config .semgrep.yml --error` | Semgrep / `semgrep` |
| `make qa-security` | gitleaks + actionlint + locked `pip-audit` (local composite) | See Security jobs below (CI splits this) |
| `make requirements` | `uv export --locked ... -o requirements.txt` | release refresh (not a CI gate) |
| `make qa-integrity` | `uv lock --check` + optional requirements drift | Tests: lock check only (`CHECK_REQUIREMENTS_DRIFT=0`) |
| `make package-smoke` | `python -m build --outdir <temp>` + wheel import in a clean venv + `fairlib/py.typed` in the wheel + `pyright --verifytypes fairlib` on the installed wheel (fails without the marker, and fails when type completeness falls below the committed floor in `scripts/pyright-floor.txt` via `pyright_baseline.py check-verifytypes --floor`) + the evaluation data (`routes.yml` and the fixtures) in the wheel | Tests / `package-smoke` |
| `make qa-deep` | `qa` + `qa-security` + `qa-semgrep` + `qa-integrity` + `package-smoke` | all of the above |

Defaults use `.venv` via a single `PYTHON` (then `$(PYTHON) -m ruff` etc.). On CI:

```bash
uv sync --frozen --extra all --extra test   # the lock, into .venv
make qa PYTHON=.venv/bin/python BASE_SHA="$BASE_SHA"
make install-security-cli
make qa-gitleaks qa-actionlint BASE_SHA="$BASE_SHA"
python scripts/pip_audit_baseline.py
make qa-semgrep PYTHON=python   # after pip install semgrep==1.110.0
make qa-integrity PYTHON=.venv/bin/python CHECK_REQUIREMENTS_DRIFT=0
```

### The Tests workflow

| Event | Runs |
|-------|------|
| Pull request whose base is `main`, push to `main`, manual run | full: `unit-tests`, `slim-install-tests` and `package-smoke` on Python 3.11, 3.12, 3.13 and 3.14, one `extra-<name>` job per extra, the two resolution legs, `standalone-security` |
| Push to any other branch | light: `unit-tests`, `slim-install-tests` and `package-smoke` on 3.11 and 3.14 |
| Tag | nothing (the release workflow reads the push-to-`main` run of the tagged commit) |

- `unit-tests` and `package-smoke` install `uv.lock` with `uv sync --frozen`.
- `slim-install-tests` installs the base and pytest alone (locked versions,
  no `[test]` extra), checks that numpy, PIL, sympy and openai are absent, and
  runs the test files marked `slim` with pytest alone.
- `extra-<name>` (Python 3.12) installs that extra and `[test]` from the lock,
  runs `scripts/import_walk.py --require <name>` (every fairlib module imports,
  or raises `MissingExtraError` naming an extra the environment does not
  install), then that extra's tests.
- `resolution-lowest-direct` (3.11) and `resolution-highest` (3.14) resolve
  the declared ranges from `pyproject.toml` with `uv pip install --resolution`,
  not from the lock, and run the suite.
- Every job runs on `ubuntu-24.04`, and every Action is pinned by commit SHA
  with its version in a comment (Dependabot's `github-actions` ecosystem
  updates both).
- A pull request run, and a run for a push to a branch other than `main`, is
  cancelled by the next push to the same head; a run for `main`, a tag or a
  manual run is never cancelled, so every commit on `main` keeps a completed
  run. Each workflow's concurrency group starts with its own name.

`security.yml` does **not** call `make qa-security` as one job: it runs
`gitleaks-and-actionlint` (`make qa-gitleaks qa-actionlint BASE_SHA=...`) and
`pip-audit` (`python scripts/pip_audit_baseline.py`) separately. Pass
`BASE_SHA` so gitleaks uses the PR-base history scan; an empty `BASE_SHA`
falls back to the local `--no-git` tree scan (a different scan).

## Review channels (blocking vs advisory)

| Channel | Blocking? | Notes |
|---------|-----------|-------|
| Tests (`make qa`, package-smoke, slim-install) | Yes | Correctness |
| Security / pip-audit | Yes | Locked export; ignore baseline CODEOWNERS-reviewed, each entry with its own `expires=YYYY-MM-DD` date; the gate fails on an uncovered finding, a passed, missing, malformed or doubled `expires=`, and an ignore id pip-audit no longer reports (stale) |
| Security / gitleaks-and-actionlint | Yes | Secrets + workflow lint |
| Semgrep | Yes | Focused `.semgrep.yml` ERROR rules |
| Dependency Review | When GHAS graph works; else UNAVAILABLE | Compensated by pip-audit |
| LLM-assisted local review | Advisory only | Never a required CI check; no LLM API secret in this repo |
| CodeQL | UNAVAILABLE | Needs GitHub Advanced Security on this private repo |

Demographic fairness / protected-attribute metric suites are **N/A** here
(FAIR = Flexible, Agnostic, Interoperable Reasoning agent framework). Agent,
tool, RAG, and MAL behavior are covered by the existing pytest suite under
`tests/`.

### Triage vocabulary

Use exactly: **FIXED** (with commit SHA), **DEFERRED** (with issue ref), **DISPUTED** (with evidence), **FALSE POSITIVE** (with reason / rule tune), **DUPLICATE** (of finding).

Severity: **BLOCKER** / **MAJOR** / **MINOR** / **INFO**.

### Branch protection checklist (maintainer UI - often UNVERIFIED via API)

Require these check names (exactly), approvals >= 1 with CODEOWNERS, dismiss stale reviews, require up-to-date branch:

- `unit-tests`
- `slim-install-tests`
- `package-smoke`
- `pip-audit`
- `gitleaks-and-actionlint`
- `semgrep`
- `Dependency Review (GHAS or UNAVAILABLE)` (honesty path; still require Security)

Do **not** require any LLM / advisory-only job.

Tracked: [#149](https://github.com/USAFA-AI-Center/fair_llm/issues/149).

## Type gate

`make qa-types` runs pyright in standard mode (the `[tool.pyright]` table in
`pyproject.toml`: `fairlib/`, Python 3.11) through
`scripts/pyright_baseline.py`, with the interpreter `make` uses, and compares
its errors with the committed `scripts/pyright-baseline.txt`. Each entry is a
count plus the file, rule and message, without line numbers, so moving code
does not change it.

The gate fails when:

- a new error appears, or an entry's count grows (new debt: fix it);
- an entry's error is gone or its count shrinks (a fix the file has not
  recorded: run `python scripts/pyright_baseline.py --update` and commit the
  smaller file);
- any error sits in `fairlib/core/interfaces/` or `fairlib/__init__.py`, which
  stay at zero whatever the file says.

`--update` records fixes only. Recording a new error takes
`--update --accept-new`, so baseline growth is a visible diff in review.
Exit code 2 means pyright produced no usable report or the baseline file is
missing or malformed.

The baseline holds no entries: `fairlib/` type-checks clean, so every pyright
error is new and fails the gate.

The gate needs the `[all,test]` install. An optional SDK is imported for the
type checker under `if TYPE_CHECKING:`, beside the runtime guard that lets
fairlib import without it, so a package missing from the environment is an
unresolved-import error rather than a quiet change in inferred types; the slim
CI job does not run the gate for that reason. A pyright or dependency bump
that moves diagnostics is fixed in the same PR.

`typings/` is pyright's stub directory. `typings/faiss/__init__.pyi` records
the part of faiss that fairlib calls, with the signatures a caller gets at
runtime: faiss ships no type information, and it replaces `add_with_ids` and
`search` on its generated classes when it is imported, so its source shows
signatures no caller can use. A new faiss call adds its signature to the stub.

## Coverage floor

Measured on `main` @ `3f8bfcd` (2026-08-28): ~**88%** line coverage of `fairlib`
with the full unit suite. CI fails under **85%**. Do not lower the floor or add
coverage omit rules to obtain green.

## Updating dependencies

1. Edit the ranges in `pyproject.toml`: every requirement has a floor the suite
   was proven on, and an upper bound only where
   `tests/test_dependency_declarations.py` allows one. The exact versions live
   in `uv.lock`.
2. Refresh `uv.lock` (`uv lock`) whenever you change the resolved set or bump
   the package version - a version bump without a lock refresh fails
   `uv lock --check`.
3. At release (or when publishing the export): `make requirements` so
   `requirements.txt` matches the locked `[all,test]` set. Never hand-edit it.
4. Run `make qa` (and `make qa-security` for security-sensitive bumps).
5. For majors of torch / transformers / provider SDKs / numpy stack: run
   `make qa-deep` and read the upstream migration notes before merge.

CI installs from **pyproject extras**, not by reading `requirements.txt`.
`uv.lock` is authoritative between releases; `make qa-integrity` locally
fails if the committed export has drifted.

Dependabot opens weekly PRs for the **`uv`** and **`github-actions`** ecosystems
(so `pyproject.toml` and `uv.lock` stay in sync). See
[`SECURITY.md`](../SECURITY.md) for grouping, major policy, and the
UNAVAILABLE Dependency Review path.

If GitHub Actions jobs fail to start (billing/spending limit), treat CI as
**UNAVAILABLE** and rely on local `make qa-deep` until runners work again.
