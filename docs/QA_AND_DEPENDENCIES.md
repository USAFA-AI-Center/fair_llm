<NOT_REVIEWED>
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
| `make build-constraints` | `release_checks.py build-constraints`: the `[build-system]` requirements pinned to their `uv.lock` versions with every lock hash, into `build-constraints.txt` | release refresh (not a CI gate) |
| `make qa-integrity` | `uv lock --check` + optional drift of `requirements.txt` and `build-constraints.txt` against `uv.lock` | Tests: lock check only (`CHECK_REQUIREMENTS_DRIFT=0`); Release build: both drifts |
| `make package-smoke` | The sdist and the wheel in `DIST=<dir>` (the release workflow passes the files it built), or, with `DIST` empty, both built by `uv build --build-constraints build-constraints.txt --require-hashes` + `twine check --strict` on both + the wheel and the sdist each installed into a clean venv + `fairlib/py.typed` in the wheel + `pyright --verifytypes fairlib` on the installed wheel (fails without the marker, and fails when type completeness falls below the committed floor in `scripts/pyright-floor.txt` via `pyright_baseline.py check-verifytypes --floor`) + the evaluation data (`routes.yml` and the fixtures) in the wheel and in the sdist install + the isolation escape suite against the installed wheel | Tests / `package-smoke`; Release build / `build` |
| `make qa-standalone` | The security tests (`tests/modules/security`) under a uv-managed CPython 3.13 (`STANDALONE_PYTHON`), with the base, the `openai` extra and the `test` extra at their `uv.lock` versions, checked against the lock's hashes, run from a copy of the working tree | Tests / `standalone-security` |
| `make qa-deep` | `qa` + `qa-security` + `qa-semgrep` + `qa-integrity` + `package-smoke` + `qa-standalone` | all of the above |

Defaults use `.venv` via a single `PYTHON` (then `$(PYTHON) -m ruff` etc.). On CI:

```bash
uv sync --frozen --extra all --extra test   # the lock, into .venv
make qa PYTHON=.venv/bin/python BASE_SHA="$BASE_SHA"
make install-security-cli
make qa-gitleaks qa-actionlint BASE_SHA="$BASE_SHA"
.venv/bin/python scripts/pip_audit_baseline.py   # pip-audit and uv from the lock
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
  checked against the lock's hashes, no `[test]` extra), checks that numpy,
  PIL, sympy and openai are absent, and runs the test files marked `slim` with
  pytest alone.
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
- Every job that runs uv in any form (the `uv` command, `python -m uv`, a
  `make` target whose recipe calls uv, or a script that runs the uv module,
  such as `scripts/pip_audit_baseline.py`) installs it with the SHA-pinned
  `astral-sh/setup-uv` step at the version `uv.lock` records. No job installs
  uv, or an extra that declares it, with `pip install`; the `pip-audit` job
  takes pip-audit and uv from the lock (`uv sync --frozen --extra all --extra
  test`).
- Every checkout but one sets `persist-credentials: false`, so no later step
  reads the job token from the git configuration; the release build passes
  the read-only job token to its tag and `main` fetches for that step alone.
  The one exception is the demo sync's target checkout, whose push uses the
  credential it was checked out with.
- A pull request run, and a run for a push to a branch other than `main`, is
  cancelled by the next push to the same head; a run for `main`, a tag or a
  manual run is never cancelled, so every commit on `main` keeps a completed
  run. Each workflow's concurrency group starts with its own name.

`security.yml` does **not** call `make qa-security` as one job: it runs
`gitleaks-and-actionlint` (`make qa-gitleaks qa-actionlint BASE_SHA=...`) and
`pip-audit` (`.venv/bin/python scripts/pip_audit_baseline.py` after a
`uv sync --frozen` of the lock) separately. Pass
`BASE_SHA` so gitleaks uses the PR-base history scan; an empty `BASE_SHA`
falls back to the local `--no-git` tree scan (a different scan).

## Review channels (blocking vs advisory)

| Channel | Blocking? | Notes |
|---------|-----------|-------|
| Tests (`make qa`, package-smoke, slim-install) | Yes | Correctness |
| Security / pip-audit | Yes | Locked export; ignore baseline CODEOWNERS-reviewed, each entry with its own `expires=YYYY-MM-DD` date; the gate fails on an uncovered finding, a passed, missing, malformed or doubled `expires=`, and an ignore id pip-audit no longer reports (stale) |
| Security / gitleaks-and-actionlint | Yes | Secrets + workflow lint |
| Semgrep | Yes | Focused `.semgrep.yml` ERROR rules |
| Dependency Review | Yes, when GitHub's dependency graph is readable | On a pull request to `main` it fails on a change that adds a dependency with an advisory of high severity or above; where the graph is empty or unreadable it records UNAVAILABLE in the run summary and exits 0, which is not a clean result, and pip-audit is the blocking audit |

Demographic fairness / protected-attribute metric suites are **N/A** here
(FAIR = Flexible, Agnostic, Interoperable Reasoning agent framework). Agent,
tool, RAG, and MAL behavior are covered by the existing pytest suite under
`tests/`.

### Triage vocabulary

Use exactly: **FIXED** (with commit SHA), **DEFERRED** (with issue ref), **DISPUTED** (with evidence), **FALSE POSITIVE** (with reason / rule tune), **DUPLICATE** (of finding).

Severity: **BLOCKER** / **MAJOR** / **MINOR** / **INFO**.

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

`make qa` fails when line coverage of `fairlib` under the full unit suite is
below **85%** (`COV_FAIL_UNDER` in the `Makefile`). Do not lower the floor or
add coverage omit rules to obtain green.

## Updating dependencies

1. Edit the ranges in `pyproject.toml`: every requirement has a floor the suite
   was proven on, and an upper bound only where
   `tests/test_dependency_declarations.py` allows one. The exact versions live
   in `uv.lock`. A floor is a compatibility floor, not a security floor: it can
   admit a version with a known advisory. The secure set is `uv.lock`, which CI
   installs (`uv sync --frozen`) and pip-audit checks.
2. Refresh `uv.lock` (`uv lock`) whenever you change the resolved set or bump
   the package version - a version bump without a lock refresh fails
   `uv lock --check`.
3. At release (or when publishing the export): `make requirements
   build-constraints` so `requirements.txt` matches the locked `[all,test]` set
   and `build-constraints.txt` the locked build backend. Never hand-edit
   either; the release workflow refuses a tag whose files have drifted.
4. Run `make qa` (and `make qa-security` for security-sensitive bumps).
5. For majors of torch / transformers / provider SDKs / numpy stack: run
   `make qa-deep` and read the upstream migration notes before merge.

CI installs **`uv.lock`** (`uv sync --frozen`), never `requirements.txt`; the
two resolution legs resolve the `pyproject.toml` ranges instead. `uv.lock` is
authoritative between releases; `make qa-integrity` locally fails if a
committed export has drifted.

## The release build workflow

`.github/workflows/publish.yml` runs on a pushed tag `v*` and on nothing else.
Its token reads only (`permissions: {}` at the top, `contents: read` and
`actions: read` on its one job, `build`). It holds no publish job, no job
requests an OIDC token, it names no environment and reads no secret: nothing
in it can upload to PyPI. Before it builds it refuses:

- a lightweight tag, or a tag that does not point at the run's commit;
- a commit that is not on `main`;
- a tag other than `v` plus the PEP 440-normalized version in
  `pyproject.toml` (`release_checks.py tag-version`), so a release-candidate
  tag names a release-candidate version;
- a commit whose latest completed push-to-`main` run of the Tests workflow
  did not succeed, or that has none (`release_checks.py ci-green`); a pull
  request run is never accepted in its place;
- drift between `uv.lock` and `requirements.txt` or `build-constraints.txt`.

It then builds the sdist and the wheel once, with the build backend pinned by
hash (`uv build --build-constraints build-constraints.txt --require-hashes`),
runs `make package-smoke DIST=dist` on those same files, writes their SHA-256
sums to the run summary and uploads them as the one artifact `dist`. No
Actions cache is read or written.

These are mistake guards, not a gate: whoever can push a tag can change the
workflow file at that tag. The workflow gains a publish job (PyPI trusted
publishing) only once the tags it runs on are protected. Until then the
maintainer uploads a release, either from a local build with the same pinned
backend or from this workflow's artifact after checking the run's provenance
(its event, ref and head SHA against the tag's commit, and that it ran
`.github/workflows/publish.yml`).

## Dependency automation

Dependabot opens weekly pull requests (`.github/dependabot.yml` in the repository):

| Ecosystem | Directory | Schedule | Open pull request limit |
|-----------|-----------|----------|-------------------------|
| `uv` | `/` | weekly (Monday) | 10 |
| `github-actions` | `/` | weekly (Monday) | 5 |

The Python ecosystem is `uv`, so an update rewrites `pyproject.toml` and
`uv.lock` together and `uv lock --check` stays green. Dependabot does not
regenerate `requirements.txt` or `build-constraints.txt`, so the Tests
workflow checks the lock alone (`CHECK_REQUIREMENTS_DRIFT=0`) and the exports
are refreshed at release. The `lint-and-test` group (ruff, pytest and its
plugins, coverage, pip-audit, uv) and the `actions-minor-patch` group reduce
noise; the ML stack (torch, transformers, accelerate), the model SDKs and the
numerical stack stay ungrouped so each update is attributable. Nothing is
merged automatically.

| Update | Expectation |
|--------|-------------|
| Patch | `make qa` green |
| Minor | `make qa`, and the upstream changelog read |
| Major | the upstream migration notes read, `make qa-deep`, a migration note in our changelog when users are affected, human review |
| Security | expedited, still through every gate |

### pip-audit baseline

`scripts/pip-audit-ignore.txt` in the repository lists the
advisory ids a live audit of the locked `[all,test]` export reports and that
the lock cannot clear yet (no fixed release, or an upgrade that is its own
change), each with the locked package it applies to and its own
`expires=YYYY-MM-DD` date.
`scripts/pip_audit_baseline.py` runs
`uv export --locked --extra all --extra test` and `pip-audit -r <export>
--no-deps` with that file, and fails on a new advisory, on an entry whose date
has passed, is missing, malformed or doubled, and on an entry the audit no
longer reports. Clearing an entry means upgrading the package and deleting the
line, not extending the date.

### Static analysis

| Check | Where | Blocking |
|-------|-------|----------|
| Semgrep (`.semgrep.yml`, `--error` fails on any finding) | Semgrep workflow | Yes |
| gitleaks (secrets) | Security workflow | Yes |
| actionlint (workflow lint) | Security workflow | Yes |
| pip-audit (locked dependencies) | Security workflow | Yes |

`make install-security-cli` installs gitleaks and actionlint from pinned
release archives checked against their SHA-256 sums.

If GitHub Actions cannot run, the same recipes run locally: `make qa-deep`
runs every gate above.
