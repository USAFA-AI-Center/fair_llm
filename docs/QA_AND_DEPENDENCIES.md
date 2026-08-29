# QA and dependency workflow

Local commands and CI share the same recipes ([`Makefile`](../Makefile)).

## Commands

| Target | What it runs | CI counterpart |
|--------|--------------|----------------|
| `make qa-fast` | `git diff --check $(BASE_SHA)`, `ruff check`, `ruff format --check` | Tests / unit-tests + slim-install |
| `make qa` | `qa-fast` + `pip check` + pytest with `--cov-fail-under=85` | Tests / unit-tests |
| `make qa-security` | `uv export --locked` + `pip-audit --no-deps` with ignore baseline | Security / pip-audit |
| `make requirements` | `uv export --locked ... -o requirements.txt` | release refresh (not a CI gate) |
| `make qa-integrity` | `pip check` + `uv lock --check` + optional requirements drift | Tests: lock check only (`CHECK_REQUIREMENTS_DRIFT=0`) |
| `make package-smoke` | `python -m build --outdir <temp>` + wheel import | Tests / package-smoke |
| `make qa-deep` | `qa` + `qa-security` + `qa-integrity` + `package-smoke` | all of the above |

Defaults use `.venv` via a single `PYTHON` (then `$(PYTHON) -m ruff` etc.). On CI:

```bash
make qa PYTHON=python BASE_SHA="$BASE_SHA"
make qa-security PYTHON=python
make qa-integrity PYTHON=python CHECK_REQUIREMENTS_DRIFT=0
```

## Coverage floor

Measured on `main` @ `3f8bfcd` (2026-08-28): ~**88%** line coverage of `fairlib`
with the full unit suite. CI fails under **85%**. Do not lower the floor or add
coverage omit rules to obtain green.

## Updating dependencies

1. Edit pins in `pyproject.toml`.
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

## Research / fairness metrics

This repository is the **FAIR agent framework** (Flexible, Agnostic,
Interoperable Reasoning). It does **not** ship demographic fairness metrics.
Those QA gates are N/A here; agent, tool, RAG, and MAL behavior are covered by
the existing pytest suite under `tests/`.
