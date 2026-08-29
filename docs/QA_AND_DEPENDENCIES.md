# QA and dependency workflow

Local commands and CI share the same recipes ([`Makefile`](../Makefile)).

## Commands

| Target | What it runs | CI counterpart |
|--------|--------------|----------------|
| `make qa-fast` | `git diff --check`, `ruff check`, `ruff format --check` | Tests / unit-tests + slim-install |
| `make qa` | `qa-fast` + `pip check` + pytest with `--cov-fail-under=85` | Tests / unit-tests |
| `make qa-security` | `uv export --locked` + `pip-audit --no-deps` with ignore baseline | Security / pip-audit |
| `make qa-integrity` | `pip check` + `python -m uv lock --check` (required) | Tests / qa-integrity |
| `make package-smoke` | `python -m build --outdir <temp>` + wheel import | Tests / package-smoke |
| `make qa-deep` | `qa` + `qa-security` + `qa-integrity` + `package-smoke` | all of the above |

Defaults use `.venv/bin/*` when that venv exists. On CI runners:

```bash
make qa PYTHON=python RUFF=ruff PYTEST=pytest
make qa-security PYTHON=python PIP_AUDIT=pip-audit
```

## Coverage floor

Measured on `main` @ `3f8bfcd` (2026-08-28): ~**88%** line coverage of `fairlib`
with the full unit suite. CI fails under **85%**. Do not lower the floor or add
coverage omit rules to obtain green.

## Updating dependencies

1. Edit pins in `pyproject.toml` (and refresh `requirements.txt` if you still
   publish that mirror).
2. Refresh `uv.lock` (`uv lock`) whenever you change the resolved set or bump
   the package version - a version bump without a lock refresh fails
   `uv lock --check`.
3. Run `make qa` (and `make qa-security` for security-sensitive bumps).
4. For majors of torch / transformers / provider SDKs / numpy stack: run
   `make qa-deep` and read the upstream migration notes before merge.

CI installs from **pyproject extras**, not by reading `requirements.txt`. Keep
the lockfile and the mirror consistent after pin changes.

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
