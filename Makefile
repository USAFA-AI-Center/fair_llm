# Local QA entrypoints - keep recipes identical to .github/workflows.
# Usage: make qa-fast | make qa | make qa-security | make qa-deep
#
# Defaults to .venv binaries when present. Override on the CLI, e.g.:
#   make qa PYTHON=python RUFF=ruff PYTEST=pytest

PYTHON ?= $(shell if test -x .venv/bin/python; then echo .venv/bin/python; else echo python3; fi)
RUFF ?= $(shell if test -x .venv/bin/ruff; then echo .venv/bin/ruff; else echo ruff; fi)
PYTEST ?= $(shell if test -x .venv/bin/pytest; then echo .venv/bin/pytest; else echo pytest; fi)
PIP_AUDIT ?= $(shell if test -x .venv/bin/pip-audit; then echo .venv/bin/pip-audit; else echo pip-audit; fi)
COV_FAIL_UNDER ?= 85
# Range whitespace/conflict check. CI passes BASE_SHA (PR base). Locally default
# to merge-base with origin/main when that ref exists.
BASE_SHA ?= $(shell git merge-base HEAD origin/main 2>/dev/null)

.PHONY: qa-fast qa qa-security qa-deep qa-integrity package-smoke

qa-fast:
	@if [ -n "$(BASE_SHA)" ]; then \
		git diff --check $(BASE_SHA)...HEAD; \
	else \
		git diff --check HEAD; \
	fi
	$(RUFF) check fairlib/ tests/ demos/
	$(RUFF) format --check fairlib/ tests/ demos/

qa: qa-fast
	$(PYTHON) -m pip check
	$(PYTEST) tests/ -q \
		--cov=fairlib \
		--cov-report=term-missing \
		--cov-fail-under=$(COV_FAIL_UNDER)

# Compensating dependency gate (GHAS Dependency Review may be UNAVAILABLE).
# Audits the uv.lock-resolved [all,test] set (not the ambient environment).
# Ignores: security/pip-audit-ignore.txt. Optional BASE_SHA blocks ignore growth.
qa-security:
	$(PYTHON) security/run_pip_audit.py --pip-audit $(PIP_AUDIT) \
		$(if $(BASE_SHA),--baseline-ref $(BASE_SHA),)

qa-integrity:
	$(PYTHON) -m pip check
	$(PYTHON) -m uv lock --check

package-smoke:
	@set -e; \
	tmpdir=$$(mktemp -d); \
	trap 'rm -rf "$$tmpdir"' EXIT; \
	$(PYTHON) -m build --outdir "$$tmpdir/dist"; \
	$(PYTHON) -m venv "$$tmpdir/venv"; \
	"$$tmpdir/venv/bin/pip" install -q "$$tmpdir/dist"/*.whl; \
	"$$tmpdir/venv/bin/python" -c "import fairlib; print('fairlib import ok', getattr(fairlib, '__version__', 'unknown'))"

qa-deep: qa qa-security qa-integrity package-smoke
