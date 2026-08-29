# Local QA entrypoints - keep recipes identical to .github/workflows.
# Usage: make qa-fast | make qa | make qa-security | make qa-deep
#
# Defaults to .venv when present. Override on the CLI, e.g.:
#   make qa PYTHON=python

PYTHON := $(shell if test -x .venv/bin/python; then echo .venv/bin/python; else echo python3; fi)
RUFF = $(PYTHON) -m ruff
PYTEST = $(PYTHON) -m pytest
UV = $(PYTHON) -m uv
COV_FAIL_UNDER ?= 85
# Whitespace/conflict check against this commit (CI: PR base). Empty = bare
# working-tree check. Override: make qa-fast BASE_SHA=<sha>
BASE_SHA ?= $(shell git merge-base HEAD origin/main 2>/dev/null)
# Local/qa-deep: 1. CI Dependabot PRs: 0 (lock updates without requirements.txt).
CHECK_REQUIREMENTS_DRIFT ?= 1

.PHONY: qa-fast qa qa-security qa-deep qa-integrity package-smoke requirements

qa-fast:
	git diff --check $(BASE_SHA)
	$(RUFF) check fairlib/ tests/ demos/ scripts/
	$(RUFF) format --check fairlib/ tests/ demos/ scripts/

qa: qa-fast
	$(PYTHON) -m pip check
	$(PYTEST) tests/ -q \
		--cov=fairlib \
		--cov-report=term-missing \
		--cov-fail-under=$(COV_FAIL_UNDER)

# Compensating dependency gate (GHAS Dependency Review may be UNAVAILABLE).
# Audits the uv.lock-resolved [all,test] set (not the ambient environment).
# Ignores: scripts/pip-audit-ignore.txt (growth reviewed on the PR diff).
qa-security:
	$(PYTHON) scripts/pip_audit_baseline.py

requirements:
	$(UV) export --locked --extra all --extra test --no-emit-project \
		--no-hashes --no-annotate -o requirements.txt

qa-integrity:
	$(PYTHON) -m pip check
	$(UV) lock --check
	@if [ "$(CHECK_REQUIREMENTS_DRIFT)" = "1" ]; then \
		tmpdir=$$(mktemp -d); \
		trap 'rm -rf "$$tmpdir"' EXIT; \
		$(UV) export --locked --extra all --extra test --no-emit-project \
			--no-hashes --no-annotate -o "$$tmpdir/requirements.txt"; \
		diff -u -I '^#' requirements.txt "$$tmpdir/requirements.txt"; \
	fi

package-smoke:
	@set -e; \
	tmpdir=$$(mktemp -d); \
	trap 'rm -rf "$$tmpdir"' EXIT; \
	$(PYTHON) -m build --outdir "$$tmpdir/dist"; \
	$(PYTHON) -m venv "$$tmpdir/venv"; \
	"$$tmpdir/venv/bin/pip" install -q "$$tmpdir/dist"/*.whl; \
	"$$tmpdir/venv/bin/python" -c "import fairlib; print('fairlib import ok', getattr(fairlib, '__version__', 'unknown'))"

qa-deep: qa qa-security qa-integrity package-smoke
