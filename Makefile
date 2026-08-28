# Local QA entrypoints — keep recipes identical to .github/workflows.
# Usage: make qa-fast | make qa | make qa-security | make qa-deep
#
# Prefer the project venv when present:
#   make qa PYTHON=.venv/bin/python RUFF=.venv/bin/ruff PYTEST=.venv/bin/pytest

PYTHON ?= python3
RUFF ?= ruff
PYTEST ?= pytest
PIP_AUDIT ?= pip-audit
COV_FAIL_UNDER ?= 85

.PHONY: qa-fast qa qa-security qa-deep qa-integrity package-smoke

qa-fast:
	git diff --check
	$(RUFF) check fairlib/ tests/ demos/
	$(RUFF) format --check fairlib/ tests/ demos/

qa: qa-fast
	$(PYTHON) -m pip check
	$(PYTEST) tests/ -q \
		--cov=fairlib \
		--cov-report=term-missing \
		--cov-fail-under=$(COV_FAIL_UNDER)

# Compensating dependency gate (GHAS Dependency Review may be UNAVAILABLE).
# Ignores are the documented pre-existing baseline in security/pip-audit-ignore.txt.
qa-security:
	@ignores=""; \
	while IFS= read -r id || [ -n "$$id" ]; do \
		case "$$id" in ''|\#*) continue ;; esac; \
		ignores="$$ignores --ignore-vuln $$id"; \
	done < security/pip-audit-ignore.txt; \
	$(PIP_AUDIT) $$ignores

qa-integrity:
	$(PYTHON) -m pip check
	@if command -v uv >/dev/null 2>&1; then \
		uv lock --check; \
	else \
		echo "uv lock --check: SKIPPED (uv not installed)"; \
	fi

package-smoke:
	$(PYTHON) -m build
	@tmpdir=$$(mktemp -d); \
	$(PYTHON) -m venv "$$tmpdir/venv"; \
	"$$tmpdir/venv/bin/pip" install -q dist/*.whl; \
	"$$tmpdir/venv/bin/python" -c "import fairlib; print('fairlib import ok', getattr(fairlib, '__version__', 'unknown'))"; \
	rm -rf "$$tmpdir"

qa-deep: qa qa-security qa-integrity package-smoke
