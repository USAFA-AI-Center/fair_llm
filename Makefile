# Local QA entrypoints - keep recipes identical to .github/workflows.
# Usage: make qa-fast | make qa | make qa-security | make qa-deep
#
# Defaults to .venv when present. Override on the CLI, e.g.:
#   make qa PYTHON=python

PYTHON := $(shell if test -x .venv/bin/python; then echo .venv/bin/python; else echo python3; fi)
RUFF = $(PYTHON) -m ruff
PYTEST = $(PYTHON) -m pytest
UV = $(PYTHON) -m uv
# Prefer .tools/bin from scripts/install_security_cli.sh, else PATH.
TOOLS_BIN := $(abspath .tools/bin)
GITLEAKS ?= $(shell if test -x $(TOOLS_BIN)/gitleaks; then echo $(TOOLS_BIN)/gitleaks; else echo gitleaks; fi)
ACTIONLINT ?= $(shell if test -x $(TOOLS_BIN)/actionlint; then echo $(TOOLS_BIN)/actionlint; else echo actionlint; fi)
# Prefer .tools/semgrep-venv (isolated) or PATH — never install into project .venv.
SEMGREP ?= $(shell if test -x .tools/semgrep-venv/bin/semgrep; then echo .tools/semgrep-venv/bin/semgrep; \
	elif command -v semgrep >/dev/null 2>&1; then command -v semgrep; else echo ""; fi)
COV_FAIL_UNDER ?= 85
# Whitespace/conflict check against this commit (CI: PR base). Empty = bare
# working-tree check. Override: make qa-fast BASE_SHA=<sha>
BASE_SHA ?= $(shell git merge-base HEAD origin/main 2>/dev/null)
# Local/qa-deep: 1. CI Dependabot PRs: 0 (lock updates without requirements.txt).
CHECK_REQUIREMENTS_DRIFT ?= 1

.PHONY: qa-fast qa qa-security qa-deep qa-integrity package-smoke requirements \
	qa-gitleaks qa-actionlint qa-semgrep install-security-cli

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

install-security-cli:
	bash scripts/install_security_cli.sh "$(TOOLS_BIN)"

qa-gitleaks:
	@if ! command -v $(GITLEAKS) >/dev/null 2>&1 && ! test -x "$(GITLEAKS)"; then \
		echo "gitleaks not found; run: make install-security-cli"; exit 1; \
	fi
	@if [ -n "$(BASE_SHA)" ]; then \
		$(GITLEAKS) detect --no-banner --redact --config .gitleaks.toml \
			--log-opts="$(BASE_SHA)..HEAD"; \
	else \
		# Working-tree scan of source only (avoids .venv/.tools and force-add bypass). \
		ec=0; \
		for src in fairlib tests demos scripts docs .github \
			Makefile pyproject.toml .gitleaks.toml .semgrep.yml SECURITY.md; do \
			test -e "$$src" || continue; \
			$(GITLEAKS) detect --no-banner --redact --no-git --source "$$src" \
				--config .gitleaks.toml || ec=$$?; \
		done; \
		exit $$ec; \
	fi

qa-actionlint:
	@if ! command -v $(ACTIONLINT) >/dev/null 2>&1 && ! test -x "$(ACTIONLINT)"; then \
		echo "actionlint not found; run: make install-security-cli"; exit 1; \
	fi
	$(ACTIONLINT) .github/workflows/*.yml

qa-semgrep:
	@if [ -z "$(SEMGREP)" ]; then \
		echo "semgrep not found; CI: pip install 'setuptools<81' semgrep==1.110.0; local: python -m venv .tools/semgrep-venv && .tools/semgrep-venv/bin/pip install 'setuptools<81' semgrep==1.110.0"; \
		exit 1; \
	fi
	$(SEMGREP) scan --config .semgrep.yml --error --metrics=off

# Compensating dependency gate (GHAS Dependency Review may be UNAVAILABLE).
# Audits the uv.lock-resolved [all,test] set (not the ambient environment).
# Also runs gitleaks + actionlint (install via make install-security-cli).
qa-security: qa-gitleaks qa-actionlint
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

qa-deep: qa qa-security qa-semgrep qa-integrity package-smoke
