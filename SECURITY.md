# Security Policy - fair_llm

## Reporting

Report suspected vulnerabilities privately to the repository maintainers (see
[CODEOWNERS](.github/CODEOWNERS)). Do not open a public issue for exploitable
defects until a fix or coordinated disclosure plan exists.

## Agent security configuration

For agent resource permissions, see the [security configuration guide](docs/SECURITY.md)
and [threat model](docs/THREAT_MODEL.md). Capability enforcement is **opt-in by
design** for 1.0: `capability_bag=None` leaves grants unenforced, while any bag
enables default-deny and an empty `CapabilityBag()` denies every tool, path,
host, and model. Changing that default requires a major-version release.

## Dependency automation

### Dependabot version updates

Configured in [`.github/dependabot.yml`](.github/dependabot.yml):

| Ecosystem | Directory | Schedule | Open PR limit |
|-----------|-----------|----------|---------------|
| `uv` | `/` | weekly (Monday) | 10 |
| `github-actions` | `/` | weekly (Monday) | 5 |

The Python ecosystem is **`uv`** (not `pip`) so Dependabot rewrites
`pyproject.toml` and `uv.lock` together. That matches the hard
`uv lock --check` gate. `requirements.txt` is generated from `uv.lock` by
`make requirements` and is never hand-edited; refresh it at each release.
`make qa-integrity` checks it for drift locally. CI does not fail Dependabot
PRs on requirements drift (Dependabot updates the lock, not the export).

**Grouping:** `lint-and-test` (ruff, pytest*, coverage*, pip-audit, uv) and
`actions-minor-patch` reduce noise. The ML stack (`torch`, `transformers`,
`accelerate`, `datasets`, ...), model SDKs (`openai`, `anthropic`), and the
numerical stack (`numpy`, `pandas`, `scipy`, `scikit-learn`) stay **ungrouped**
so each bump is attributable.

**Not monitored (no manifest):** Docker, npm, pre-commit, Go, Rust.

### Dependabot security updates

Separate from the version-update config file. Status on this private repository
is **UNVERIFIED** unless an org admin confirms the GitHub setting is enabled.
Do not treat the presence of `dependabot.yml` as proof that security updates
are on.

### Update policy

| Class | Expectation |
|-------|-------------|
| PATCH | `make qa` green |
| MINOR | `make qa` + skim changelog |
| MAJOR | Changelog + migration notes + `make qa-deep` + human review |
| SECURITY | Expedited, still validated - never skip QA |

There is **no** Dependabot auto-merge.

## Dependency Review vs compensating control

- Workflow: [`.github/workflows/dependency-review.yml`](.github/workflows/dependency-review.yml)
- Threshold when GHAS/dependency graph works: fail on **high** or greater
- When the dependency graph is empty/unreadable (common on private repos without
  GHAS): the job records **UNAVAILABLE** and is **not** a clean bill of health
- **Hard gate:** `pip-audit` in [`.github/workflows/security.yml`](.github/workflows/security.yml)

### pip-audit ignore baseline

[`scripts/pip-audit-ignore.txt`](scripts/pip-audit-ignore.txt) lists vulnerability
IDs in the **uv.lock-resolved** `[all,test]` export (not the ambient venv).
`make qa-security` runs gitleaks + actionlint, then
`uv export --locked --extra all --extra test` and
`pip-audit -r <export> --no-deps` with the ignore file. `--locked` fails if
`uv.lock` is stale relative to `pyproject.toml`. New IDs not on that list fail
CI. Clearing debt means upgrading the package and removing the ID from the
ignore file - not expanding the ignore list casually.
Next review date: **2026-11-28**.

Ignore lines are validated by [`scripts/pip_audit_baseline.py`](scripts/pip_audit_baseline.py)
(strict ID regex; optional `ID  # package==version` attribution; argv list -
no shell metachar injection; duplicate IDs rejected). Ignore-list growth is a
CODEOWNERS diff-review decision (not a CI growth gate).

## Automated review and SAST

| Channel | Status |
|---------|--------|
| Semgrep (`.semgrep.yml`; `--error` fails on any finding) | Blocking CI job `semgrep` |
| gitleaks | Blocking CI job `gitleaks-and-actionlint` |
| actionlint | Blocking (same job) |
| bandit | Not a gate (Semgrep owns the SAST slot; `# nosec` markers are historical) |
| CodeQL / GitHub code scanning | **UNAVAILABLE** (GHAS not enabled; API 403) |
| LLM advisory reviewer in CI | **UNAVAILABLE** (no model API secret; only `PAT_TOKEN` exists) |
| LLM-assisted local review | Advisory; never a required check |

Triage vocabulary and severity: see [`docs/QA_AND_DEPENDENCIES.md`](docs/QA_AND_DEPENDENCIES.md).

Install local CLIs: `make install-security-cli` (pinned release tarballs + SHA256).

## Action pinning

Third-party Actions currently use major tags (`@v4`, `@v5`) except where a
full commit SHA is pinned (dependency-review-action). Dependabot owns bumps via
the `github-actions` ecosystem. Prefer full commit SHAs for new third-party
Actions when practical. Semgrep is installed from a pinned PyPI version in CI.

## Residual risks

- `sync-folder.yml` pushes to `fair_llm_demos` with `PAT_TOKEN` - treat that
  secret as high value; workflow is path-filtered to `demos/**` on `main` only;
  workflow `permissions: contents: read` for `GITHUB_TOKEN` (PAT still required
  for the cross-repo push)
- Branch protection / required-check attachment is maintainer UI work and may be
  **UNVERIFIED** via API for this private repo (see [#149](https://github.com/USAFA-AI-Center/fair_llm/issues/149))
- GitHub Actions job start can fail org-wide when billing/spending limits block
  runners. In that case CI checks are **UNAVAILABLE** evidence - use local
  `make qa-deep` until Actions billing is restored. Do not weaken gates to
  obtain a false green.
- CI still installs via `pip install -e ".[all,test]"` while pip-audit audits the
  locked export; `uv lock --check` limits skew, but ambient `>=` resolution can
  differ until installs use `uv sync --frozen`
- Semgrep / gitleaks configs live in the PR tree (CI checks out head). Weakening
  them (or listing a path in `.semgrepignore`) in the same PR that introduces a
  finding is intended to be mitigated by CODEOWNERS on `.semgrep.yml`,
  `.semgrepignore`, `.gitleaks.toml`, workflows, and
  `scripts/install_security_cli.sh` once branch protection enables
  "Require review from Code Owners" ([#149](https://github.com/USAFA-AI-Center/fair_llm/issues/149)).
  Until that checklist is on, CODEOWNERS is documentation of intended ownership,
  not an enforced gate - **DEFERRED (#149)**. Base-branch config fetch is not
  implemented.

## Install path vs lock and requirements

CI and `make qa*` install from `pyproject.toml` extras (`pip install -e ".[all,test]"`
or `".[test]"`). `uv.lock` is the resolved source of truth and is checked with
`uv lock --check`. A version bump or pin change must refresh `uv.lock`
(`uv lock`). `requirements.txt` is generated from `uv.lock` by
`make requirements` and refreshed at each release; never hand-edit it.
