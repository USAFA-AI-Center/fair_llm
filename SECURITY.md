# Security Policy — fair_llm

## Reporting

Report suspected vulnerabilities privately to the repository maintainers (see
[CODEOWNERS](.github/CODEOWNERS)). Do not open a public issue for exploitable
defects until a fix or coordinated disclosure plan exists.

## Dependency automation

### Dependabot version updates

Configured in [`.github/dependabot.yml`](.github/dependabot.yml):

| Ecosystem | Directory | Schedule | Open PR limit |
|-----------|-----------|----------|---------------|
| `pip` | `/` | weekly (Monday) | 10 |
| `github-actions` | `/` | weekly (Monday) | 5 |

**Grouping:** `lint-and-test` (ruff, pytest*, coverage*, pip-audit) and
`actions-minor-patch` reduce noise. The ML stack (`torch`, `transformers`,
`accelerate`, `datasets`, …), model SDKs (`openai`, `anthropic`), and the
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
| SECURITY | Expedited, still validated — never skip QA |

There is **no** Dependabot auto-merge.

## Dependency Review vs compensating control

- Workflow: [`.github/workflows/dependency-review.yml`](.github/workflows/dependency-review.yml)
- Threshold when GHAS/dependency graph works: fail on **high** or greater
- When the dependency graph is empty/unreadable (common on private repos without
  GHAS): the job records **UNAVAILABLE** and is **not** a clean bill of health
- **Hard gate:** `pip-audit` in [`.github/workflows/security.yml`](.github/workflows/security.yml)
  via `make qa-security`

### pip-audit ignore baseline

[`security/pip-audit-ignore.txt`](security/pip-audit-ignore.txt) lists vulnerability
IDs present on `main` at the QA-pipeline baseline (`fair-llm==0.6.2`, `[all,test]`).
New IDs not on that list fail CI. Clearing debt means upgrading the package and
removing the ID from the ignore file — not expanding the ignore list casually.
Next review date: **2026-11-28**.

Ignore lines are validated by [`security/run_pip_audit.py`](security/run_pip_audit.py)
(strict ID regex; argv list — no shell metachar injection). On PRs, CI also fails
if the ignore file **gains** IDs relative to the PR base SHA (growth requires a
deliberate follow-up after upgrading, not a same-PR suppress). Local
`make qa-security` skips the growth check for convenience.

## Action pinning

Third-party Actions currently use major tags (`@v4`, `@v5`). Dependabot owns
bumps via the `github-actions` ecosystem. Prefer full commit SHAs for new
third-party Actions when practical.

## Residual risks

- `sync-folder.yml` pushes to `fair_llm_demos` with `PAT_TOKEN` — treat that
  secret as high value; workflow is path-filtered to `demos/**` on `main` only;
  workflow `permissions: contents: read` for `GITHUB_TOKEN` (PAT still required
  for the cross-repo push)
- Branch protection / required-check attachment is maintainer UI work and may be
  **UNVERIFIED** via API for this private repo
- GitHub Actions job start can fail org-wide when billing/spending limits block
  runners. In that case CI checks are **UNAVAILABLE** evidence — use local
  `make qa-deep` until Actions billing is restored. Do not weaken gates to
  obtain a false green.

## Install path vs lock mirrors

CI and `make qa*` install from `pyproject.toml` extras (`pip install -e ".[all,test]"`
or `".[test]"`). `uv.lock` is checked with `uv lock --check`. `requirements.txt`
is a published mirror and can drift; Dependabot `pip` updates target
the root manifests Dependabot understands (`pyproject.toml`). After manual pin
changes: refresh `uv.lock` (`uv lock`), keep `requirements.txt` in sync if you
still publish it, then `make qa`.
