<NOT_REVIEWED>
## What this pull request does

What changes and why: the limitation it answers, and whether it is a fix or a
design change.

## Linked issue

Closes #

## Design

- Interface first: the `fairlib/core/interfaces/` classes read, and which
  answer applies (already handled, the interface grows, or private to one
  implementation). See CONTRIBUTING.md.
- Adopter's path: the code a user writes to use this.
- Breaking? If so, the migration (and the changelog entry's "Migration:" line).

## Checks you ran

- [ ] `make qa` is green locally (lint, format, types, the full test suite and
      the coverage floor), or the Tests workflow is green on this pull request
- [ ] Every fix has a test that fails without it
- [ ] `make qa-integrity` is green when `pyproject.toml` or `uv.lock` changed
- [ ] `make package-smoke` is green when packaging, `pyproject.toml` or the
      package data changed
- [ ] A line under `[Unreleased]` in `docs/CHANGELOG.md` describes any change
      users can observe
- [ ] Every commit is signed off (`git commit -s`)
- [ ] A changed demo was run against a live model; its output is described
      above

## Checks the maintainer runs before merging

- The architectural analyzer (layer rules, typed errors, module size) at zero
  violations
- Every demo the change touches, against a live model
- Review against the per-PR design checklist in CONTRIBUTING.md
