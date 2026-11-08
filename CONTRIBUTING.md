<!-- <NOT_REVIEWED> -->
# Contributing to fair-llm

Thank you for helping. fair-llm (imported as `fairlib`) is a framework other
projects build on, so its interfaces are its product: a change is judged
first on whether it fits the design, then on its code. This file says how a
change is designed, which checks it passes, and how to sign it.

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).
Report a security problem privately as [SECURITY.md](SECURITY.md) describes,
never in an issue or a pull request.

## Before you start

- Once the source repository is public, open an issue for a bug or a feature
  before a large change, so the design can be agreed first. Until then, write
  to the address in the README's Contact section.
- Small fixes (a typo, a failing test on a new Python, a clearer message) can
  go straight to a pull request.

## Development setup

From a checkout of the source, with `uv` installed:

```bash
uv sync --extra all --extra test     # the locked environment, into .venv
source .venv/bin/activate
make qa-fast                          # lint and format
make qa                               # lint, types, the test suite and coverage
```

Every Python command runs inside that `.venv`. `pyproject.toml` declares the
dependency ranges and `uv.lock` holds the resolved environment; a change to
either refreshes the lock (`uv lock`) and the generated files
(`make requirements build-constraints`), which are never hand-edited.

## How fairlib is layered

| Layer | Code |
|---|---|
| 1. Model interface | `fairlib/modules/mal/` |
| 2. Core agent capabilities | `fairlib/modules/memory/`, `fairlib/modules/action/`, `fairlib/modules/mcp/`, `fairlib/modules/security/` |
| 3. Cognitive and orchestration | `fairlib/modules/planning/`, `fairlib/modules/agent/`, `fairlib/modules/communication/`, `fairlib/modules/orchestration/` |
| 4. Applications | your project, outside this repository |

- A lower layer never imports a higher one.
- An interface in `fairlib/core/interfaces/` exists for what an adopter
  replaces; a signature names the interface where one exists and the concrete
  class where none does (`ToolExecutor`, `AgentEventBus`).
- Only the model-interface layer knows which provider is in use. A provider's
  own types (its content blocks, its tool-call objects, its tensors) never
  leave it, and a new model capability is declared on the adapter's capability
  record, never detected with an `isinstance` check on an adapter class.
- All public types live in `fairlib/core/`; `fairlib/modules/` holds
  implementations.
- Configuration has one source: `config/settings.yml`, validated by the
  schemas in `fairlib/core/config_schemas.py`. An adapter option is
  expressible there.

## Interface first

The abstract base classes in `fairlib/core/interfaces/` are what users build
against; the classes in `fairlib/modules/` can be replaced, the interfaces
cannot. So the first step of any change is to open the interfaces it touches
and answer three questions in the pull request description:

1. Is this already handled? An existing interface method, a declaration on a
   contract (a tool's `side_effect`, `required_capability`, `network_egress`
   or `isolation`, say), a setting, or a hook the executor or the security
   manager already calls. If so: implement, declare or configure, and add
   nothing.
2. Does an interface need to grow? If every implementation must be able to
   answer the new question, the member goes on the interface first, with a
   docstring stating the contract, a conformance check, and either no body or
   a default that refuses or returns a constant, never one that degrades. The
   concrete class comes after.
3. Is this specific to one implementation? Then it stays private to that
   module and nothing about it reaches the public surface. If a second author
   writing their own implementation would have to write the same thing, it is
   not an implementation detail: it belongs to the concrete component that
   drives the interface.

Then write the adopter's path: the code a user of the feature writes. It may
consist only of implementing an interface, declaring on a contract,
configuring settings, or passing a component to an existing seam. If it makes
the user call framework plumbing (an entry point, a runner, a wire protocol,
a manager method), the design needs restructuring: policy belongs to the
component that owns it, plumbing belongs to fairlib.

An interface holds contract only, and is async. fairlib's own classes reach a
component only through its contract (`tests/core/test_privileged_access.py`).

## Per-PR design checklist

The first question is the high-level one: does the change logically fit (name
the existing abstraction it builds on, beside or around), is it a patch or a
design (which real limitation does it answer), and is it the simplest
implementation that fits these rules? A new class or serializer earns its
place only with a second implementation or a consumer typed against it, and an
interface when an adopter would ever need a custom version; a second
implementation of a seam fairlib already has (the prompt builder,
the registries, the capability record, the event and error taxonomies, the
settings) is not accepted.

Then answer each item in the pull request description:

- [ ] Interface first: which `fairlib/core/interfaces/` classes were read, and
      which of the three answers applies (already handled, the interface grows,
      or private to one implementation)?
- [ ] Adopter's path: written, and made only of implement / declare /
      configure / pass a component to an existing seam? Does it name any
      framework plumbing?
- [ ] Does the change widen a module's contract beyond its layer's
      responsibility?
- [ ] Could it be done by implementing an existing interface instead of adding
      a new one?
- [ ] Does any provider-specific type leak out of `fairlib/modules/mal/`?
- [ ] A new tool: does it declare `input_schema` and `output_schema` as
      Pydantic models, return deterministically where it can, and run through
      the security manager's bounded or isolated child if it executes code or
      touches the filesystem or the network?
- [ ] A new error path: is it a typed `FairlibError` subclass, published as an
      event where the agent loop observes it, and catchable by type?
- [ ] A memory change: do pinned messages still survive summarization verbatim,
      and does `MemorySummarizedEvent` still fire on every compression, over a
      long (60+ turn) session?
- [ ] Observability: does new behavior publish typed events, so users subscribe
      instead of inferring state?
- [ ] Are the adapter suites and the conformance suites unchanged and green?
- [ ] Would it force users to change their code? Then it follows the
      [versioning and deprecation policy](docs/VERSIONING.md) and the changelog
      entry carries a migration note.

## Conformance suites

Every contract in `fairlib/core/interfaces/` has a case exported by
`fairlib.conformance`, named for it (`ToolCase`, `VectorStoreCase`,
`WorkspaceCase` and the rest), and `await check_conformance(case)` runs its
suite against minimal partners from `fairlib.conformance.partners`; every
suite ends with `runs_with_partners`, the subject inside a real `SimpleAgent`
run. fairlib runs them over everything it ships under `tests/conformance/`,
`tests/modules/memory/conformance/`,
`tests/modules/action/tools/test_shipped_tools_conform.py` and
`tests/modules/mal/conformance/` (every shipped adapter, on a recording fake
transport).

- An adapter implements `AbstractModelAdapter` from
  `fairlib/core/interfaces/model_adapter.py`, runs under `ChatModel(adapter)`,
  and is proven by `check_conformance(ModelAdapterCase(make=...))`;
  `probe_live_adapter` tries one on its real transport, apart from the suite.
- A new shipped adapter also gets its own suite
  `tests/modules/mal/test_<name>_adapter.py`, and joins
  `tests/modules/mal/conformance/`. The per-adapter suites and the conformance
  runs define the behavior every adapter shows: a new adapter makes them
  green, it does not rewrite them.
- A new tool implements `AbstractTool` from `fairlib/core/interfaces/tools.py`
  and passes `check_conformance(ToolCase(make=...))`. Its description for the model is
  generated from its schemas, never written by hand.
- Any other implementation passes its case's suite the same way.
- A workspace backend implements `AbstractWorkspace` from
  `fairlib/core/interfaces/workspace.py` (`MinimalWorkspace`, in
  `fairlib.conformance.partners`, is a starting copy), passes
  `check_conformance(WorkspaceCase(make=...))`, and runs bounded and isolated
  work as `SecurityManager(MyWorkspace())`. The rows for the isolated level read
  not applicable on a backend that does not declare it.
- A new interface member comes with a conformance check for it.

## Coding rules

- Errors are typed. A failure that leaves fairlib raises a `FairlibError`
  subclass (see `fairlib/core/errors.py`), never a broad built-in. The only
  built-ins raised are `ImportError` for a missing optional package (as
  `MissingExtraError`), the filesystem `OSError` subclasses
  (`FileNotFoundError`, `PermissionError` and their kind),
  `NotImplementedError` in an abstract method, and the iterator protocol's
  `StopIteration` and `StopAsyncIteration`, and `MemoryError` re-raised by the
  pytest driver when the code under test ran out of memory. A network failure
  in an adapter is an `AdapterError`.
- No silent fallbacks: a degraded answer is a typed `DegradedResponse` and an
  event, never a string.
- Tool input and output are Pydantic models; no raw dict crosses the planner
  to tool boundary.
- Type annotations on every function signature; `ruff` formats and lints.
- Comments and docstrings are plain prose in ASCII: no RST or Markdown markup,
  no decorative banners, no issue, pull request or ticket numbers (those
  belong in the commit message and the changelog), and they describe what the
  code does now.
- Tests use pytest; async tests carry `@pytest.mark.asyncio`. Every fix comes
  with a test that fails without it. A test that needs an API key or a GPU is
  gated with `pytest.mark.skipif` in its file.
- A demo under `demos/` runs end to end against a real model and prints what
  happened. It contains no `assert` and has no scripted or model-free mode;
  checks belong in `tests/`.
- Never commit an API key, a `.env` file, model weights or run outputs.
  Settings come from `config/settings.yml` or the environment.

## Changelog

Every change users can observe adds a line under `[Unreleased]` in
[docs/CHANGELOG.md](docs/CHANGELOG.md), describing the behavior as it now
is. A breaking change starts with **Breaking:** and ends with a
"Migration:" sentence.

## Checks you run

Run these from the repository root inside `.venv` before opening a pull
request; CI runs the same recipes from the [Makefile](Makefile):

```bash
make qa-fast          # ruff check, ruff format --check, whitespace
make qa-types         # pyright against the committed baseline
make qa               # the two above, pip check, the suite in parallel, coverage >= 93%
make qa-integrity     # uv.lock matches pyproject.toml
make package-smoke    # build, install and check the wheel and the sdist
make qa-security      # gitleaks, actionlint and pip-audit (make install-security-cli first)
```

A change to a demo is run against a live model by you as well, and its output
is described in the pull request.

## Checks the maintainer runs

Some gates use tools or hardware a contributor may not have; the maintainer
runs them on every pull request before merging:

- an architectural analyzer that enforces the layer rules, the typed-error
  rule and module size limits (it reports zero violations on `main`, and a
  pull request keeps it at zero);
- every demo the change touches, against a live model;
- the suite on each supported Python where CI cannot run it;
- a review of the design against the checklist above.

## Sign your work (DCO)

Contributions are accepted under the Developer Certificate of Origin. Each
commit carries a sign-off line with your real name and an email address you
can be reached at, which `git commit -s` adds:

```
Signed-off-by: Your Name <your email address>
```

By signing off you certify the following:

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.

```

## License

fair-llm is released under the [MIT License](LICENSE.md). A contribution is
made under the same license.
