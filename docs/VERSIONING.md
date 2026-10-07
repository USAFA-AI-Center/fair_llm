# Versioning and deprecation policy

This policy says what a fair-llm version number promises, which parts of
fairlib are covered by that promise, and how a part is deprecated and removed.

## Version numbers

From 1.0.0, fair-llm follows Semantic Versioning 2.0.0. A version is
`MAJOR.MINOR.PATCH`:

- a patch release (1.4.0 -> 1.4.1) fixes defects and changes no stable
  surface;
- a minor release (1.4 -> 1.5) adds to the stable surface, deprecates parts of
  it, and may raise a dependency floor, add an extra, or support a new Python;
  it removes and breaks nothing;
- a major release (1.x -> 2.0) may remove or change any part of the stable
  surface. Each removal and change is listed in the changelog with a migration
  note.

A pre-release is spelled `X.Y.ZrcN` and its tag `vX.Y.ZrcN`.

Before 1.0.0 (the 0.x releases) any release may change any part of fairlib;
every breaking change is marked **Breaking** in the [changelog](CHANGELOG.md)
with a migration note.

## The stable surface

The promise covers exactly these:

- every name in `fairlib.__all__`, with its signature and type annotations
  (the package ships `py.typed`), imported from the top level
  (`from fairlib import SimpleAgent`);
- the abstract base classes in `fairlib/core/interfaces/`: their members,
  signatures and documented contracts;
- the error taxonomy: the `FairlibError` subclasses, their hierarchy (which
  type a caller catches) and their documented fields;
- the event taxonomy: the `FairlibEvent` types published on the agent event
  bus and their documented fields;
- the settings keys that `config/settings.yml` accepts (the schema in
  `fairlib.core.config_schemas` validates them), with their meaning and
  defaults;
- the agent-configuration JSON that `save_agent_config` writes and
  `load_agent` reads;
- the names of the install extras (`pip install "fair-llm[rag]"`).

Not covered, and free to change in any release:

- names that start with an underscore, and attributes documented as private;
- imports from deeper modules (`fairlib.modules...`, `fairlib.core...`) of
  names that are not in `fairlib.__all__`;
- the text of error messages, warnings and log lines (route on the error type
  and its fields, not its message);
- prompt wording, rendered tool descriptions and other text fairlib sends to a
  model;
- model output, and anything that depends on which model answers;
- the exact versions in `uv.lock` and `requirements.txt`, the test suite, the
  demos and the development tooling.

## Changing an interface

An abstract base class in `fairlib/core/interfaces/` is implemented outside
fairlib, so adding an abstract member would break every implementation. In a
1.x minor release an interface gains a member only as a concrete member with a
refusing default: an implementation that does not override it gets a typed
refusal (an error or a declared "not supported" answer), never a silently
weaker behavior. A new abstract member, or a changed signature of an existing
member, is a major release.

## Deprecation

A part of the stable surface is deprecated before it is removed:

- using it emits a `DeprecationWarning` that names the replacement (a
  `FutureWarning` where the audience is the end user of an application rather
  than its developer);
- the changelog lists the deprecation and its replacement;
- it keeps working for at least two minor releases and at least six months,
  whichever is longer, and is removed only in a major release.

A security fix may change behavior in a patch release when keeping it would
leave users exposed; the changelog says so and gives the migration.

## Python versions

Each 1.x minor release supports every CPython version that is not past its end
of life on the day of the release. Support for a version past its end of life
is dropped in a minor release, announced in the changelog. The supported
versions are the classifiers on PyPI and the `requires-python` floor.

## Dependencies

Dependencies are declared as ranges with a proven floor; an upper bound is set
only where a dependency's next major is known to break fairlib. A minor release
may raise a floor or widen a range; it never narrows a range to exclude
versions a previous 1.x release accepted, except for a security fix.
