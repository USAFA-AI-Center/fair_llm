<!-- <NOT_REVIEWED> -->
# Security policy

fair-llm (imported as `fairlib`) is an agent framework that runs tools, model
calls and model-written code on your behalf, so its security boundary matters.
This policy says which releases receive security fixes, how to report a
vulnerability, and what happens after you do.

## Supported versions

Security fixes are made on the newest release line and published as a new
release of it.

| Version | Supported |
|---------|-----------|
| The newest release on PyPI | Yes |
| Any older release | No - upgrade to the newest release |

From 1.0.0 the newest 1.x minor release receives fixes; see the
[versioning and deprecation policy](docs/VERSIONING.md).

## Reporting a vulnerability

Report a suspected vulnerability privately. Do not open a public issue, pull
request or discussion for it, and do not disclose it elsewhere until a fix is
released or we have agreed on a disclosure date with you.

- Email austin.w@ardentinc.com with "fair-llm security" in the subject.
- Once the source repository is public, GitHub's private vulnerability
  reporting (the repository's Security tab, "Report a vulnerability") is the
  preferred channel; the email address stays available.

## What to include

- The fair-llm version (`pip show fair-llm`), the Python version and the
  operating system, with the kernel version for anything in the sandbox.
- The component affected (for example the security manager, the bounded or
  isolated runner, a tool, an adapter, the configuration loader).
- Steps to reproduce: a minimal script or configuration, and what an attacker
  controls (model output, a document fed to retrieval, a tool's input, an MCP
  server's reply, a settings file).
- What happens and what you expected, and the impact you see.
- Whether you would like to be credited, and under which name.

## What happens next

We acknowledge a report as soon as we can, usually within a few working days,
and keep you informed while we investigate. When we confirm a vulnerability we
fix it in a new release, note the fix in [the changelog](docs/CHANGELOG.md),
and credit you if you wish. When we decide a report is not a vulnerability we
tell you why. These are good-faith goals for a small team, not service-level
guarantees.

## Scope

In scope: the fairlib package as published, including

- escaping or weakening the bounded or isolated child (`IsolationLevel.BOUNDED`
  and `IsolationLevel.ISOLATED`), including reading, writing or executing
  outside the paths a tool is granted;
- bypassing a capability grant or the egress allowlist of
  `BasicSecurityManager` when a `CapabilityBag` or an allowlist is configured;
- path traversal in the rooted file tools;
- an API key or secret reaching a place fairlib documents it does not reach
  (an isolated child, a log line, a trace, an event);
- untrusted text (model output, a retrieved document, a tool result, an MCP
  reply) changing what fairlib executes, beyond what the documentation says it
  can.

Out of scope:

- a vulnerability in a dependency itself (report it to that project; fairlib
  audits its locked dependencies on every change and upgrades affected ones);
- behavior the documentation states as a default or a limit, for example a
  manager with no capability bag enforcing no grants, a bounded child running
  as the same user, or a tool that makes undeclared network calls;
- the content of a model's output;
- the example scripts under `demos/`, unless they show a defect in fairlib.

How to configure an agent securely, and what each boundary does and does not
cover, is in the [security configuration guide](docs/SECURITY.md) and the
[threat model](docs/THREAT_MODEL.md).
