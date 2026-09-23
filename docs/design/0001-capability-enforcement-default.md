# Capability enforcement is opt-in for 1.0

- Status: accepted
- Decision date: 2026-09-21 (maintainer ruling)
- Issue: [#224, task 74](https://github.com/USAFA-AI-Center/fair_llm/issues/224)

## Context and decision

Capability enforcement is **opt-in by design**, a deliberate 1.0 contract.
This follows the workspace rule that every cap and hygiene switch is off by
default and hardening is opt-in. The application chooses its resource grants
and enables enforcement explicitly; the default is not a compatibility accident.

| Construction | Capability enforcement |
| --- | --- |
| `BasicSecurityManager()` | Off; equivalent to `capability_bag=None` |
| `BasicSecurityManager(capability_bag=None)` | Off; grants are not checked |
| `BasicSecurityManager(capability_bag=CapabilityBag())` | On; every tool, path, host, and model is denied |
| `BasicSecurityManager(capability_bag=CapabilityBag.from_grants(...))` | On; only explicitly granted resources are allowed |

The abstract interface's capability hooks permit access by default. A concrete
manager must implement bag enforcement; the base interface alone does not
provide it. An empty bag is an enforcement policy, never shorthand for `None`.
Other configured controls, such as the egress allowlist and input validation,
still apply independently when capability enforcement is off.

Changing the default from opt-in to enforced, or treating an empty bag as
permit-all, is a **major-version change**. It must not arrive in a 1.x minor or
patch release. Default-deny out of the box was considered and rejected by the
maintainer ruling because it would contradict the workspace default policy.

## Consequences and verification

Applications that need default-deny must attach a bag to the security manager
used by their agent's executor. Granting a tool does not grant its paths,
hosts, or models. Grants are resource authorization at framework enforcement
points, not process isolation or a network sandbox.

The copyable construction is in the [security guide](../SECURITY.md) and
[threat model](../THREAT_MODEL.md). The
[offline demo](../../demos/demo_secure_configuration.py) uses the same builder.
The [integration tests](../../tests/modules/security/test_secure_configuration.py)
pin the snippets to that builder and run the real agent, planner, executor,
file tool, and model adapter with an offline provider transport. They check
tool, path, host, and model refusals, the typed `CapabilityDeniedError`, and
that denied operations never reach file reads, tool bodies, or the provider.
