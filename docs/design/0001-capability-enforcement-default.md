# Capability enforcement is opt-in for 1.0

- Status: accepted
- Decision date: 2026-09-21 (maintainer ruling)
- Issue: [#224](https://github.com/USAFA-AI-Center/fair_llm/issues/224)

## Context and decision

Capability enforcement is **opt-in by design**, a deliberate 1.0 contract.
fairlib defaults every cap and hygiene control to off; hardening is opt-in.
The application chooses its resource grants and enables enforcement
explicitly; the default is not a compatibility accident.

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
maintainer ruling because it would contradict the off-by-default hygiene policy.

## Consequences and verification

Applications that need default-deny must attach a bag to the security manager
used by their agent's executor. Granting a tool does not grant its paths,
hosts, or models. Grants are resource authorization at framework enforcement
points, not process isolation or a network sandbox.

In 1.0, capability enforcement is enabled in code by passing a bag to the
security manager; it is not configurable through `settings.yml` or the agent
factory. `SecuritySettings` and `BasicSecurityManager.from_settings` configure
the allowlist and external-call ceiling only.

The copyable construction is in the [security guide](../SECURITY.md) and
[threat model](../THREAT_MODEL.md). The
[secure-configuration demo](../../demos/demo_secure_configuration.py) uses the
same builder against a real local model. The
[integration tests](../../tests/modules/security/test_secure_configuration.py)
pin the builder and the narrow-grant snippet to the test-tree helper and run
the real agent, planner, executor, file tool, and model adapter with an offline
provider transport. They check tool, path, host, and model refusals, the typed
`CapabilityDeniedError`, and that denied operations never reach file reads,
tool bodies, or the provider.
