<!-- <NOT_REVIEWED> -->
# Capability enforcement is opt-in for 1.0

- Status: accepted
- Decision date: 2026-09-21 (maintainer ruling)
- Topic: the capability-enforcement default of the 1.0 contract

## Context and decision

Capability enforcement is **opt-in by design**, a deliberate 1.0 contract.
fairlib defaults every cap and hygiene control to off; hardening is opt-in.
The application chooses its resource grants and enables enforcement
explicitly; the default is not a compatibility accident.

| Construction | Capability enforcement |
| --- | --- |
| `SecurityManager(LocalWorkspace())` | Off; equivalent to `capability_bag=None` |
| `SecurityManager(LocalWorkspace(), capability_bag=None)` | Off; grants are not checked |
| `SecurityManager(LocalWorkspace(), capability_bag=CapabilityBag())` | On; every tool, path, host, and model is denied |
| `SecurityManager(LocalWorkspace(), capability_bag=CapabilityBag.from_grants(...))` | On; only explicitly granted resources are allowed |

The abstract interface enforces the bag a manager stores: its
`check_tool_capability`, `check_path_capability`, `check_host_capability` and
`check_model_capability` read `get_capability_bag()`, permit everything when it
is `None` and deny anything a bag does not grant, and its
`validate_network_egress` asks `check_host_capability`. The base class stores
no bag: its `set_capability_bag` refuses one with `ConfigurationError`, so a
manager that holds bags implements `get_capability_bag`, `set_capability_bag`
and `with_capability_bag` and inherits the checks. The security-manager
conformance suite (`fairlib.conformance.check_conformance` with a
`SecurityManagerCase`)
checks a manager against this contract. An empty bag is an enforcement policy,
never shorthand for `None`.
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

Capability enforcement is enabled by passing a bag to the security manager in
code, or by `security.grants` in `settings.yml`: `SecurityManager.from_settings`
(and so the agent factory's manager) attaches the bag the block lists. `null`,
the default, keeps enforcement off, so the opt-in rule above holds. Path
prefixes are absolute after `~` expansion; `models` holds model ids, not
`ModelManager` aliases. Code that calls `with_capability_bag` replaces the bag a
manager holds, so a settings bag is the default and code configures explicitly.

The copyable construction is in the [security guide](../SECURITY.md) and
[threat model](../THREAT_MODEL.md). The
secure-configuration demo (`demos/security/demo_secure_configuration.py`) uses the
same builder against a real local model. The
integration tests (`tests/modules/security/test_secure_configuration.py`)
pin the builder and the narrow-grant snippet to the test-tree helper and run
the real agent, planner, executor, file tool, and model adapter with an offline
provider transport. They check tool, path, host, and model refusals, the typed
`CapabilityDeniedError`, and that denied operations never reach file reads,
tool bodies, or the provider.
