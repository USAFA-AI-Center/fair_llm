# Agent threat model

This page describes the capability-enforcement boundary for the 1.0 contract
([#224](https://github.com/USAFA-AI-Center/fair_llm/issues/224)). It covers
resource grants for tools, paths, hosts, and models - not every deployment
threat.

## Trust and assets

Treat user prompts, model output, retrieved documents, and tool results as
untrusted inputs. A model can propose actions outside the application's intended
permissions. Protect files, network destinations, tool side effects, and access
to models with explicit grants.

The application, its configuration, registered tool implementations, and model
adapters are trusted. They select the security manager and must honor its
checks. An adversary able to replace those components or run arbitrary Python
in the process is outside this authorization boundary.

## Default and secure configuration

Capability enforcement is **opt-in by design**. For 1.0,
`BasicSecurityManager(capability_bag=None)` (including the default constructor)
does not enforce grants. Any supplied bag enables enforcement, and an empty
bag denies every tool, path, host, and model. fairlib defaults every cap and
hygiene control to off; hardening is opt-in. Changing this default is a
major-version change; see the
[design record](design/0001-capability-enforcement-default.md).

Copy this construction to start an agent with default-deny:

```python
from fairlib import (
    AbstractChatModel,
    AbstractToolRegistry,
    BasicSecurityManager,
    CapabilityBag,
    ReActPlanner,
    SimpleAgent,
    ToolExecutor,
    WorkingMemory,
)


def build_secure_agent(
    llm: AbstractChatModel,
    registry: AbstractToolRegistry,
    *,
    grants: CapabilityBag = CapabilityBag(),
) -> SimpleAgent:
    """Enable capability enforcement with no grants unless explicitly supplied."""
    security = BasicSecurityManager(capability_bag=grants)
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry, stream=False),
        tool_executor=ToolExecutor(registry, security_manager=security),
        memory=WorkingMemory(),
        max_steps=3,
    )
```

Call `build_secure_agent(llm, registry)` to deny every capability, including
the first model call. Supply an explicit `CapabilityBag.from_grants(...)`
through `grants=` to authorize only the resources needed for a workflow.
The [security guide](SECURITY.md) shows a narrowly granted file-reading
example and explains typed error handling. Never substitute `None` for an
empty bag when the intent is to deny everything.

## Enforcement boundaries

| Attempt | Check | Refusal evidence |
| --- | --- | --- |
| Model proposes an ungranted registered tool | Executor checks tool name or required capability before dispatch | `ToolInvocationError(CAPABILITY_DENIED)` caused by `CapabilityDeniedError(TOOL)` |
| Granted rooted tool requests an ungranted path | Resolved path checked before file access | Same wrapper caused by `CapabilityDeniedError(PATH)` |
| Granted tool declares an ungranted host, or a cooperating tool checks a runtime target | Security manager checks host and port | `CapabilityDeniedError(HOST)`; dispatch preserves it as the cause of a typed tool error |
| Planner or another cooperating caller invokes an ungranted model | Adapter checks the ambient bag before the provider call | `CapabilityDeniedError(MODEL)` |

The [integration tests](../tests/modules/security/test_secure_configuration.py)
build agents from this configuration and exercise all four refusals. They
also confirm explicitly permitted operations succeed and the no-bag default
remains permissive for grant checks.

## Limits and deployment responsibilities

- A capability bag is not an OS sandbox. `BasicSecurityManager`'s code execution
  method uses Python `exec` in the host process. Do not grant untrusted code
  access to that implementation; use external process/container isolation.
- A custom `AbstractSecurityManager` must override `check_tool_capability`,
  `check_path_capability`, `check_model_capability`, and
  `validate_network_egress`; the interface defaults permit even when an
  attached bag is present. fairlib gates hosts only through
  `validate_network_egress`, so `check_host_capability` takes effect only if
  the manager's own `validate_network_egress` delegates to it, as
  `BasicSecurityManager`'s does.
- Host checks validate declared or explicitly checked targets. They do not
  intercept sockets, provider SDK traffic, redirects, DNS changes, or
  undeclared connections automatically. Model grants authorize model identity;
  they do not constrain the provider's endpoint. Use OS/network controls where
  complete egress confinement is required. Tools that derive targets from
  input must validate the actual target before connecting.
- Rooted file checks and normalized path grants do not provide kernel-enforced
  filesystem isolation in-process or in a bounded child, and they do not
  eliminate filesystem races with hostile local code; an isolated child's
  granted paths are kernel rules.
- Prompt screening is a heuristic, not proof that content is safe or that an
  agent will follow instructions. Resource grants remain necessary even when
  input passes screening.
- Resource authorization does not set spend, timeout, size, or hygiene limits.
  Configure those independently for the deployment. Narrow delegated worker
  grants using attenuation; a child must never gain its parent's ungranted
  resources.
- A manager that holds a capability bag carries it into a bounded or isolated
  child, where a manager built from that bag alone checks the grants a tool
  checks in `acall`; that check is as cooperative as it is in-process. At
  `ISOLATED` the granted path prefixes are also Landlock rules, so code in the
  child cannot read or write outside them even past the tool's own checks; at
  `BOUNDED` nothing beneath those checks enforces the grants. A denial the
  child reports is audited only when the parent's own bag denies that
  resource. A bounded child is a resource bound, not isolation: it runs as the
  same user and is for fairlib's own compute, never model-written code.

The [repository security policy](../SECURITY.md) covers vulnerability reporting
and dependency controls.
