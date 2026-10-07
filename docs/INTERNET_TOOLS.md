# Internet tools with the Agent-Reach ecosystem

FAIR owns planning, tool dispatch, capability grants, egress policy, and budgets.
Agent-Reach installs/configures upstream backends and reports their health. Local
Hugging Face and Ollama adapters are unchanged. This first integration implements
the core internet phase; YouTube, RSS, Reddit, and social tools are future work.

| Tool | Backend | Required capability | Declared agent-side destinations |
| --- | --- | --- | --- |
| `search_web` | `mcporter` → Exa | `internet.search` | `mcp.exa.ai:443` |
| `read_web_page` | async HTTP → Jina Reader | `internet.read` | `r.jina.ai:443` |
| `search_github` | `gh search` | `internet.github` | `github.com:443`, `api.github.com:443` |
| `get_internet_capabilities` | `agent-reach doctor --json` | `internet.status` | Application-declared; see below |

Search results include source URLs; page reading is a separate operation. All
four tools use typed inputs and `SideEffect.EXTERNAL_READ`, so FAIR's existing
external-call budget covers their dispatches, including retries and cached
status calls. No arbitrary command, executable, environment, backend selector,
or installation flag is exposed to the model.

## Optional setup

Importing FAIR or registering these tools performs no installation, subprocess,
health check, or network request. The tools use existing FAIR dependencies;
Agent-Reach, `mcporter`, and `gh` are optional executables installed separately.
This avoids a dependency on a moving GitHub archive in FAIR's package metadata.

Use the [official Agent-Reach installation guide](https://github.com/Panniantong/Agent-Reach/blob/main/docs/install.md).
Install from that repository, not the unrelated same-name PyPI package. For a
reproducible optional install, the upstream revision inspected for this PR is:

```bash
pipx install 'git+https://github.com/Panniantong/Agent-Reach.git@a19a171fa980a0785849596492e0af4db800c82f'
agent-reach install --env=auto --dry-run
```

Review the dry run before choosing installation commands from the guide. FAIR
never runs `install`, `configure`, `setup`, login, or system package commands.
The wrappers do not require the Agent-Reach Python package: Jina works with FAIR
alone, search requires `mcporter`, GitHub requires an authenticated `gh`, and only
the status tool requires the `agent-reach` executable. No Brave key or MCP server
process is needed for this demo.

`search_web` supplies its own `exa.json`, disables configuration imports and
interactive OAuth, and uses `--args` JSON to avoid mcporter's `@file` argument
expansion. Existing user/project mcporter routes cannot replace this endpoint.
Use a version supporting `--config`, `--args`, `--output json`, and `--no-oauth`.
See the [upstream CLI reference](https://github.com/steipete/mcporter/blob/main/docs/cli-reference.md).

`search_github` fixes the GitHub host, JSON fields, and subcommands, and terminates
option parsing before the query. GitHub code search requires suitable GitHub
authentication. Only GitHub receives `GH_TOKEN`/`GITHUB_TOKEN`/`GH_CONFIG_DIR` from
the parent environment; it can also use the operator's existing gh login.
Never put credentials in the model prompt or a tool query.

## Register and grant a worker's subset

```python
from fairlib import BasicSecurityManager, CapabilityBag, ToolExecutor, ToolRegistry
from fairlib.modules.action.tools.internet import register_internet_tools

registry = ToolRegistry()
register_internet_tools(registry)
researcher_tools = registry.get_group("internet.web")
hosts = [("mcp.exa.ai", 443), ("r.jina.ai", 443)]
security = BasicSecurityManager(
    capability_bag=CapabilityBag.from_grants(
        tools=["internet.search", "internet.read"],
        hosts=[f"{host}:{port}" for host, port in hosts],
    ),
    allowed_egress=hosts,
    external_call_ceiling=10,
)
executor = ToolExecutor(researcher_tools, security)
# Within an async application:
# observation = await executor.aexecute("search_web", {"query": "FAIR tools"})
```

`internet.web` contains search + reader; `internet.code` contains GitHub + reader.
`internet` contains all four tools, including diagnostics. Add the local model's
model grant and, for Ollama, its server host when assembling an agent. The demo
shows this wiring and attenuates each worker's grants under the manager's bag.

## Status and health checks

`InternetCapabilitiesTool` caches a successful doctor report for 300 seconds and
coalesces concurrent requests. It reports channel status and active backend only;
raw diagnostic messages and configuration are excluded. The application can call
`invalidate()` after a backend failure; the next authorized call refreshes. It
does not run doctor before each search or page read.

Doctor checks **all configured channels**, including optional services and local
backends. It has no honest universal small egress list. Its default declaration is
unknown, so a restrictive FAIR security manager refuses it before execution. An
operator who has audited their configured doctor's destinations can construct
`InternetCapabilitiesTool(doctor_egress=[...])` and grant those same destinations
and `internet.status`. Neither worker group includes doctor. Run diagnostics
explicitly during application startup/setup when appropriate; failure does not
silently broaden the worker's policy. A null `active_backend` is not proof that a
platform is unavailable: upstream can deliberately skip a live probe.

## Run the demo

```bash
# Deterministic end-to-end fixture run: no GPU, model download, CLI, or network.
python demos/demo_internet_research_team.py --offline

# With already configured backends and a running local Ollama model:
python demos/demo_internet_research_team.py --backend ollama --model qwen2.5:14b \
  --query 'Find the official Python TaskGroup documentation and explain cancellation with citations.'

# With FAIR's local/grammar extras and a suitable GPU/model:
python demos/demo_internet_research_team.py --backend huggingface --model qwen25-14b \
  --query 'Find GitHub repositories implementing MCP clients in Python and cite the source.'
```

The manager sees only `research_web` and `research_code`. Each worker uses
`ReActPlanner(constrained_decoding=True)`; the adapter's supported schema options
determine whether constraints can be applied. The manager and workers share a
ten-dispatch external budget, including delegation, and have step ceilings.
Workers summarize cited evidence back to the manager. The existing Brave MCP demo
remains available as a separate integration example.

The offline mode substitutes explicitly labeled model and backend fixtures while
running real registries, planners, executors, workers, and security policy. Its
page includes hostile instructions as data. The regression tests additionally
attempt denied tool dispatches after observing hostile content; they do not claim
that a model will always resist prompt injection.

## Security boundary and limits

- Subprocesses use `create_subprocess_exec`, closed stdin, a minimal environment,
  a combined 1 MB stdout/stderr limit enforced while reading, and wall timeouts.
  Timeout, cancellation, and overflow kill/reap the child (and its process group
  on POSIX). Windows cleanup covers the direct child only. Raw diagnostics and
  partial output are not included in errors.
- The reader rejects credentials, non-HTTP schemes, local/private/reserved IPs,
  alternate IPv4 spellings, internal names, unusual ports, and locally resolved
  non-public addresses. It connects only to Jina, disables ambient HTTP proxies
  and client redirects, rejects compressed responses, and caps response bytes.
  Jina controls its remote target DNS and redirects; local validation cannot pin
  Jina's DNS answers or constrain what a public remote proxy itself fetches.
- FAIR egress declarations are dispatch checks, not a kernel firewall around
  trusted CLI programs. Executables, their local credential stores, DNS, TLS,
  and upstream services remain part of the trust boundary. Apply OS/container
  network restrictions when the deployment requires enforced per-socket limits.
- Observations keep source URLs, remove invisible/control characters, redact
  common credential formats, escape markup, and bound content inside an explicit
  untrusted-data wrapper. Secret redaction is best effort, not general DLP.
  Retrieved text cannot modify registry entries, capability bags, or call limits.
  Framing is a prompt cue; least-privilege tool grants enforce the actual boundary.

Architecture references: [Agent-Reach core](https://github.com/Panniantong/Agent-Reach/blob/a19a171fa980a0785849596492e0af4db800c82f/agent_reach/core.py),
[public URL validation](https://github.com/Panniantong/Agent-Reach/blob/a19a171fa980a0785849596492e0af4db800c82f/agent_reach/utils/url.py),
and [GitHub search](https://cli.github.com/manual/gh_search).
