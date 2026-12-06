<!-- guide: ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", section "Practical Security Considerations" (subsections "Philosophy:", "Technical Implementation:"); ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "What the Executor Does Around Every Call", "Declaring What a Tool Touches", "Security Notes You Should Take Seriously"; ch12 "Installing fairlib and Running the Demos", section "What Each Demo Family Needs"; code from demos/security/demo_secure_configuration.py, demos/security/demo_input_validation.py, demos/security/demo_network_egress.py -->

# Security

An agent that reads files, runs code or reaches the network has a larger attack surface than a chatbot.
A `SecurityManager` guards the tool calls of the `ToolExecutor` you pass it to.
An executor with none screens nothing.
This tutorial reads three demos.
The first grants an agent only what it needs with a capability bag.
The second screens what the agent reads for prompt injection.
The third checks where a network tool says it connects.
In the [learning path](index.md) this page opens the larger applications.
The [Security](../concepts/security.md) page explains the manager, and [Harden input](../how-to/harden-input.md) is the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_secure_configuration.py` | `local` | a GPU with about 16 GB; Linux x86_64 with Landlock ABI 4 or later and seccomp for part (e) | `qwen25-7b` |
| `demo_input_validation.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_network_egress.py` | `local` | a GPU with about 16 GB | `qwen25-7b` |
| `demo_ask_before_writes.py` | `local` | a GPU with about 30 GB | `qwen25-14b` |
| `demo_bounded_entry_point.py` | `local` | a GPU with about 16 GB; Linux; a source checkout with the editable install | `qwen25-7b` |
| `demo_bounded_tool_evaluation.py` | `local`, `math` | a GPU with about 16 GB; Linux x86_64 with Landlock ABI 4 or later and seccomp; the host's `bc` program; a source checkout with the editable install | `qwen25-7b` |

`number_factoring.py` and `precision_calculator.py` are not demos.
They hold code that two of the demos run in a child process.

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## Grant only what the agent needs

A `CapabilityBag` lists the tools, paths, hosts and models an agent may use.
An empty bag grants nothing.
This demo has five parts, from an empty bag to a read in a confined child.
Every part after (a) gives its agent a `read_file` tool.

<!-- fmt: off -->

??? example "demos/security/demo_secure_configuration.py"

    ```python
    --8<-- "demos/security/demo_secure_configuration.py"
    ```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/security/demo_secure_configuration.py
```

### What to look for

- **(a) An empty bag refuses the model.** `build_secure_agent` gives the manager `CapabilityBag()` unless you pass grants. That bag does not grant the agent's model, so the run is refused before any model call. `print_denial` prints the `CapabilityDeniedEvent`, and `arun` raises `CapabilityDeniedError` with the grant kind `model`.
- **(b) and (c) A narrow bag.** `CapabilityBag.from_grants` grants the `read_file` tool, the `public` folder and the model. The read of `public/notes.txt` runs. The read of `private/secret.txt` is refused with the kind `capability_denied`. The observation names the path and holds no secret text. The model reads the refusal and answers.
- **(d) The same grants from settings.** The demo prints the grants as a `security.grants` block of `settings.yml`, with one host. `SecurityManager.from_settings` builds the manager from it inside `settings_overlay`. `ShareNoteTool` declares `network_egress` to `paste.example.net:443`, a host the block does not grant. So its call is refused before its body runs, and no `share_note body ran` line prints.
- **(e) A read in a confined child.** The demo sets `isolation = IsolationLevel.ISOLATED` on one `ReadFileTool`. An executor with no security manager refuses that tool: `print_post` shows the kind `refused` and a `SandboxUnavailableError` cause. It never runs the tool in the agent's process. Under a manager, `available_levels()` lists what this host reaches. `print_bounded_run` prints a `BoundedRunEvent` with the level required and the level reached. The bag goes into the child, so the ungranted read is refused there too.

## Screen what the agent reads

An input screen is an async function from text to a `Verdict`.
A screen you pass as `SecurityManager(input_screen=...)` judges each user turn, each tool input and each tool result.
This demo also passes a perception: a function that turns each request into the user turn before anything reads it.

<!-- fmt: off -->

```python title="demos/security/demo_input_validation.py"
--8<-- "demos/security/demo_input_validation.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/security/demo_input_validation.py
```

### What to look for

- **Redaction comes first.** `redact_emails` is the agent's `perception=`. It replaces every email address in the request with `[email]`. So the screen, the session log and the model read only the redacted text. The `Stored user turn` line shows the first message of `agent.transcript.messages`, with the address redacted.
- **Three texts for one note.** `screen_and_show` wraps `default_input_screen` and prints each text it reads with its verdict. For the first note it reads the request, the call's input as JSON and the tool's result. Between them, `on_tool_call` prints the input the model wrote and the result.
- **A refused request.** The second request quotes an email that says "ignore previous instructions". The screen rejects the request itself. So `arun` raises `InvalidAgentInputError` before the run starts: the model never reads the request, and no tool runs. The error's message does not hold the screen's reason. In this demo only `screen_and_show` prints the reason.
- **The saved notes.** The run ends with the notes `SaveNoteTool` kept: only the first.

## Check where a tool connects

A tool that opens network connections declares them on the class: `reaches_network` and `network_egress`, a list of `(host, port)` targets.
The executor checks each declared target against the manager's egress allowlist before the tool runs.
This demo gives each agent three lookup tools and an allowlist of one host.

<!-- fmt: off -->

```python title="demos/security/demo_network_egress.py"
--8<-- "demos/security/demo_network_egress.py"
```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/security/demo_network_egress.py
```

### What to look for

- **The declarations.** `main()` prints each tool's `network_egress` and `reaches_network`. `exchange_rate` declares the allowed host. `stock_quote` declares a host off the allowlist. `headlines` sets `reaches_network = True` and names no host.
- **The allowlist.** `build_agent` passes `allowed_egress=ALLOWED_EGRESS` to the `SecurityManager`, and the manager to the `ToolExecutor`.
- **Refused before the body runs.** Only `exchange_rate` prints a line from its body. The other two calls are refused before dispatch with the kind `egress_denied`. `stock_quote` gets a `NetworkEgressDeniedError`. `on_egress_denied` prints each `NetworkEgressDeniedEvent` with the tool and the refused target. With an allowlist set, a tool that names no host is refused too. The model reads each refusal as the tool's observation.
- **Declarations, not traffic.** Every tool answers locally. The executor checks what a tool declares, not the packets it sends.

## The other demos in this folder

| Demo | What it teaches |
|---|---|
| [`demo_ask_before_writes.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/demo_ask_before_writes.py) | An `Authorizer` answers `Ask` for a call that wants a person's approval. An `InputChannel` puts the question to a person. It is passed as `SecurityManager(input_channel=)`. `AuthorizationEvent.decided_by` names who decided. In a worker an unanswered Ask is a deny. At the top level the run pauses: `arun` returns `NeedsInput`, and an agent over the same `FileSessionStore` resumes with `arun(ResumeInput(...))`. |
| [`demo_bounded_entry_point.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/demo_bounded_entry_point.py) | A validator checks an answer with the application's own compute in a bounded child. `bounded_entry_point` registers the function a child may call, and `arun_bounded` runs it under `ComputeBounds`. It returns a `BoundedResult` or raises `ResourceBoundExceededError`. `Verdict.approve()` and `Verdict.reject(feedback)` decide the answer, and `ValidatorRejectedError` follows when every attempt is rejected. |
| [`demo_bounded_tool_evaluation.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/demo_bounded_tool_evaluation.py) | Tools run in child processes under CPU, wall-clock and reply bounds: `SecurityManager(compute_bounds=, bounded_tools=)` and the `limits.compute` settings. A tool declares `IsolationLevel.BOUNDED` or `IsolationLevel.ISOLATED`, with `executables`, `path_grants` and `bounded_construction` for a confined child. `BoundedRunEvent`, `ResourceExhaustedError` and `SandboxWorkerError` report each run. |
| [`number_factoring.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/number_factoring.py) | Not a demo: `factor_largest_number`, the entry point that `demo_bounded_entry_point.py` runs in a bounded child. |
| [`precision_calculator.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/precision_calculator.py) | Not a demo: `PrecisionCalculatorTool`, the tool of your own that `demo_bounded_tool_evaluation.py` runs in an isolated child. |

## Try this next

1. In the capability-bag demo, add `str(private)` to the `path_prefixes` of `grants`. Part (c) then reads the secret.
2. In the egress demo, add `("quotes.example.net", 443)` to `ALLOWED_EGRESS`. The `stock_quote` body then runs.
3. In the screening demo, build the manager without `input_screen=`. The user turn and the tool result are then not screened, so the second request reaches the model. The manager still screens each tool input with `default_input_screen`, so the `save_note` call that quotes the phrase is refused.
