<!-- guide: ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", sections "Practical Security Considerations", "Technical Implementation:"; ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "What the Executor Does Around Every Call", "Declaring What a Tool Touches" -->

# How to harden input

Harden an agent's input when users you do not trust write its requests, or when its tools read text from outside.
Hardening is opt-in, and off by default.

## 1. Give the executor a security manager

The `SecurityManager` acts only when you pass it to the `ToolExecutor`:

```python
from fairlib import LocalWorkspace, SecurityManager, ToolExecutor

manager = SecurityManager(LocalWorkspace())
executor = ToolExecutor(registry, manager)
```

Before each tool runs, the manager screens the call's input with `default_input_screen`.
[The input screen](../concepts/security.md#the-input-screen) says what that screen matches.
A call it rejects never reaches the tool, and the model reads the refusal:

```text
The call to tool 'room_finder' was refused: Its input holds text the security screen does not allow, and any call whose input holds that text is refused the same way. It has no result, and the same call will be refused again.
```

## 2. Screen user turns and tool results too

Pass a screen as `input_screen=`.
It then also judges each user turn and each tool result, as [the input screen](../concepts/security.md#the-input-screen) explains:

```python
from fairlib import default_input_screen

manager = SecurityManager(LocalWorkspace(), input_screen=default_input_screen)
```

## 3. Write a screen of your own

This screen refuses any text that holds a US Social Security number.
Your screen replaces `default_input_screen` for tool input as well.

```python
import re

from fairlib import SimpleAgent, Verdict

SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


async def refuse_ssn(text: str) -> Verdict:
    if SSN.search(text):
        return Verdict.reject("text holds a Social Security number")  # (1)!
    return Verdict.approve()


manager = SecurityManager(LocalWorkspace(), input_screen=refuse_ssn)
executor = ToolExecutor(registry, manager)  # (2)!
agent = SimpleAgent(llm, planner, tool_executor=executor)
```

1.  The reason goes to the log, never to the caller or the model.
2.  The new manager acts only through an executor, as in step 1.

## 4. Catch a refused request

When the screen rejects the user turn, `arun` raises `InvalidAgentInputError`.
No run starts, and nothing is written to the session log:

```python
from fairlib import InvalidAgentInputError

try:
    print(await agent.arun("My SSN is 123-45-6789. Where does CS 210 meet?"))
except InvalidAgentInputError as refusal:
    print("Refused:", refusal)
```

## 5. Redact before anything is stored

A perception turns what `arun` receives into the user `Message`.
It runs before the screen, the session log and the model, so redaction belongs there:

```python
from fairlib import Message

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


async def redact_emails(raw: object) -> Message:
    return Message.user(EMAIL.sub("[email]", str(raw)))


agent = SimpleAgent(llm, planner, tool_executor=executor, perception=redact_emails)
```

## The result

```text
Refused: The request holds text the security screen does not allow, so no run starts.
```

A clean request runs.
Its user turn in the session log reads `[email]` in place of each address.

??? note "Limit where tools connect"
    A tool that opens network connections declares `reaches_network = True` and lists each `(host, port)` in `network_egress`.
    Give the manager an allowlist, and the executor checks each target before dispatch:

    ```python
    manager = SecurityManager(
        LocalWorkspace(), allowed_egress=[("status.example.edu", 443)]
    )
    ```

    A target off the list fails the call with `NetworkEgressDeniedError`, before the tool body runs.
    With an allowlist set, a tool that reaches the network without naming its hosts is refused.

## See also

- Concept: [Security](../concepts/security.md), including the capability bag, authorizers and where a tool runs.
- Demos in `demos/security/`:
    - [`demo_input_validation.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/demo_input_validation.py): a perception that redacts, and a screen that judges each user turn, tool input and tool result;
    - [`demo_network_egress.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/demo_network_egress.py): an egress allowlist;
    - [`demo_secure_configuration.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/demo_secure_configuration.py): a capability bag that grants only what an agent may use;
    - [`demo_ask_before_writes.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/demo_ask_before_writes.py), [`demo_bounded_tool_evaluation.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/demo_bounded_tool_evaluation.py) and [`demo_bounded_entry_point.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/security/demo_bounded_entry_point.py): ask a person before a write, and run compute in bounded children.
- Guide: chapter "Advanced Capabilities - From Single Agents to Collaborative Systems", section "Practical Security Considerations".
