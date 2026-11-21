<!-- guide: ch11 "The Agent's Toolkit: Building and Integrating Tools", sections "What the Executor Does Around Every Call", "A Tool Builder Checklist"; ch05 "Core Framework Modules (A Deep Dive)", section "The Architectural Heart: core/interfaces/"; ch12 "The Horizon - Present Power and Future Potential", section "What fairlib Already Does Well"; ch10 "The Network - Architecting Agent Communication", section "Implement a New AbstractCommunicator" -->

# How to run conformance

Run a conformance suite on a component you wrote before an agent depends on it.
Every interface in `fairlib/core/interfaces/` ships a suite in `fairlib.conformance`.
The suite holds your component to the contract, with no model.

## 1. Declare a case for your component

Each interface has its own case.
A case's `make` builds a fresh component for each check:

| You wrote | Case |
|---|---|
| A tool (`AbstractTool`) | `ToolCase` |
| A model adapter (`AbstractModelAdapter`) | `ModelAdapterCase` |
| A vector store (`AbstractVectorStore`) | `VectorStoreCase` |
| An input screen (`InputScreen`) | `InputScreenCase` |
| A communicator (`AbstractCommunicator`) | `CommunicatorCase` |
| A session store (`AbstractSessionStore`) | `SessionStoreCase` |
| A planner (`AbstractPlanner`) | `PlannerCase` |

`fairlib.conformance` holds the rest, one case per interface.
For the room finder from [How to add a tool](add-a-tool.md), the case names a call that must succeed and one the tool must refuse:

```python
from fairlib import ToolCase

case = ToolCase(
    make=RoomFinderTool,
    example_input={"course": "CS 210"},  # (1)!
    failing_input={"course": "CS 999"},  # (2)!
    parallel_inputs=({"course": "CS 210"}, {"course": "CS 364"}),  # (3)!
)
```

1.  A call that must succeed.
2.  A call the tool must refuse with `ToolInvocationError`.
3.  Two inputs whose observations differ.
    A `READ_ONLY` tool gets them in one batch, so the suite checks that parallel calls do not cross.

A screen of your own gets an `InputScreenCase`.
The screen here is `refuse_ssn` from [How to harden input](harden-input.md#3-write-a-screen-of-your-own).
The case names a text the screen must approve and one it must reject:

```python
from fairlib import InputScreenCase

screen_case = InputScreenCase(
    make=lambda: refuse_ssn,
    never_fails=True,  # (1)!
    clean="Where does CS 210 meet?",
    flagged="My SSN is 123-45-6789.",
)
```

1.  The screen never raises, so the suite skips the check for a typed failure.

## 2. Run the suite

`check_conformance` is the one entry of every suite.
Await it, and print its report:

```python
import asyncio

from fairlib import check_conformance


async def main() -> None:
    report = await check_conformance(case)
    print(report.render())


asyncio.run(main())
```

`check_conformance` runs every check and returns a `ConformanceReport`.
Its checks never raise.

## 3. Read the report

The report gives each check one line: passed, failed, not applicable, or not observed.
Its first line is the verdict.
For the room finder it begins:

```text
RoomFinderTool (AbstractTool): not proven, 1 check(s) not observed
  passed         name: room_finder
  passed         description: 84 chars
  passed         input_schema: RoomInput, 1 required field(s)
  ...
  not_observed   observation_backstop: observation of 31 chars is too short to cut with a marker
```

A report with a check not observed says "not proven" rather than "conforms".
Here the room finder's observation is too short for the backstop check to cut.

To act on the report in code, read its fields:

```python
if report.failures:  # (1)!
    for finding in report.failures:
        print(finding.check, finding.detail)
```

1.  `report.ok` is true only when the component conforms.
    `report.not_observed` holds the checks that did not run.

## The result

Run `check_conformance(screen_case)` on the screen's case from step 1.
Its report says "conforms":

```text
InputScreen (InputScreen): conforms
  passed         is_callable: make returned a callable function
  ...
  not_applicable failure_is_typed: the case declares it never fails
  ...
  passed         runs_with_partners: the InputScreen answered, and the run answered 'Done.'
```

A case without `never_fails`, `clean` and `flagged` leaves three checks not observed, and its report says "not proven".
The last row of every suite runs your component through a real `SimpleAgent`.

## See also

- Concept: [Tools](../concepts/tools.md#prove-a-tool), the section on proving a tool.
- Demos in `demos/conformance/`:
    - [`demo_tool_conformance.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/conformance/demo_tool_conformance.py): a tool and a broken twin that returns an error string;
    - [`demo_input_screen_conformance.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/conformance/demo_input_screen_conformance.py): a screen of your own, proved, then run under a security manager;
    - [`demo_vector_store_conformance.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/conformance/demo_vector_store_conformance.py): a vector store of your own, proved, then searched from an agent;
    - [`demo_chat_model_conformance.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/conformance/demo_chat_model_conformance.py): the model adapter suite on a local adapter, then three live probes.
- Guide: chapter "The Agent's Toolkit: Building and Integrating Tools", section "What the Executor Does Around Every Call".
