"""Demo: structured trace export from a full SimpleAgent/ReAct loop.

Run with:
    PYTHONPATH=. python demos/demo_structured_trace_export.py
"""

import asyncio
from pprint import pprint

from demo_agentic_support import ScriptedChatModel, StaticLookupTool, build_agent, react_json


async def main() -> None:
    llm = ScriptedChatModel(
        [
            react_json(
                "static_lookup",
                "FAIR trace",
                "The user asked about trace export, so I should inspect the demo fact store.",
            ),
            react_json(
                "final_answer",
                "Structured trace export records each agent step and tool call on the event bus.",
                "The lookup observation answers the request, so I can return the final answer.",
            ),
        ]
    )
    agent = build_agent(
        llm,
        [StaticLookupTool({"FAIR trace": "TraceRecorder subscribes to the event bus."})],
    )

    trace = await agent.arun_with_trace(
        "Show the trace for a lookup run.",
        trace_metadata={"demo": "structured-trace-export"},
    )

    print("Final output:", trace.output)
    print("Recorded event types:", [event.event_type for event in trace.events])
    print("Grouped steps:")
    pprint(trace.to_dict()["steps"])


if __name__ == "__main__":
    asyncio.run(main())
