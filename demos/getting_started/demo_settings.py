# <NOT_REVIEWED>
"""
Where fairlib's settings come from, how far an override reaches, and one cap at work.

Overview:
    fairlib reads one settings file into a validated AppSettings singleton at
    import. The demo prints where that file came from and reads a few values,
    loads a second file over it with configure_settings and loads the first
    one back, then overrides one value for a single block with
    settings_overlay and shows a misspelled key refused. Last, a real agent
    reads a long logbook through a tool twice: once with the packaged
    settings, and once inside an overlay that turns on
    limits.observation.max_result_chars, so the second run's model reads
    only the head of the logbook. That cap was picked because its effect is
    text: the observation printed is exactly what the model read.

Teaches:
    - __version__, settings: the installed fairlib version and the
        AppSettings singleton every component reads
    - FAIR_LLM_SETTINGS, configure_settings: where the singleton is loaded
        from, and loading another file into it in place
    - settings_overlay: an override validated up front, live inside its
        block and restored after it
    - ConfigurationError: the refusal of a settings path that does not exist
    - limits.observation.max_result_chars: the cap on one tool result the
        model reads, 0 (unlimited) by default

You will see:
    The version, the settings source and a few values; the same values after
    configure_settings loads a short file and after the packaged file is
    loaded back; the cap inside and after an overlay block; the refusal of a
    misspelled key; then, for each of the two agent runs, the observation
    the model read and the agent's answer.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/getting_started/demo_settings.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel

from fairlib import (
    AbstractTool,
    AppSettings,
    ChatModel,
    ConfigurationError,
    HuggingFaceAdapter,
    ReActPlanner,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCallPostEvent,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    WorkingMemory,
    __version__,
    configure_settings,
    settings,
    settings_overlay,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# A settings file holds only what it sets. Every section it leaves out takes
# the schema's default, not the packaged file's value.
SHORT_SETTINGS_FILE = """\
api_keys: {}
models:
  local_qwen:
    provider: huggingface
    model_name: qwen25-7b
default_model: local_qwen
limits:
  observation:
    max_result_chars: 500
"""

# The cap the agent runs under in part 3, in characters. settings.yml says of
# limits.observation.max_result_chars: "one tool result or failure text in
# the observation". The cut text ends with a marker, and the cap counts it.
OBSERVATION_CAP = 400

LOGBOOK = "\n".join(
    [
        "Station logbook, north ridge weather post.",
        "Day 1: Arrived and unpacked. Wind 12 knots from the west. Signed: Sgt. Reyes.",
        "Day 2: Calibrated the barometer against the reference. Signed: Sgt. Reyes.",
        "Day 3: Snow overnight, 20 cm. Cleared the antenna mast. Signed: Cpl. Haines.",
        "Day 4: Generator serviced, oil changed, filters replaced. Signed: Cpl. Haines.",
        "Day 5: Fog all day, visibility under 100 m. No outside work. Signed: Sgt. Reyes.",
        "Day 6: Resupply flight landed at 14:10 with fuel and food. Signed: Lt. Okafor.",
        "Day 7: Anemometer bearing replaced after it seized. Signed: Cpl. Haines.",
        "Day 8: Clear skies. Ran the full sensor check, all green. Signed: Sgt. Reyes.",
        "Day 9: Packed the spare parts crate for return. Signed: Cpl. Haines.",
        "Day 10: Handed the post to the relief team at 09:00 and flew out. "
        "Signed: Lt. Okafor.",
    ]
)

QUESTION = (
    "Read the station logbook. What does its final entry report, and who signed it?"
)


class NoInput(BaseModel):
    pass


class LogbookTool(AbstractTool):
    name = "read_logbook"
    description = "Return the full text of the weather station's logbook."
    input_schema = NoInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: NoInput, context: ToolCallContext) -> ToolOutput:
        return TextResult(result=LOGBOOK)


def show_settings(label: str, current: AppSettings) -> None:
    """Print a few values read from the settings singleton."""
    print(f"{label}:")
    print(f"  default_model: {current.default_model}")
    print(f"  models: {sorted(current.models)}")
    print(
        f"  tool_dispatch.max_actions_per_turn: {current.tool_dispatch.max_actions_per_turn}"
    )
    print(
        "  limits.observation.max_result_chars: "
        f"{current.limits.observation.max_result_chars}"
    )


def build_agent(llm: ChatModel) -> SimpleAgent:
    """An agent with the logbook tool. Its executor reads the cap when it is built."""
    registry = ToolRegistry()
    registry.register_tool(LogbookTool())
    agent = SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=4,
    )
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)
    return agent


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print the observation the model read for one tool call."""
    print(f"  [{event.tool_name}] the model read {len(event.observation)} characters:")
    for line in event.observation.splitlines():
        print(f"    {line}")


async def main() -> None:
    # Part 1: where settings come from
    print(f"fairlib {__version__}")
    # At import, fairlib loads the file FAIR_LLM_SETTINGS names, or the
    # packaged fairlib/config/settings.yml when the variable is unset.
    source = os.environ.get("FAIR_LLM_SETTINGS") or "the packaged settings.yml"
    print(f"Settings loaded at import from: {source}")
    show_settings("At import", settings)

    # configure_settings loads a file into the singleton in place, so the
    # settings name imported above sees the new values. Every section is
    # replaced, not merged: the models map now holds only the short file's
    # alias, and a section the file leaves out takes the schema default.
    with tempfile.TemporaryDirectory() as folder:
        short_file = Path(folder) / "settings.yml"
        short_file.write_text(SHORT_SETTINGS_FILE, encoding="utf-8")
        print(f"\nThe short file:\n{SHORT_SETTINGS_FILE}")
        configure_settings(short_file)
        show_settings("After configure_settings(short_file)", settings)

    # With no path, configure_settings resolves the file the way import did.
    configure_settings()
    show_settings("After configure_settings()", settings)

    # Part 2: how far an override reaches
    # settings_overlay maps dotted paths to values. It validates every value
    # before it changes anything, applies them for the block, and restores
    # the previous values when the block ends, normally or by a raise.
    overlay = {"limits.observation.max_result_chars": OBSERVATION_CAP}
    print(f"\nOverlay: {overlay}")
    with settings_overlay(overlay):
        print(
            "  inside the block, limits.observation.max_result_chars = "
            f"{settings.limits.observation.max_result_chars}"
        )
    print(
        "  after the block, limits.observation.max_result_chars = "
        f"{settings.limits.observation.max_result_chars}"
    )

    misspelled = {"limits.observation.max_result_char": OBSERVATION_CAP}
    print(f"\nOverlay with a misspelled key: {misspelled}")
    try:
        with settings_overlay(misspelled):
            pass
    except ConfigurationError as exc:
        print(f"  refused: {exc}")

    # Part 3: one limits.* cap in a real agent run
    print(f"\nLoading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    print(f"The logbook tool returns {len(LOGBOOK)} characters.")
    print(f"Question: {QUESTION}")

    print(
        "\nRun 1, packaged settings (limits.observation.max_result_chars = "
        f"{settings.limits.observation.max_result_chars}):"
    )
    agent = build_agent(llm)
    answer = await agent.arun(QUESTION)
    print(f"Answer: {answer}")

    print(f"\nRun 2, inside settings_overlay({overlay}):")
    # The agent is built inside the block, because its executor reads the
    # cap when it is constructed.
    with settings_overlay(overlay):
        agent = build_agent(llm)
        answer = await agent.arun(QUESTION)
    print(f"Answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
