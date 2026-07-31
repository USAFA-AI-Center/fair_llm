# tutorials/02_prompts_that_hold.py
"""Tutorial 02 - Prompts That Hold.

Tutorial 01 showed that what you send the model decides what you get
back. This tutorial turns that observation into engineering. You will
compose system prompts from fairlib's typed prompt parts instead of
pasting strings together, and then solve the problem every capstone
hits in week one: getting output STRUCTURED enough for actual code to
consume, validated against a schema, with automatic retry when the
model gets it wrong.

Requirements: a local HuggingFace model (torch plus transformers; a
GPU is recommended). Set FAIR_LLM_DEMO_MODEL to override the default.

Run as a script:              python tutorials/02_prompts_that_hold.py
Or step through the notebook: tutorials/02_prompts_that_hold.ipynb
"""

# %% [markdown]
# Tutorial 02 - Prompts That Hold.
#
# Your capstone needs the model to do a job, the same way, every time,
# not chat. Job-shaped prompting has two halves. The first is composing
# the instructions so that role, rules, and examples do not drift apart
# as your project grows, which is what PromptBuilder and its typed parts
# are for. The second is getting output a program can actually use:
# prose is for humans, but your code needs fields, and a guarantee that
# the fields are there, which is Pydantic-validated JSON wrapped in a
# retry loop.
#
# By the end you will have used PromptBuilder, RoleDefinition,
# FormatInstruction, and Example to assemble a system prompt; derived a
# JSON schema from a Pydantic model; stripped a markdown fence with
# strip_markdown_fence; and run the validate-and-retry pattern that
# closes the loop.

# %%
import json
import os
import sys

from pydantic import BaseModel, Field, ValidationError

try:
    # A script lives at tutorials/python/NN.py, so its parent's parent is
    # the tutorials directory.
    TUTORIALS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    # A notebook has no __file__; resolve tutorials/ from the working
    # directory, whether that is the notebooks folder, tutorials/ itself,
    # or the repo root.
    _cwd = os.getcwd()
    if os.path.basename(_cwd) == "notebooks":
        TUTORIALS_DIR = os.path.dirname(_cwd)
    elif os.path.isdir(os.path.join(_cwd, "tutorials")):
        TUTORIALS_DIR = os.path.join(_cwd, "tutorials")
    else:
        TUTORIALS_DIR = _cwd
# Add the repo root above tutorials/ so 'import fairlib' works from a
# checkout. TUTORIALS_DIR also anchors the shared _scratch folder the
# same way whether this runs as a script or a notebook.
sys.path.insert(0, os.path.dirname(TUTORIALS_DIR))

# %%
from fairlib import (
    Example,
    FormatInstruction,
    HuggingFaceAdapter,
    Message,
    PromptBuilder,
    RoleDefinition,
)
from fairlib.modules.planning.parse_helpers import strip_markdown_fence

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

print(f"Loading {MODEL_NAME}...")
llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=384)

# %% [markdown]
# Step 1: the job, a briefing formatter.
#
# The scenario is that aircrew radio in messy, free-form status reports,
# and Ops needs each one as a clean record: callsign, aircraft, souls on
# board, fuel, and whether an emergency is declared. Here is tonight's
# traffic.

# %%
RADIO_REPORT = (
    "uh center, this is REEF 41, flight of one F-16, we're uh, three "
    "point five hours of fuel remaining, four souls on board - correction, "
    "one soul on board, single seat - negative emergency at this time, "
    "requesting flight following to Bravo sector."
)
print(RADIO_REPORT)

# %% [markdown]
# Step 2: the first instinct, just ask.
#
# Ask for a summary and the model does fine for a human reader. But look
# at the output as a programmer: which characters are the callsign?
# Where does the fuel number start? You cannot write reliable code
# against free prose.

# %%
casual = llm.invoke(
    [Message(role="user", content=f"Summarize this radio report: {RADIO_REPORT}")]
)
print(casual.content)

# %% [markdown]
# Step 3: compose the prompt from typed parts.
#
# fairlib treats a system prompt as a small document assembled from
# typed items, each with one job. A RoleDefinition says who the model
# is. A FormatInstruction states a rule its output must follow. An
# Example is a worked demonstration, the few-shot learning the model
# imitates.
#
# PromptBuilder renders them into labeled sections. Because the parts
# are objects, your code can inspect, swap, and reuse them, and in
# tutorial 11 you will save and reload them as files. This same builder
# is what fairlib's agents use internally, so everything you learn here
# transfers directly.

# %%
builder = PromptBuilder()
builder.role_definition = RoleDefinition(
    "You are an operations desk formatter. You convert messy aircrew "
    "radio reports into precise structured records. You never invent "
    "information that is not in the report."
)
builder.format_instructions.append(
    FormatInstruction(
        "Reply with ONLY a JSON object matching the schema you are "
        "given. No commentary, no markdown fences. If the crew corrects "
        "themselves mid-report, record the corrected value."
    )
)
builder.examples.append(
    Example(
        'Report: "center, HAWK 22, two F-15s, five hours fuel, two souls '
        'each, no emergency"\n'
        'Record: {"callsign": "HAWK 22", "aircraft_type": "F-15", '
        '"souls_on_board": 4, "fuel_hours": 5.0, "emergency": false}'
    )
)

print(builder.build_system_prompt_string())

# %% [markdown]
# Step 4: define the record as a Pydantic model.
#
# The schema is code, not prose. Pydantic gives us both halves of the
# contract from one class: a JSON Schema to show the model, and a
# validator to check what comes back. If you have not met Pydantic, it
# is a library for defining data shapes as Python classes and validating
# raw data against them, and fairlib uses it everywhere.

# %%
class FlightRecord(BaseModel):
    callsign: str = Field(description="The flight's callsign, e.g. REEF 41")
    aircraft_type: str = Field(description="Airframe, e.g. F-16")
    souls_on_board: int = Field(description="Total persons aboard the flight")
    fuel_hours: float = Field(description="Hours of fuel remaining")
    emergency: bool = Field(description="True only if an emergency is declared")


print(json.dumps(FlightRecord.model_json_schema(), indent=2))

# %% [markdown]
# Step 5: extract, validate, retry.
#
# The loop below is the load-bearing pattern of this tutorial. It sends
# the composed system prompt, the schema, and the report; strips a
# markdown fence if the model wrapped its JSON in one, which models love
# doing, using the exact helper fairlib's own planners use; validates
# the result with the Pydantic model; and on failure tells the model
# precisely what was wrong and tries again.
#
# The error message is the retry prompt. You are not hoping the model
# behaves; you are checking, and correcting it with evidence.

# %%
def extract_record(report: str, max_attempts: int = 3) -> FlightRecord:
    schema = json.dumps(FlightRecord.model_json_schema(), indent=2)
    request = (
        f"JSON schema for the record:\n{schema}\n\n"
        f"Report: \"{report}\"\nRecord:"
    )
    messages = [
        Message(role="system", content=builder.build_system_prompt_string()),
        Message(role="user", content=request),
    ]
    for attempt in range(1, max_attempts + 1):
        raw = llm.invoke(messages).content
        candidate = strip_markdown_fence(raw.strip())
        try:
            record = FlightRecord.model_validate_json(candidate)
            print(f"attempt {attempt}: valid")
            return record
        except ValidationError as exc:
            print(f"attempt {attempt}: invalid - retrying with the error")
            messages.append(Message(role="assistant", content=raw))
            messages.append(
                Message(
                    role="user",
                    content=(
                        "That was not valid. Fix these problems and reply "
                        f"with ONLY the corrected JSON object:\n{exc}"
                    ),
                )
            )
    raise ValueError(f"no valid record after {max_attempts} attempts")


record = extract_record(RADIO_REPORT)
print()
print(record)
print("souls * fuel_hours =", record.souls_on_board * record.fuel_hours,
      " <- real typed fields, real code")

# %% [markdown]
# Debrief: what this means for your capstone.
#
# Prompts are composed from typed parts, not concatenated strings. Role,
# rules, and examples live in objects your code can manage. Structured
# output is a contract: the schema is shown to the model, a validator
# enforces it, and error-driven retry closes the loop. Note what the
# model did with "four souls - correction, one soul": the composed rules
# told it how to handle corrections. Keep extract_record in mind,
# because this exact pattern, schema in the prompt, validation on the
# reply, typed retry on failure, is how fairlib's agents call tools. In
# tutorial 03 the framework starts running that loop for you.
#
# Capstone connection. The bio-regenerative life-support capstone's
# fairlib layer is exactly this: telemetry and mission text in,
# validated structured analysis out. The space-situational-awareness
# project turns tracking chatter into records the same way, and every
# capstone that shows an LLM to a database, a dashboard, or another
# program crosses this bridge.
#
# Next: tutorial 03, 03_your_first_agent.py, is where the model stops
# just describing and starts doing - the ReAct loop, and the calculator
# redemption for tutorial 01's arithmetic disaster.
