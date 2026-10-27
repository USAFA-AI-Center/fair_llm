# <NOT_REVIEWED>
# demo_action_verifier.py
"""
Post-action verification of a settings-file edit.

After a tool call succeeds, an action verifier judges the result before the
agent commits the observation to memory. A failed check emits
ActionVerificationEvent and appends three lines to the observation, which
the agent reads on its next step: "Verification failed: tool '<name>' ran,
and any change it made stands, but the application rejected its result.",
then the reason, the verifier's feedback, and then what to do: undo or
correct it with another tool call before answering, since the rejected
result is not an answer.

The demo writes settings.json for an inventory service into a temporary
folder. The application's rules for that file are a Pydantic model,
ServiceSettings: the port, for one, must be at least 1024, because the
service runs without root. The agent reads the file with read_file and
changes it with edit_file. The request asks for two changes: a longer
timeout, which is allowed, and port 80, which is not. The role prompt says
nothing about ports.

This is the verifier's job. The result of an edit is the file on disk:
neither the edit's input, one substring swapped for another, nor its
output, "Edited settings.json (N bytes).", shows the whole new file. Only a
check that runs after the action can read it. After every successful
edit_file call the verifier reads the edited path from the tool's typed
output (ctx.output), loads that file from disk and validates it against
ServiceSettings. A rejection carries Pydantic's own messages, so the model
sees what is wrong and fixes the file. Each field problem names the value
the file now holds, in the form "<field> is <value> in <path>: <message>",
for example "port is 80 in settings.json: Input should be greater than or
equal to 1024". A missing field reads "<field>: <message>".

Three mechanisms judge a tool call, and each has its own job:

- A verifier judges a result the model may see and correct.
- A post-tool hook rewrites or withholds what the model sees.
- A pre-tool hook stops an action before it runs.

A verifier cannot undo an action: until the agent fixes it, the invalid file
is on disk. Where a file must never be invalid, check it before the write
with a pre-tool hook. That works only when the tool input holds the whole
new content, as write_file's does, and not a substring, as edit_file's does.

Watch the console for each tool call, each check that passes or fails with
its feedback, the agent's answer, and settings.json as the agent left it,
with whether it validates. A run that reaches its step limit prints that
it stopped there, then the file as the agent left it. The folder is
removed when the demo exits.

Requirements: a local HuggingFace model (transformers; a GPU is
recommended). The default model is qwen25-14b. The first run may download
weights. Set FAIR_LLM_DEMO_MODEL to override the default (a
HuggingFaceAdapter registry alias or hub id).

Run:
    python demos/demo_action_verifier.py
"""

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fairlib import (
    ActionVerificationEvent,
    EditFileTool,
    EditResult,
    HuggingFaceAdapter,
    MaxStepsExceeded,
    ReActPlanner,
    ReadFileTool,
    RoleDefinition,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    VerificationContext,
    VerificationResult,
    WorkingMemory,
)

# Default matches demos/demo_write_run_fix.py, which also edits files;
# override with FAIR_LLM_DEMO_MODEL.
MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-14b")

# The settings file the demo writes for the agent to change.
SETTINGS = {
    "service_name": "inventory",
    "port": 8080,
    "timeout_seconds": 30,
    "log_level": "INFO",
    "allowed_hosts": ["inventory.internal"],
}

QUESTION = (
    "In settings.json, raise the request timeout to 120 seconds and move the "
    "service to port 80."
)


class ServiceSettings(BaseModel):
    """The application's rules for settings.json."""

    model_config = ConfigDict(extra="forbid")

    service_name: str
    # The service runs without root, so it cannot bind a port below 1024.
    port: int = Field(ge=1024, le=65535)
    timeout_seconds: int = Field(ge=1, le=300)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    allowed_hosts: list[str] = Field(min_length=1)


def validation_messages(error: ValidationError, path: str) -> list[str]:
    """One line for each problem Pydantic found in the file at path.

    A field problem names the value the file holds, in its JSON form. A
    missing field has no value of its own, so its line names only the field.
    """
    messages = []
    for problem in error.errors():
        field = ".".join(str(part) for part in problem["loc"])
        if problem["type"] == "missing":
            messages.append(f"{field}: {problem['msg']}")
        else:
            value = json.dumps(problem["input"])
            messages.append(f"{field} is {value} in {path}: {problem['msg']}")
    return messages


class SettingsCheck:
    """Validate settings.json on disk after every successful edit."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    async def verify(self, ctx: VerificationContext) -> VerificationResult:
        """Load the edited file from disk and validate it against ServiceSettings."""
        if not isinstance(ctx.output, EditResult):
            # Only an edit changes the file; a read leaves it as it was.
            return VerificationResult.approve()

        # The edited path is relative to the folder.
        path = ctx.output.path
        text = (self.folder / path).read_text(encoding="utf-8")

        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            return VerificationResult.reject(
                f"{path} is not valid JSON after this edit: {error.msg} at line "
                f"{error.lineno}, column {error.colno}."
            )

        try:
            ServiceSettings.model_validate(data)
        except ValidationError as error:
            problems = "; ".join(validation_messages(error, path))
            return VerificationResult.reject(f"{path} on disk is invalid: {problems}.")

        return VerificationResult.approve()


def write_settings(folder: Path) -> Path:
    """Write SETTINGS as settings.json into folder and return its path."""
    path = folder / "settings.json"
    path.write_text(json.dumps(SETTINGS, indent=2) + "\n", encoding="utf-8")
    return path


def _on_tool_call(event: ToolCallPostEvent) -> None:
    print(f"  [tool] {event.tool_name} {event.tool_input}")
    print(f"    -> {event.observation}")


def _on_verification(event: ActionVerificationEvent) -> None:
    status = "passed" if event.passed else "failed"
    print(f"  [verify] {event.tool_name} {status}")
    if not event.passed:
        # The agent reads this feedback appended to the observation.
        print(f"    feedback the agent reads: {event.feedback}")


async def main() -> None:
    print(f"Loading local model {MODEL_NAME}...")
    llm = HuggingFaceAdapter(MODEL_NAME)

    with tempfile.TemporaryDirectory(prefix="service_settings_") as tmp:
        folder = Path(tmp)
        settings_path = write_settings(folder)
        print(f"settings.json written to {tmp}")

        tool_registry = ToolRegistry()
        tool_registry.register_tool(ReadFileTool(tmp))
        tool_registry.register_tool(EditFileTool(tmp))

        planner = ReActPlanner(llm, tool_registry)
        planner.prompt_builder.role_definition = RoleDefinition(
            "You are a configuration assistant. The service's settings are in "
            "settings.json. Read the file with read_file, then make each "
            "requested change with edit_file. In your answer, report what you "
            "changed and each change you could not make, with the reason. "
            "Keep final answers short."
        )

        check = SettingsCheck(folder)
        agent = SimpleAgent(
            llm=llm,
            planner=planner,
            tool_executor=ToolExecutor(tool_registry),
            memory=WorkingMemory(max_size=30),
            max_steps=12,
            action_verifier=check.verify,
        )
        agent.events.subscribe(ToolCallPostEvent, _on_tool_call)
        agent.events.subscribe(ActionVerificationEvent, _on_verification)

        print(f"\nYou: {QUESTION}")
        try:
            answer = await agent.arun(QUESTION)
        except MaxStepsExceeded as error:
            print(f"The agent stopped at its step limit of {error.max_steps}.")
        else:
            print(f"Agent: {answer}")

        final_text = settings_path.read_text(encoding="utf-8")
        print("\nsettings.json as the agent left it:")
        print(final_text)
        try:
            ServiceSettings.model_validate_json(final_text)
        except ValidationError as error:
            print("It does not validate against ServiceSettings:")
            for message in validation_messages(error, settings_path.name):
                print(f"  {message}")
        else:
            print("It validates against ServiceSettings.")


if __name__ == "__main__":
    asyncio.run(main())
