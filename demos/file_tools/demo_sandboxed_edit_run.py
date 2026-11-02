# <NOT_REVIEWED>
"""
An agent fixes a bug with the file tools and checks the fix in a sandboxed shell.

Overview:
    A tiny project's check script fails. A SimpleAgent with the read, edit and
    shell tools, all confined to the project directory, finds the bug, edits the
    source and reruns the check. Last, an isolated read_file with no capability
    bag reads inside its root and is refused outside it.

Teaches:
    - ShellTool, EditFileTool, ReadFileTool: tools confined to one root directory
    - ShellTool(executables=): the host programs the shell's child may run
    - WriteFileTool(max_bytes=), EditFileTool(max_bytes=): the most bytes one
        write or edit commits
    - ToolCallPostEvent.output: a call's typed result, read here as a
        ShellResult, a WriteResult or an EditResult
    - CapabilityBag, SecurityManager: the grants every tool call is held to
    - IsolationLevel.ISOLATED: set on a tool to run each call in a confined child
    - BoundedRunEvent: one event per child run, with the level it reached

You will see:
    Each tool call with its input and result (a shell run as its command, exit
    code and output, a write or edit as its path, size and new text), a
    BoundedRunEvent per shell call, the agent's answer, the last check's
    ShellResult and the fixed calculator.py on disk; last, the read outside
    the root refused with a typed error.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 30 GB
    - Sandbox: Linux x86_64 with Landlock ABI 4 or later and seccomp
    - Model: Qwen/Qwen2.5-14B-Instruct

Run:
    python demos/file_tools/demo_sandboxed_edit_run.py
"""

import asyncio
import tempfile
from pathlib import Path

from fairlib import (
    AgentEventBus,
    BoundedRunEvent,
    CapabilityBag,
    ChatModel,
    EditFileTool,
    EditResult,
    FairlibError,
    GlobTool,
    GrepTool,
    HuggingFaceAdapter,
    IsolationLevel,
    ListDirTool,
    LocalWorkspace,
    ReActPlanner,
    ReadFileTool,
    RoleDefinition,
    SecurityManager,
    ShellResult,
    ShellTool,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    WriteFileTool,
    WriteResult,
    settings,
    settings_overlay,
)

MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"

# Every shell call that passes no timeout of its own runs under this one.
SHELL_TIMEOUT_SECONDS = 60

# The host programs the shell's child may run; sh and python3 are always added.
# The check needs only python3, and the shell tool's description names this set
# to the model.
SHELL_PROGRAMS = ("python3", "ls", "cat")

# The most bytes one write_file or edit_file call may commit; a larger write is
# refused with a ToolInvocationError the model reads.
WRITE_MAX_BYTES = 4096

# What the shell's isolated child can and cannot do with the bag built below.
CONFINEMENT_CLAIM = (
    "Commands run in a confined child. It writes only its declared root cut to "
    "the capability bag's path prefixes (here, the project root) and its own "
    "scratch directory; it reads only those plus the interpreter, the system "
    "libraries, fairlib's code "
    "and the declared programs; it opens no network or listening socket (only a "
    "connected Unix stream pair); it can still read any path's metadata and see "
    "which processes exist."
)


# A tiny project whose check script fails because add() returns only its first
# argument. The agent is not told where the bug is; it has to find calculator.py,
# fix the return line, and run the check to confirm. The fix is a single
# unique-substring edit.
FIXTURE_FILES = {
    "README.md": (
        "# Calc\n\nA toy math package. Run `python3 run_checks.py` to verify it.\n"
    ),
    "app/__init__.py": "",
    "app/calculator.py": (
        "def add(a, b):\n"
        "    # Should return the sum of its two arguments.\n"
        "    return a\n"
    ),
    "run_checks.py": (
        "from app.calculator import add\n\n"
        "result = add(2, 3)\n"
        "assert result == 5, f'add(2, 3) returned {result}, expected 5'\n"
        "print('All checks passed.')\n"
    ),
}

QUESTION = (
    "Running 'python3 run_checks.py' in this project fails. Find the cause, fix "
    "the source file responsible, and then run the check again with the shell "
    "tool to confirm it passes. Report what the bug was and the final check output."
)


def build_fixture(root: Path) -> None:
    """Write the sample project tree under root."""
    for relative, content in FIXTURE_FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def on_bounded_run(event: BoundedRunEvent) -> None:
    """Print one child run: which tool ran, at which level, and how it ended."""
    achieved = event.achieved.value if event.achieved is not None else "none"
    print(
        f"[BoundedRunEvent] tool={event.tool_name} "
        f"required={event.required.value} achieved={achieved} "
        f"outcome={event.outcome.value} duration={event.duration_seconds:.2f}s"
    )


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call: the tool, its input, and what it returned."""
    print(f"  [{event.tool_name}] {event.tool_input!r}")
    output = event.output
    if isinstance(output, ShellResult):
        print(f"    $ {output.command}")
        print(f"    exit_code={output.exit_code} timed_out={output.timed_out}")
        print(f"    stdout:\n{output.stdout.rstrip()}")
        print(f"    stderr:\n{output.stderr.rstrip()}")
    elif isinstance(output, (WriteResult, EditResult)):
        print(f"    {output.path}: {output.bytes_written} bytes, now reads:")
        if output.excerpt is None:
            print("    (too long to show)")
        else:
            print(output.excerpt)
    elif event.succeeded:
        # A read or a search: the observation is the result as the model read it.
        print(event.observation)
    else:
        print(f"    failed:\n{event.observation}")


async def main():
    print(
        f"Loading {MODEL_NAME} via the HuggingFaceAdapter (first run downloads weights)..."
    )
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )

    # The shell's isolated child reads its timeout from
    # limits.shell.default_timeout_seconds; the overlay sets it for this run
    # and restores the settings when the run ends.
    shell_timeout = {"limits.shell.default_timeout_seconds": SHELL_TIMEOUT_SECONDS}
    with tempfile.TemporaryDirectory() as tmp, settings_overlay(shell_timeout):
        root = Path(tmp).resolve()
        build_fixture(root)

        # One capability bag for the whole executor: the tools by capability,
        # the agent's own model, and the project root. Each tool declares its
        # root as its path grant, and the bag's path prefixes are the ceiling
        # that declaration is cut to, so the shell writes only the root even
        # when a bag grants wider read prefixes for other tools.
        model_id = llm.describe_config().model_name
        bag = CapabilityBag.from_grants(
            tools=["shell.exec", "filesystem.read", "filesystem.write"],
            path_prefixes=[str(root)],
            models=[model_id],
        )
        # The manager runs bounded and isolated work on the workspace it is given, here this host.
        security = SecurityManager.from_settings(settings, LocalWorkspace())
        print(
            "Isolation levels this host reaches: "
            + ", ".join(sorted(level.value for level in security.available_levels()))
        )
        print(
            "Each shell call runs under a "
            f"{settings.limits.shell.default_timeout_seconds} s timeout."
        )
        print(CONFINEMENT_CLAIM)

        registry = ToolRegistry()
        shell = ShellTool(root, executables=SHELL_PROGRAMS)
        tools = (
            ListDirTool(root),
            GlobTool(root),
            GrepTool(root),
            ReadFileTool(root),
            EditFileTool(root, max_bytes=WRITE_MAX_BYTES),
            WriteFileTool(root, max_bytes=WRITE_MAX_BYTES),
            shell,
        )
        for tool in tools:
            registry.register_tool(tool)
        print(f"Tools: {list(registry.get_all_tools())}")
        print(f"The shell's child may run: {', '.join(shell.executables)}")
        print(f"Project root: {root}\n")

        executor = ToolExecutor(registry, security.with_capability_bag(bag))

        planner = ReActPlanner(llm, registry)
        planner.prompt_builder.role_definition = RoleDefinition(
            "You are a software-fixing agent working inside one project directory. "
            "You answer by navigating and changing files, then running the project "
            "to verify. Work one step at a time: grep or read to locate the bug, "
            "edit_file to fix it (old_string must be unique), then use the shell "
            "tool to run the check. Do not guess paths you have not seen."
        )

        agent = SimpleAgent(
            llm=llm,
            planner=planner,
            tool_executor=executor,
            memory=WorkingMemory(),
            max_steps=30,
        )
        agent.events.subscribe(BoundedRunEvent, on_bounded_run)
        agent.events.subscribe(ToolCallPostEvent, on_tool_call)
        # The shell results, kept so the last check's output can be shown whole.
        shell_results: list[ShellResult] = []

        def keep_shell_result(event: ToolCallPostEvent) -> None:
            if isinstance(event.output, ShellResult):
                shell_results.append(event.output)

        agent.events.subscribe(ToolCallPostEvent, keep_shell_result)

        print(f"Task:\n  {QUESTION}\n")
        print("Running sandboxed edit-run loop...\n")
        answer = await agent.arun(QUESTION)
        print("=" * 60)
        print("Agent answer:")
        print(answer)
        print("=" * 60)

        if shell_results:
            last = shell_results[-1]
            print(f"\nThe last shell call's ShellResult: $ {last.command}")
            print(f"exit_code={last.exit_code} timed_out={last.timed_out}")
            print(f"stdout:\n{last.stdout.rstrip()}")
            print(f"stderr:\n{last.stderr.rstrip()}")
        else:
            print("\nThe agent never ran the shell tool.")

        # Show the ground truth so a human watching can confirm the agent really
        # changed the file on disk, not just claimed to.
        print("\nFinal app/calculator.py on disk:")
        print((root / "app" / "calculator.py").read_text())

        # With no capability bag the declaration alone applies: an isolated
        # read_file reaches its own root, and nothing outside it. The bus is
        # bound on the executor and the manager, so the child run and the call
        # print as events here too.
        print("\n" + "=" * 60)
        bagless = SecurityManager(LocalWorkspace())
        reader = ReadFileTool(root)
        reader.isolation = IsolationLevel.ISOLATED
        reader_registry = ToolRegistry()
        reader_registry.register_tool(reader)
        reader_bus = AgentEventBus()
        reader_bus.subscribe(BoundedRunEvent, on_bounded_run)
        reader_bus.subscribe(ToolCallPostEvent, on_tool_call)
        bagless.bind_event_bus(reader_bus)
        reader_executor = ToolExecutor(reader_registry, bagless, events=reader_bus)
        print(f"No bag; read_file declares {reader.path_grants}.")
        async with reader_executor.run():
            text = await reader_executor.aexecute(
                "read_file", {"path": "app/calculator.py"}
            )
            print(f"Isolated read_file of app/calculator.py with no bag:\n{text}")

            with tempfile.TemporaryDirectory() as elsewhere:
                outside = Path(elsewhere).resolve() / "secret.txt"
                outside.write_text("Outside the root; never read.\n")
                escape = f"../{outside.parent.name}/secret.txt"
                print(
                    f"\nIsolated read_file of {escape!r}, outside the root, with no bag:"
                )
                try:
                    await reader_executor.aexecute("read_file", {"path": escape})
                    print("  read (this line should never print)")
                except FairlibError as exc:
                    print(f"  refused: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
