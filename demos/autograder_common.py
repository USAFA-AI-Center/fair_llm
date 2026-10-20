# <NOT_REVIEWED>
# autograder_common.py
"""Helpers the two committee autograder demos share.

create_agent builds one committee seat, setup_knowledge_base indexes the
course materials the essay demo's fact checker searches, and format_report
renders a grade as a plain-text report. Every fairlib name here comes from
the fairlib package root. The demos run as scripts, so this folder is on
the import path and they import this file by its module name.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from fairlib import (
    AbstractChatModel,
    AbstractSecurityManager,
    AbstractTool,
    AgentEventBus,
    ChromaDBVectorStore,
    DocumentProcessor,
    FinalGrade,
    LongTermMemory,
    PromptBuilder,
    ReActPlanner,
    RoleDefinition,
    SentenceTransformerEmbedder,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)


def create_agent(
    llm: AbstractChatModel,
    role_description: str,
    tools: Optional[List[AbstractTool]] = None,
    stateless: bool = False,
    events: Optional[AgentEventBus] = None,
    *,
    security_manager: Optional[AbstractSecurityManager] = None,
    max_steps: Optional[int] = None,
    prompt_builder: Optional[PromptBuilder] = None,
) -> SimpleAgent:
    """Build a SimpleAgent with a ReActPlanner, a ToolExecutor and WorkingMemory.

    role_description becomes the planner's role definition, the role the
    model is prompted with. A toolless agent still gets a ToolExecutor over
    an empty ToolRegistry. stateless suits committee seats that plan every
    delegation fresh. Passing events shares one bus between the agent and
    its executor, so tool events reach the caller's subscribers.

    Args:
        security_manager: The manager the executor binds for every dispatch.
            A tool that runs code, such as CodeExecutionTool, needs one that
            reaches IsolationLevel.ISOLATED.
        max_steps: The agent's step ceiling per run; None keeps SimpleAgent's
            default.
        prompt_builder: The planner's PromptBuilder; None gives the planner
            its default one.
    """
    registry = ToolRegistry()
    for tool in tools or []:
        registry.register_tool(tool)
    planner = ReActPlanner(llm, registry, prompt_builder)
    planner.prompt_builder.role_definition = RoleDefinition(role_description)
    executor = ToolExecutor(registry, security_manager, events=events)
    # max_steps is passed only when given, so None keeps SimpleAgent's default.
    options: Dict[str, Any] = {} if max_steps is None else {"max_steps": max_steps}
    return SimpleAgent(
        llm,
        planner,
        executor,
        WorkingMemory(),
        stateless=stateless,
        events=events,
        **options,
    )


def setup_knowledge_base(materials_path: str) -> Optional[LongTermMemory]:
    """Index the course materials under materials_path for the fact checker.

    The folder is chunked with DocumentProcessor and embedded into an
    in-memory ChromaDB collection (the rag extra). A folder that holds no
    document DocumentProcessor reads gives None, said on stdout, and the
    essay demo then grades without its fact checker. Any other failure, such
    as a missing extra or an embedder that cannot load, is raised.
    """
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    print(f"Building the course knowledge base from {materials_path}")
    documents = DocumentProcessor().load_documents_from_folder(materials_path)
    if not documents:
        print(
            f"No course materials found in {materials_path}; "
            "grading without the fact checker."
        )
        return None
    # Telemetry off: the demo sends no product analytics on a user's behalf.
    client = chromadb.Client(ChromaSettings(anonymized_telemetry=False))
    store = ChromaDBVectorStore(
        embedder=SentenceTransformerEmbedder(),
        client=client,
        collection_name="course_kb",
    )
    store.add_documents(documents)
    print(f"Knowledge base ready: {len(documents)} chunks.")
    return LongTermMemory(store)


def _error_report(name: str, problem: str, raw: str) -> str:
    """A report that says why there is no grade and shows the raw output."""
    return f"GRADE REPORT FOR: {name}\n\n[ERROR]\n{problem}\n\nRaw output:\n{raw}"


def format_report(grade_json: str, filename: str) -> str:
    """Render the committee's final grade as a plain-text report.

    grade_json is a FinalGrade, the grading tool's result that nests one
    under a single "grade" key, or the {"error": ...} object a demo writes
    when a run fails. Output that is not JSON, or JSON that is not a valid
    grade, is reported as an error with the raw output below it, so the
    reader sees what the model wrote.
    """
    # The file name is collapsed to one line so it cannot break the frame.
    name = " ".join(filename.split())
    try:
        data = json.loads(grade_json, strict=False)
    except json.JSONDecodeError as exc:
        return _error_report(
            name, f"The final evaluation is not JSON: {exc.msg}.", grade_json
        )
    if not isinstance(data, dict):
        return _error_report(
            name, "The final evaluation is not a JSON object.", grade_json
        )
    if "error" in data:
        return f"GRADE REPORT FOR: {name}\n\n[ERROR]\n{data['error']}"
    if set(data) == {"grade"} and isinstance(data["grade"], dict):
        data = data["grade"]
    try:
        grade = FinalGrade.model_validate(data)
    except ValidationError as exc:
        return _error_report(
            name, f"The final evaluation is not a valid grade:\n{exc}", grade_json
        )

    out_of = sum(item.max_score for item in grade.graded_criteria)
    lines = [
        f"GRADE REPORT FOR: {name}",
        "=" * 40,
        f"FINAL SCORE: {grade.final_score} / {out_of}",
        "",
        "Overall feedback:",
        grade.overall_feedback.strip(),
        "",
        "Rubric breakdown:",
    ]
    for item in grade.graded_criteria:
        lines.append(
            f"- {item.criterion} ({item.score}/{item.max_score}): "
            f"{item.justification.strip()}"
        )
    return "\n".join(lines)
