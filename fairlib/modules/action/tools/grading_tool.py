# <NOT_REVIEWED>
# fairlib.modules.action/tools/grading_tool.py
"""
Structured grading tools.

These tools read a rubric, a submission and the analyses other worker agents
wrote about it (content, style, fact checks, test results) from files of
their case folder, and use the LLM to synthesize them into a validated
FinalGrade, so every rubric criterion is addressed. GradeEssayFromRubricTool
grades written essays; GradeCodeFromRubricTool grades programming
assignments.
"""

import json
from pathlib import Path
from typing import Annotated, Any, List, Optional, Sequence, Tuple

from pydantic import AfterValidator, BaseModel, Field, ValidationError

from fairlib import AbstractTool, FinalGrade
from fairlib.core.errors import (
    FairlibError,
    PlannerParseError,
    ToolInvocationError,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import SideEffect, ToolOutput
from fairlib.core.json_utils import read_leading_json
from fairlib.core.limits import (
    exact_int,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message
from fairlib.modules.action.tools._rooted import (
    RootedContentTool,
    checked_relative_path,
    looks_binary,
)
from fairlib.modules.mal.egress_targets import (
    declared_egress_for_llm,
    is_local_llm_adapter,
)

logger = get_logger(__name__)

# A file of the case folder, named by its path relative to the tool's root.
_CaseFile = Annotated[str, AfterValidator(checked_relative_path)]


def _case_file(holds: str) -> Any:
    """The field of a file that holds the given text, relative to the root."""
    return Field(
        description=(
            f"Path of the file holding {holds}, relative to the tool's root directory."
        )
    )


class GradeResult(ToolOutput):
    """A validated grade, rendered as indented JSON."""

    grade: FinalGrade

    def render(self) -> str:
        return self.grade.model_dump_json(indent=2)


class GradeEssayInput(BaseModel):
    """The files of the essay, its rubric and the analyses needed to grade it."""

    rubric_file: _CaseFile = _case_file("the grading rubric")
    essay_file: _CaseFile = _case_file("the full essay to grade")
    content_feedback_file: _CaseFile = _case_file("the content analysis of the essay")
    style_feedback_file: _CaseFile = _case_file(
        "the writing-style analysis of the essay"
    )
    fact_check_results_file: _CaseFile = _case_file(
        "the fact-checking results for the essay"
    )


class GradeCodeInput(BaseModel):
    """The files of the code submission, its rubric and the analyses needed to grade it."""

    rubric_file: _CaseFile = _case_file("the grading rubric")
    code_file: _CaseFile = _case_file("the full code submission to grade")
    test_results_file: _CaseFile = _case_file(
        "the unit-test results for the submission"
    )
    static_analysis_file: _CaseFile = _case_file(
        "the static-analysis findings for the submission"
    )
    logic_review_file: _CaseFile = _case_file(
        "the logic and efficiency review of the submission"
    )


def _wire_grading_network_egress(
    tool: AbstractTool,
    llm: AbstractChatModel,
    *,
    network_egress: Optional[Sequence[Tuple[str, int]]] = None,
) -> None:
    """Set static egress for grading tools: derived, local sentinel, or fail-closed."""
    from fairlib.core.interfaces.tools import VERIFIED_NO_AGENT_SIDE_EGRESS

    if network_egress is not None:
        tool.network_egress = network_egress
        return
    derived = declared_egress_for_llm(llm)
    if derived is not None:
        tool.network_egress = derived
    elif is_local_llm_adapter(llm):
        tool.network_egress = VERIFIED_NO_AGENT_SIDE_EGRESS


# How many responses the model gets to produce a valid grade: the first,
# then one per refusal sent back to it.
_GRADE_ATTEMPTS = 3


def _grade_schema_text() -> str:
    """The FinalGrade schema a grader fills; the total is not part of it."""
    return json.dumps(FinalGrade.model_json_schema(), indent=2)


def _refusal_reason(exc: Exception) -> str:
    """Name what was wrong with a refused grade, one line per problem."""
    if exact_isinstance(exc, ValidationError):
        lines = []
        for error in exc.errors(include_url=False, include_input=False):
            where = ".".join(str(part) for part in error["loc"]) or "grade"
            lines.append(f"{where}: {error['msg']}")
        return "\n".join(lines)
    return f"The response is not valid JSON: {exception_text(exc)}"


def _correction_request(reason: str) -> str:
    return (
        "That grade was refused:\n"
        f"{reason}\n"
        "Reply with the corrected JSON object only, conforming to the schema."
    )


async def _generate_grade(
    tool: AbstractTool, llm: AbstractChatModel, system_prompt: str, request: str
) -> GradeResult:
    """Ask the model for a FinalGrade, returning each refusal to it to correct.

    The request is [system(system_prompt), user(request)]: the system turn
    is fairlib's fixed grading instruction and the grade schema, and the
    rubric, the analyses and the submission, which a model or a user wrote,
    travel in the user turn. The response is read leniently
    (read_leading_json: a markdown fence, raw newlines inside strings and
    trailing prose are accepted) and then validated as a FinalGrade. A
    refused response (no JSON value, a value the reader refuses, or a grade
    that fails validation) goes back to the model with the reason as an
    assistant turn and a user correction, up to the attempt budget.

    The call carries no sampling option of its own: it runs at the run's
    generation options (arun(..., generation_options=...)) over the
    model's configured defaults, so greedy grading is the grading model's
    configuration. A failed model call is the tool's typed failure
    through ToolInvocationError.wrap, which keeps a DegradedResponse's
    kind and retryability, and is never retried here.
    """
    messages = [
        Message(role="system", content=system_prompt),
        Message(role="user", content=request),
    ]
    reason = ""
    for attempt in range(1, _GRADE_ATTEMPTS + 1):
        try:
            response = await llm.ainvoke(messages)
        except Exception as exc:
            failure = ToolInvocationError.wrap(tool.name, exc)
            logger.warning(
                f"{tool.name}: the grading call failed "
                f"({failure.kind.value}): {exception_type_name(exc)}: "
                f"{exception_text(exc)}",
                exc_info=not exact_isinstance(exc, FairlibError),
            )
            raise failure from exc
        response_text = exact_str(response.content)
        try:
            data, _ = read_leading_json(response_text)
            return GradeResult(grade=FinalGrade.model_validate(data))
        except (ValidationError, PlannerParseError) as exc:
            reason = _refusal_reason(exc)
        logger.warning(
            f"{tool.name}: grade refused (attempt {attempt}/{_GRADE_ATTEMPTS}): "
            f"{reason}"
        )
        messages = [
            *messages,
            Message(role="assistant", content=response_text),
            Message(role="user", content=_correction_request(reason)),
        ]
    raise ToolInvocationError(
        f"No grade was produced: {_GRADE_ATTEMPTS} responses were refused. "
        f"The last refusal: {reason}",
        tool_name=tool.name,
        raw_output=reason,
    )


class _RubricGradingTool(RootedContentTool):
    """The grading flow both rubric tools share: read the case files, then grade.

    Each input field names a file of the tool's root; the field's name
    without its _file suffix is the placeholder the request template fills
    with that file's text. Each file is read under the read tool's own
    limit, limits.files.max_read_bytes (0 reads whole files), as ReadFileTool
    reads one, since its text goes into the model's prompt as a read file's
    does; a file past it is refused, typed and naming it, rather than graded
    cut short.
    """

    output_schema = GradeResult
    # Calls the LLM to synthesize the grade.
    side_effect = SideEffect.EXTERNAL
    reaches_network = True

    GRADER_INSTRUCTIONS_TEMPLATE: str
    GRADING_REQUEST_TEMPLATE: str

    def __init__(
        self,
        llm: AbstractChatModel,
        root: "str | Path | None",
        *,
        network_egress: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> None:
        """Grade with llm from the files of root, the case folder.

        Raises:
            ConfigurationError: root is missing or not a directory.
        """
        from fairlib.core.config import resolve_setting

        super().__init__(root)
        cap = resolve_setting(None, "limits", "files", "max_read_bytes")
        self._max_read_bytes = exact_int(
            0 if cap is None else cap, f"{type_name(self)} max_read_bytes"
        )
        self.llm = llm
        _wire_grading_network_egress(self, llm, network_egress=network_egress)

    def _read_texts(self, *candidates: str) -> List[str]:
        """The UTF-8 text of each file, each within the read limit.

        A file past limits.files.max_read_bytes is refused rather than cut,
        so the grade never rests on part of a file. A binary file is refused
        as the read tool refuses one, and a file that is not UTF-8 text is
        refused rather than decoded into replacement characters, so nothing
        mangled reaches the model.
        """
        cap = self._max_read_bytes or None
        texts: List[str] = []
        for candidate in candidates:
            data = self._read_bytes(candidate, cap)
            if cap is not None and len(data) > cap:
                raise ToolInvocationError(
                    f"File '{candidate}' is larger than the {cap} bytes a file "
                    "read may hold (limits.files.max_read_bytes).",
                    tool_name=self.name,
                    retryable=False,
                )
            if looks_binary(data):
                raise ToolInvocationError(
                    f"File '{candidate}' appears to be binary; refusing to read.",
                    tool_name=self.name,
                )
            try:
                texts.append(data.decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise ToolInvocationError(
                    f"File '{candidate}' is not UTF-8 text; save it as UTF-8.",
                    tool_name=self.name,
                ) from exc
        return texts

    async def _grade_from_files(self, tool_input: BaseModel) -> ToolOutput:
        """Read the case files tool_input names, then generate the grade.

        Each refusal of the model's grade goes back to it to correct.

        Raises:
            ToolInvocationError: when a file is missing, outside the root, not
                a regular file, binary, not UTF-8 text or past the read
                limit; when no valid grade was produced within the attempt
                budget; or on an unexpected failure.
        """
        paths = tool_input.model_dump()
        texts = self._read_texts(*paths.values())
        contents = {
            field.removesuffix("_file"): text for field, text in zip(paths, texts)
        }
        logger.info(f"{self.name} is generating the final structured grade.")
        system_prompt = self.GRADER_INSTRUCTIONS_TEMPLATE.format(
            schema=_grade_schema_text()
        )
        request = self.GRADING_REQUEST_TEMPLATE.format(**contents)
        return await _generate_grade(self, self.llm, system_prompt, request)


class GradeEssayFromRubricTool(_RubricGradingTool):
    """
    A tool to generate a structured JSON grade for a written essay by synthesizing
    content, style, and fact-checking analyses.

    It reads the rubric, the essay and each analysis from a file of its root,
    the case folder, named by a path relative to it, under the rules of the
    rooted file tools: a path out of the root is refused, and so is a missing
    file (an analysis not written yet), a binary file, one that is not
    UTF-8 text and one past limits.files.max_read_bytes, each as a
    ToolInvocationError naming it, before the model is called.

    The grading call samples as the model is configured, under the run's
    generation options: to grade greedily, configure the grading model
    greedy (HuggingFaceAdapter(..., do_sample=False), or temperature 0 for
    an API model).
    """

    name = "grade_essay_from_rubric"
    description = (
        "Generates a structured JSON grade for an essay, synthesizing all "
        "provided analyses. Each input is the path of a file relative to the "
        "tool's root directory: the rubric, the essay, and the content, style "
        "and fact-check analyses. A file that does not exist yet is reported "
        "as missing."
    )
    input_schema = GradeEssayInput

    async def acall(self, tool_input: GradeEssayInput) -> ToolOutput:
        """
        Generate the structured grade from the case files, sending each
        refusal back to the model.

        Args:
            tool_input: The paths of the essay, its rubric and its analyses.

        Returns:
            A GradeResult wrapping the validated FinalGrade.

        Raises:
            ToolInvocationError: when a file is missing, outside the root, not
                a regular file, binary, not UTF-8 text or past the read
                limit; when no valid grade was produced within the attempt
                budget; or on an unexpected failure.
        """
        return await self._grade_from_files(tool_input)

    # The system turn casts the model as a form-filling assistant so its
    # output is the JSON object and nothing else; it holds fairlib's own text
    # and the schema only. The request carries the rubric, the analyses and
    # the essay, the text the case files hold.
    GRADER_INSTRUCTIONS_TEMPLATE = """
You are a meticulous teaching assistant filling out a JSON grading form for an essay. Your response MUST be ONLY the JSON object conforming to the schema. Evaluate the essay in the user's message against each criterion using the rubric and all analyses given there.

**JSON Schema to Generate:** ```json
{schema}
```
"""

    GRADING_REQUEST_TEMPLATE = """
**Grading Rubric:** {rubric}
**Content Analysis:** {content_feedback}
**Writing Style Analysis:** {style_feedback}
**Fact-Checking Results:** {fact_check_results}
**Full Essay to Grade:**
---
{essay}
---
Your JSON Output:
"""


class GradeCodeFromRubricTool(_RubricGradingTool):
    """
    A tool to generate a structured JSON grade for a programming assignment by
    synthesizing test results, static analysis, and logic reviews.

    It reads the rubric, the code and each review from a file of its root,
    as GradeEssayFromRubricTool does. Sampling is the grading model's
    configuration under the run's generation options, as for
    GradeEssayFromRubricTool.
    """

    name = "grade_code_from_rubric"
    description = (
        "Generates a structured JSON grade for a programming assignment. Each "
        "input is the path of a file relative to the tool's root directory: "
        "the rubric, the code, the test results, the static analysis and the "
        "logic review. A file that does not exist yet is reported as missing."
    )
    input_schema = GradeCodeInput

    async def acall(self, tool_input: GradeCodeInput) -> ToolOutput:
        """
        Generate the structured grade from the case files, sending each
        refusal back to the model.

        Args:
            tool_input: The paths of the code submission, its rubric and its analyses.

        Returns:
            A GradeResult wrapping the validated FinalGrade.

        Raises:
            ToolInvocationError: when a file is missing, outside the root, not
                a regular file, binary, not UTF-8 text or past the read
                limit; when no valid grade was produced within the attempt
                budget; or on an unexpected failure.
        """
        return await self._grade_from_files(tool_input)

    # As for the essay tool: fairlib's instruction and the schema in the
    # system turn, the case files' rubric, reviews and code in the user turn.
    GRADER_INSTRUCTIONS_TEMPLATE = """
You are a teaching assistant filling out a JSON grading form for a programming assignment. Your response MUST be ONLY the JSON object. Grade the submission in the user's message using the rubric and the reviews given there.

**JSON Schema to Generate:** ```json
{schema}
```
"""

    GRADING_REQUEST_TEMPLATE = """
**Grading Rubric:** {rubric}
**Test Results:** {test_results}
**Static Analysis:** {static_analysis}
**Logic & Efficiency Review:** {logic_review}
**Full Code Submission:**
---
{code}
---
Your JSON Output:
"""
