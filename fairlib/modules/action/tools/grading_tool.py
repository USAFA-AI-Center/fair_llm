# fairlib.modules.action/tools/grading_tool.py
"""
Structured grading tools.

These tools take the analyses produced by other worker agents (content, style,
fact checks, test results) and use the LLM to synthesize them into a validated
FinalGrade, so every rubric criterion is addressed. GradeEssayFromRubricTool
grades written essays; GradeCodeFromRubricTool grades programming assignments.
"""

import json
from typing import Optional, Sequence, Tuple

from pydantic import BaseModel, Field, ValidationError

from fairlib import AbstractTool, FinalGrade
from fairlib.core.errors import PlannerParseError, ToolInvocationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import SideEffect, ToolOutput
from fairlib.core.json_utils import load_leading_json
from fairlib.core.limits import exact_isinstance, exact_str, exception_text
from fairlib.core.log import get_logger
from fairlib.core.message import Message
from fairlib.modules.mal.egress_targets import (
    declared_egress_for_llm,
    is_local_llm_adapter,
)

logger = get_logger(__name__)


class GradeResult(ToolOutput):
    """A validated grade, rendered as indented JSON."""

    grade: FinalGrade

    def render(self) -> str:
        return self.grade.model_dump_json(indent=2)


class GradeEssayInput(BaseModel):
    """The essay and the analyses needed to grade it against the rubric."""

    rubric: str = Field(description="The grading rubric.")
    content_feedback: str = Field(description="The content analysis of the essay.")
    style_feedback: str = Field(description="The writing-style analysis of the essay.")
    fact_check_results: str = Field(
        description="The fact-checking results for the essay."
    )
    essay: str = Field(description="The full essay to grade.")


class GradeCodeInput(BaseModel):
    """The code submission and the analyses needed to grade it against the rubric."""

    rubric: str = Field(description="The grading rubric.")
    test_results: str = Field(description="The unit-test results for the submission.")
    static_analysis: str = Field(
        description="The static-analysis findings for the submission."
    )
    logic_review: str = Field(
        description="The logic and efficiency review of the submission."
    )
    code: str = Field(description="The full code submission to grade.")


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


# The refusal for a grade that grades no criterion: an empty list is no
# grade of the submission, however it totals.
_NO_CRITERIA = (
    "graded_criteria: The grade has no criteria; grade each criterion of the rubric."
)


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
    tool: AbstractTool, llm: AbstractChatModel, prompt: str
) -> GradeResult:
    """Ask the model for a FinalGrade, returning each refusal to it to correct.

    The response is read leniently (load_leading_json: a markdown fence,
    raw newlines inside strings and trailing prose are accepted) and then
    validated as a FinalGrade. A grade with no criteria is refused as well,
    since it grades nothing. A refused response goes back to the model
    with the reason, up to the attempt budget.
    """
    messages = [Message(role="system", content=prompt)]
    reason = ""
    for attempt in range(1, _GRADE_ATTEMPTS + 1):
        try:
            response = await llm.ainvoke(messages, temperature=0.7)
        except Exception as exc:
            logger.error(
                f"Unexpected error in {tool.name}: {exception_text(exc)}",
                exc_info=True,
            )
            raise ToolInvocationError(
                "An unexpected error occurred during final grading.",
                tool_name=tool.name,
                raw_output=exception_text(exc),
            ) from exc
        response_text = exact_str(response.content)
        try:
            data, _ = load_leading_json(response_text)
            grade = FinalGrade.model_validate(data)
        except (ValidationError, json.JSONDecodeError, PlannerParseError) as exc:
            reason = _refusal_reason(exc)
        else:
            if grade.graded_criteria:
                return GradeResult(grade=grade)
            reason = _NO_CRITERIA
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


class GradeEssayFromRubricTool(AbstractTool):
    """
    A tool to generate a structured JSON grade for a written essay by synthesizing
    content, style, and fact-checking analyses.
    """

    name = "grade_essay_from_rubric"
    description = "Generates a structured JSON grade for an essay, synthesizing all provided analyses."
    input_schema = GradeEssayInput
    output_schema = GradeResult
    # Calls the LLM to synthesize the grade.
    side_effect = SideEffect.EXTERNAL
    reaches_network = True

    # The prompt casts the model as a form-filling assistant so its output is
    # the JSON object and nothing else.
    EXTRACTION_PROMPT_TEMPLATE = """
You are a meticulous teaching assistant filling out a JSON grading form for an essay. Your response MUST be ONLY the JSON object conforming to the schema. Evaluate the essay against each criterion using the rubric and all provided analyses.

**Grading Rubric:** {rubric}
**Content Analysis:** {content_feedback}
**Writing Style Analysis:** {style_feedback}
**Fact-Checking Results:** {fact_check_results}
**JSON Schema to Generate:** ```json
{schema}
```
**Full Essay to Grade:**
---
{essay}
---
Your JSON Output:
"""

    def __init__(
        self,
        llm: AbstractChatModel,
        *,
        network_egress: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> None:
        self.llm = llm
        _wire_grading_network_egress(self, llm, network_egress=network_egress)

    async def acall(self, tool_input: GradeEssayInput) -> ToolOutput:
        """
        Generate the structured grade, sending each refusal back to the model.

        Args:
            tool_input: The essay and analyses needed to grade it.

        Returns:
            A GradeResult wrapping the validated FinalGrade.

        Raises:
            ToolInvocationError: when no valid grade was produced within the
                attempt budget, or on an unexpected failure.
        """
        logger.info("RubricAligner is generating final structured grade for essay.")
        prompt = self.EXTRACTION_PROMPT_TEMPLATE.format(
            schema=_grade_schema_text(), **tool_input.model_dump()
        )
        return await _generate_grade(self, self.llm, prompt)


class GradeCodeFromRubricTool(AbstractTool):
    """
    A tool to generate a structured JSON grade for a programming assignment by
    synthesizing test results, static analysis, and logic reviews.
    """

    name = "grade_code_from_rubric"
    description = "Generates a structured JSON grade for a programming assignment."
    input_schema = GradeCodeInput
    output_schema = GradeResult
    # Calls the LLM to synthesize the grade.
    side_effect = SideEffect.EXTERNAL
    reaches_network = True

    EXTRACTION_PROMPT_TEMPLATE = """
You are a teaching assistant filling out a JSON grading form for a programming assignment. Your response MUST be ONLY the JSON object.

**Grading Rubric:** {rubric}
**Test Results:** {test_results}
**Static Analysis:** {static_analysis}
**Logic & Efficiency Review:** {logic_review}
**JSON Schema to Generate:** ```json
{schema}
```
**Full Code Submission:**
---
{code}
---
Your JSON Output:
"""

    def __init__(
        self,
        llm: AbstractChatModel,
        *,
        network_egress: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> None:
        self.llm = llm
        _wire_grading_network_egress(self, llm, network_egress=network_egress)

    async def acall(self, tool_input: GradeCodeInput) -> ToolOutput:
        """
        Generate the structured grade, sending each refusal back to the model.

        Args:
            tool_input: The code submission and analyses needed to grade it.

        Returns:
            A GradeResult wrapping the validated FinalGrade.

        Raises:
            ToolInvocationError: when no valid grade was produced within the
                attempt budget, or on an unexpected failure.
        """
        logger.info("RubricAligner is generating final structured grade for code.")
        prompt = self.EXTRACTION_PROMPT_TEMPLATE.format(
            schema=_grade_schema_text(), **tool_input.model_dump()
        )
        return await _generate_grade(self, self.llm, prompt)
