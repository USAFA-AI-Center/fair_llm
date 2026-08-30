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
from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import SideEffect, ToolOutput
from fairlib.core.limits import exception_text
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


class GradeEssayFromRubricTool(AbstractTool[GradeEssayInput]):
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
        Generate the structured grade, retrying once on invalid JSON.

        Args:
            tool_input: The essay and analyses needed to grade it.

        Returns:
            A GradeResult wrapping the validated FinalGrade.

        Raises:
            ToolInvocationError: when no valid grade could be produced after
                the retry budget, or on an unexpected failure.
        """
        logger.info("RubricAligner is generating final structured grade for essay.")
        max_retries = 2
        last_error = ""
        input_data = tool_input.model_dump()
        for attempt in range(max_retries):
            try:
                prompt = self.EXTRACTION_PROMPT_TEMPLATE.format(
                    schema=json.dumps(FinalGrade.model_json_schema(), indent=2),
                    **input_data,
                )
                response = await self.llm.ainvoke(
                    [Message(role="system", content=prompt)], temperature=0.7
                )
                response_text = response.content

                # Strip the markdown fence an LLM sometimes wraps JSON in.
                if response_text.strip().startswith("```json"):
                    response_text = response_text.strip()[7:-3]

                validated_grade = FinalGrade.model_validate_json(response_text)
                return GradeResult(grade=validated_grade)
            except (ValidationError, json.JSONDecodeError) as e:
                last_error = str(e)
                logger.warning(
                    f"Structured essay grade validation failed (attempt {attempt + 1}/{max_retries}): {last_error}"
                )
            except Exception as e:
                logger.error(
                    f"Unexpected error in GradeEssayFromRubricTool: {exception_text(e)}",
                    exc_info=True,
                )
                raise ToolInvocationError(
                    "An unexpected error occurred during final grading.",
                    tool_name=self.name,
                    raw_output=exception_text(e),
                ) from e
        logger.error("Final attempt to generate valid grade JSON failed.")
        raise ToolInvocationError(
            f"Failed to generate valid grade JSON after {max_retries} attempts. Last error: {last_error}",
            tool_name=self.name,
            raw_output=last_error,
        )


class GradeCodeFromRubricTool(AbstractTool[GradeCodeInput]):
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
        Generate the structured grade, retrying once on invalid JSON.

        Args:
            tool_input: The code submission and analyses needed to grade it.

        Returns:
            A GradeResult wrapping the validated FinalGrade.

        Raises:
            ToolInvocationError: when no valid grade could be produced after
                the retry budget, or on an unexpected failure.
        """
        logger.info("RubricAligner is generating final structured grade for code.")
        max_retries = 2
        last_error = ""
        input_data = tool_input.model_dump()
        for attempt in range(max_retries):
            try:
                prompt = self.EXTRACTION_PROMPT_TEMPLATE.format(
                    schema=json.dumps(FinalGrade.model_json_schema(), indent=2),
                    **input_data,
                )
                response = await self.llm.ainvoke(
                    [Message(role="system", content=prompt)], temperature=0.7
                )
                response_text = response.content
                if response_text.strip().startswith("```json"):
                    response_text = response_text.strip()[7:-3]
                validated_grade = FinalGrade.model_validate_json(response_text)
                return GradeResult(grade=validated_grade)
            except (ValidationError, json.JSONDecodeError) as e:
                last_error = str(e)
                logger.warning(
                    f"Structured code grade validation failed (attempt {attempt + 1}/{max_retries}): {last_error}"
                )
            except Exception as e:
                logger.error(
                    f"Unexpected error in GradeCodeFromRubricTool: {exception_text(e)}",
                    exc_info=True,
                )
                raise ToolInvocationError(
                    "An unexpected error occurred during final grading.",
                    tool_name=self.name,
                    raw_output=exception_text(e),
                ) from e
        logger.error("Final attempt to generate valid code grade JSON failed.")
        raise ToolInvocationError(
            f"Failed to generate valid grade JSON after {max_retries} attempts. Last error: {last_error}",
            tool_name=self.name,
            raw_output=last_error,
        )
