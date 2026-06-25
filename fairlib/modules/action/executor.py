# action/executor.py

import json
from typing import Optional

from pydantic import BaseModel, ValidationError

from fairlib.core.errors import (
    ToolInputValidationError,
    ToolInvocationError,
    ToolNotFoundError,
)
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry, ToolOutput
from fairlib.core.prompts.schema_render import render_schema_hint


class ToolExecutor(AbstractToolExecutor):
    """
    A concrete implementation of the AbstractToolExecutor. This class is
    responsible for safely finding and running tools that an agent decides
    to use. It acts as the "hands" of the agent, translating the agent's
    intent into a real action.

    It owns the seam between the planner's raw tool_input and the typed tool
    contract: find the tool, validate the input, normalize it into the tool's
    input schema, await the tool, and render its typed output back to the
    observation string. 
    
    Every failure on this path is raised as a typed ToolInvocationError. The agent 
    loop catches that typed error and turns it into the tool-failure observation.
    """
    def __init__(self, tool_registry: AbstractToolRegistry, security_manager: Optional[AbstractSecurityManager] = None):
        """
        Initializes the ToolExecutor.

        Args:
            tool_registry: An object that holds all the tools available to the
                           agent. This is how the executor finds the correct
                           tool to run.
            security_manager: An optional security component that can validate
                              inputs before they are passed to a tool, providing
                              a layer of protection.
        """
        self.tool_registry = tool_registry
        self.security_manager = security_manager

    async def aexecute(self, tool_name: str, tool_input: object) -> str:
        """
        Find the named tool, normalize and validate its input, run it, and
        return the rendered observation.

        Args:
            tool_name: The name of the tool to execute.
            tool_input: The raw input the planner produced for the tool.

        Returns:
            The rendered observation string from the tool's typed output.

        Raises:
            ToolInvocationError: on a missing tool, rejected input, a
                normalization failure, or a failure inside the tool.
        """
        try:
            tool = self.tool_registry.get_by_name(tool_name)
        except ToolNotFoundError as exc:
            # A hallucinated tool name is a tool failure from the agent's point
            # of view. Convert the typed lookup miss onto the tool-failure channel.
            raise ToolInvocationError(
                f"Tool '{tool_name}' not found.",
                tool_name=tool_name,
            ) from exc

        model = self._normalize_input(tool, tool_input)

        # Prompt-injection check on the validated input's content. The typed contract lets the
        # planner send a dict or a model, and the scanner only inspects strings - so scan the
        # normalized model's serialized form, which always carries every field's text, rather than
        # waving non-str input through. A rejected input is a tool failure.
        if self.security_manager and not self.security_manager.validate_input(model.model_dump_json()):
            raise ToolInvocationError(
                f"Input validation failed for tool '{tool_name}'.",
                tool_name=tool_name,
            )

        try:
            result = await tool.acall(model)
        except ToolInvocationError:
            # The tool already typed its own failure; let it propagate verbatim
            # so its tool_name and raw_output survive.
            raise
        except Exception as exc:
            # Any other exception from inside the tool becomes a typed failure
            # carrying the tool name, so the loop never sees a bare exception.
            raise ToolInvocationError(
                f"Tool '{tool_name}' raised during execution: {exc}",
                tool_name=tool_name,
                raw_output=str(exc),
            ) from exc

        if not isinstance(result, ToolOutput):
            # A tool that returns something other than its declared output
            # schema has broken the contract. Surface it as a typed failure
            # rather than letting a stray value reach the planner.
            raise ToolInvocationError(
                f"Tool '{tool_name}' returned {type(result).__name__}, "
                f"which is not a ToolOutput.",
                tool_name=tool_name,
            )

        return result.render()

    def _normalize_input(self, tool: AbstractTool, tool_input: object) -> BaseModel:
        """Turn the planner's raw tool_input into an instance of the tool's input schema.

        The planner may hand over an already-built model, a dict, or a string.
        A JSON object is validated against the schema directly (the structured
        multi-field call). A string with a single target field - a schema with
        one field, or one required field and the rest defaulted - is wrapped as
        that field, which is the common free-text tool (a calculator
        expression, a search query, a blob the tool parses itself). When a JSON
        object does not fit the schema but the schema has a single text target,
        the original text is wrapped instead, so a tool that parses its own
        input still receives it verbatim. Whatever the input shape, the schema's
        own model_validate is the authority: a value that does not satisfy the
        schema is rejected here, before dispatch, as a ToolInputValidationError.
        """
        schema = tool.input_schema
        try:
            if isinstance(tool_input, schema):
                return tool_input
            if isinstance(tool_input, BaseModel):
                return schema.model_validate(tool_input.model_dump())

            target = self._single_text_target(schema)

            if isinstance(tool_input, dict):
                try:
                    return schema.model_validate(tool_input)
                except ValidationError:
                    if target is not None:
                        return schema.model_validate({target: json.dumps(tool_input)})
                    raise

            if isinstance(tool_input, str):
                obj = self._maybe_json_object(tool_input)
                if obj is not None:
                    try:
                        return schema.model_validate(obj)
                    except ValidationError:
                        # A JSON-looking blob the tool wants to parse itself.
                        # Fall through to wrap it as the single text field.
                        pass
                if target is not None:
                    return schema.model_validate({target: tool_input})
                # No single target and not a JSON object: let pydantic parse the
                # string as JSON so it raises a precise error.
                return schema.model_validate_json(tool_input)

            return schema.model_validate(tool_input)
        except (ValidationError, ValueError, TypeError) as exc:
            # Carry the schema's field spec on the error so the agent loop can
            # coach the model with the same shape the catalog showed up front,
            # rather than leaving it to retry the same malformed call.
            raise ToolInputValidationError(
                f"Input for tool '{tool.name}' did not match its schema "
                f"{schema.__name__}: {exc}",
                tool_name=tool.name,
                raw_output=str(tool_input),
                schema_hint=render_schema_hint(schema),
            ) from exc

    @staticmethod
    def _single_text_target(schema: type) -> Optional[str]:
        """The field name a bare string should be wrapped into, or None.

        A schema with exactly one field, or with exactly one required field and
        all others defaulted, has an unambiguous home for a free-text input.
        Anything else (several required fields) does not, so a bare string can
        only be a structured-input error there.
        """
        fields = schema.model_fields
        if len(fields) == 1:
            return next(iter(fields))
        required = [name for name, field in fields.items() if field.is_required()]
        if len(required) == 1:
            return required[0]
        return None

    @staticmethod
    def _maybe_json_object(text: str) -> Optional[dict]:
        """Parse text as a JSON object, or return None if it is not one.

        Only a JSON object maps onto a multi-field schema. A bare JSON scalar
        (a number, a quoted string) is left alone so it can take the
        single-field wrapping path instead of being mis-normalized.
        """
        stripped = text.strip()
        if not stripped.startswith("{"):
            return None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
