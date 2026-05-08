# fairlib.modules.agent/simple_agent.py

"""
The Simple Agent module.

This module contains SimpleAgent, the primary concrete implementation of a
reasoning agent in the FAIR-LLM framework. It is the core workhorse that
powers most single-agent and worker-agent systems.

SimpleAgent orchestrates the fundamental cognitive cycle of an AI agent. It
connects the brain (the Planner), the hands (the Tool Executor), and the
memory into a cohesive loop, allowing the agent to perform multi-step
reasoning to solve problems. This loop is commonly known as the ReAct
(Reason + Act) pattern.

arun() runs a single ReAct cycle. arun_with_validator() runs the same loop
under a consumer-supplied async validator and re-runs on rejection with
the validator's feedback inserted as a corrective system message. The
retry path goes back through the same loop — no planner bypass — so all
typed-error contracts are preserved.
"""

import difflib
import logging
from dataclasses import replace
from typing import Awaitable, Callable, List, Optional, Tuple, Union

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import (
    FairlibError,
    InvalidAgentInputError,
    MaxStepsExceeded,
    PlannerParseError,
    ToolInvocationError,
    ValidatorError,
    ValidatorRejectedError,
)
from fairlib.core.events import ResponseRepeatEvent, Verdict
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action, FinalAnswer, Message, Thought
from fairlib.core.prompts import AgentCapability

logger = logging.getLogger(__name__)


# Public type alias for the validator contract handed to arun_with_validator.
# The validator is async; sync validators wrap trivially in `async def`. The
# response is the only argument — any extra context the validator needs is
# the consumer's closure. Returning a Verdict is the contract; raising any
# other exception is treated as a validator bug and wrapped in
# ValidatorError.
Validator = Callable[[str], Awaitable[Verdict]]


class SimpleAgent(BaseAgent):
    """
    An agent that uses a planner to reason and act in a loop. It can be
    configured to be stateful (for conversations) or stateless (for
    single-task execution as a worker).
    """
    def __init__(
        self,
        llm: AbstractChatModel,
        planner: AbstractPlanner,
        tool_executor: AbstractToolExecutor,
        memory: AbstractMemory,
        max_steps: int = 10,
        stateless: bool = False,
        capability: Optional['AgentCapability'] = None,
        role_description: Optional[str] = None,
        on_response_repeat: Optional[Callable[[ResponseRepeatEvent], None]] = None,
        similarity_threshold: float = 0.95,
    ):
        """
        Initializes the SimpleAgent.

        Args:
            llm: The language model that powers the agent's planner.
            planner: The planning component that decides the next action.
            tool_executor: The component that executes tool actions.
            memory: The memory system for storing conversation history.
            max_steps: The maximum number of reasoning steps to prevent loops.
            stateless: If True, the agent clears its memory before each run,
                       making it suitable as a worker agent. Defaults to False.
            on_response_repeat: Optional single-subscriber callback fired
                exactly once per detected near-duplicate response across
                arun_with_validator retries. Synchronous by design;
                consumers needing async work spawn their own task.
                Subscriber exceptions are caught and logged so a
                misbehaving subscriber cannot break the agent loop.
            similarity_threshold: Threshold (0.0 to 1.0) above which
                consecutive responses are considered near-duplicates.
                Default 0.95 catches near-identical output without
                false-positives on genuine variation. Uses
                difflib.SequenceMatcher.ratio().
        """
        self.llm = llm
        self.planner = planner
        self.tool_executor = tool_executor
        self.memory = memory
        self.max_steps = max_steps
        self.stateless = stateless
        self.capability = capability
        self.role_description: str = "A helpful AI assistant."
        self.on_response_repeat = on_response_repeat
        self.similarity_threshold = similarity_threshold

    def _normalize_user_input(
        self, user_input: Union[str, Message]
    ) -> Tuple[Message, str]:
        """Normalize the public user_input to (Message, current_request).

        Shared by arun and arun_with_validator so the input-validation
        contract is identical across both entry points.
        """
        if isinstance(user_input, Message):
            if user_input.role != "user":
                raise InvalidAgentInputError(
                    f"SimpleAgent received a Message with role="
                    f"{user_input.role!r}; the user-turn entry point "
                    f"requires role='user'."
                )
            return user_input, user_input.content
        return Message(role="user", content=user_input), user_input

    async def arun(self, user_input: Union[str, Message]) -> str:
        """Run the agent's reasoning loop and return the final answer.

        Implements the ReAct cycle: plan, act, observe, repeat until the
        planner returns a FinalAnswer or max_steps is reached.

        Args:
            user_input: Either a plain string (the agent constructs a
                default user Message internally) or a pre-built Message
                with role="user". The Message form lets callers attach
                importance="pinned" or metadata to the user turn so
                those signals survive summarization in SummarizingMemory.

        Raises:
            InvalidAgentInputError: when user_input is a Message whose
                role is not "user". The user-turn entry point is
                contractually a user message; rejecting other roles
                early prevents silent memory corruption.
            PlannerParseError: when the planner fails to produce a
                parsable response on two consecutive attempts. The
                retry attempt with a corrective system message is
                handled internally; this surfaces only when retry is
                exhausted.
            AdapterError: when the LLM provider itself fails (timeout,
                quota, malformed response). Re-prompting cannot help.
            MaxStepsExceeded: when the loop reaches max_steps without
                the planner producing a FinalAnswer. Carries the
                accumulated history on partial_history.

        Returns:
            The agent's final answer as a string. Never returns a
            placeholder or apology copy on failure; failures raise.
        """
        # For stateless worker agents, clear memory at the start of each task.
        if self.stateless:
            self.memory.clear()

        user_msg, current_request = self._normalize_user_input(user_input)

        response, _ = await self._arun_loop(
            initial_turn_messages=[user_msg],
            initial_request=current_request,
            commit_final_answer=True,
        )
        return response

    async def arun_with_validator(
        self,
        user_input: Union[str, Message],
        validator: Validator,
        max_retries: int = 2,
    ) -> str:
        """Run the agent under a validator; retry on rejection with feedback.

        On each attempt the agent runs its full ReAct loop through arun()'s
        internal logic — no planner bypass, no direct LLM calls — so every
        typed-error contract from arun() (PlannerParseError, AdapterError,
        ToolInvocationError, MaxStepsExceeded) is preserved across retries.
        The rejected assistant turn is NOT written to memory; the
        validator's feedback IS written as a normal-importance system
        message before the next attempt so the LLM has corrective context
        in history.

        Default max_retries=2 caps total work at 3 attempts (1 original +
        2 corrective). The cost characteristic is up to
        (max_retries + 1) * max_steps LLM calls in the worst case.

        Args:
            user_input: Either a plain string or a pre-built Message with
                role="user", same as arun().
            validator: Async callable receiving the agent's response and
                returning a Verdict. Pure pass/fail oracle on the response
                string; any extra context the validator needs is the
                consumer's closure. A validator that raises is treated as
                a consumer bug and surfaces as ValidatorError; the retry
                loop aborts.
            max_retries: How many corrective retries to attempt after the
                first rejection. max_retries=0 means a single attempt
                with no retry on rejection. Default 2.

        Raises:
            InvalidAgentInputError: same as arun().
            ValidatorRejectedError: when every attempt was rejected.
                Carries last_response, last_feedback, attempt_count.
            ValidatorError: when the validator itself raises. Original
                exception preserved on __cause__.
            PlannerParseError, AdapterError, MaxStepsExceeded: propagate
                from arun()'s typed-error contract; not caught here.

        Returns:
            The first response the validator approves. Never returns a
            rejected response.
        """
        if max_retries < 0:
            raise InvalidAgentInputError(
                f"max_retries must be >= 0, got {max_retries}."
            )

        # For stateless worker agents, clear memory at the start of each task.
        if self.stateless:
            self.memory.clear()

        user_msg, current_request = self._normalize_user_input(user_input)

        # Pre-commit the user message so retry attempts do not re-add it.
        # On approve, the final answer is committed manually below; on
        # reject, only the validator-feedback system message is added.
        self.memory.add_message(user_msg)

        last_response = ""
        last_feedback = ""
        total_attempts = max_retries + 1

        for attempt in range(1, total_attempts + 1):
            # First attempt uses the original request; retries pass an
            # empty request and rely on the validator-feedback system
            # message in history to drive corrective behavior.
            request_for_attempt = current_request if attempt == 1 else ""

            response, final_msg = await self._arun_loop(
                initial_turn_messages=[],
                initial_request=request_for_attempt,
                commit_final_answer=False,
            )

            # Detect near-duplicate of the previous attempt before validating;
            # the event is detection-only and never aborts the loop.
            if attempt > 1:
                self._maybe_emit_response_repeat(
                    previous=last_response,
                    current=response,
                    attempt=attempt,
                )

            # Validate. A validator that raises is a consumer bug; wrap
            # and abort. FairlibError raised from inside the validator
            # (e.g., a nested adapter call that failed) propagates
            # uncaught — the framework's typed-error contract takes
            # precedence over the validator's "I errored" signal.
            try:
                verdict = await validator(response)
            except FairlibError:
                raise
            except Exception as exc:
                raise ValidatorError(
                    f"Validator raised on attempt {attempt}: {exc!r}."
                ) from exc

            if verdict.approved:
                # Commit the approved final answer to memory.
                self.memory.add_message(final_msg)
                return response

            # Rejected: stash diagnostic state and add validator feedback
            # to memory before the next attempt. The rejected final
            # answer is NOT persisted — final_msg is dropped on the floor.
            last_response = response
            last_feedback = verdict.feedback

            if attempt < total_attempts:
                feedback_msg = Message(
                    role="system",
                    content=(
                        "The previous response was rejected by a validator with "
                        f"this feedback: {verdict.feedback}. Generate a new "
                        "response that addresses the feedback."
                    ),
                    metadata={
                        "validator_feedback": True,
                        "attempt": attempt,
                    },
                    importance="normal",
                )
                self.memory.add_message(feedback_msg)

        # All attempts rejected. Raise so the caller can route on the
        # typed cause and substitute its own fallback if appropriate.
        raise ValidatorRejectedError(
            last_response=last_response,
            last_feedback=last_feedback,
            attempt_count=total_attempts,
        )

    def _maybe_emit_response_repeat(
        self,
        *,
        previous: str,
        current: str,
        attempt: int,
    ) -> None:
        """Compute response similarity and fire the on_response_repeat event
        if it crosses the threshold.

        Detection-only: the event fires; the framework does not abort.
        Subscriber isolation matches v0.3.2's MemorySummarizedEvent pattern
        — the event is frozen, the framework re-reads its own variables
        afterward, and a misbehaving subscriber is caught and logged.
        """
        if self.on_response_repeat is None:
            return

        similarity = difflib.SequenceMatcher(None, previous, current).ratio()
        if similarity < self.similarity_threshold:
            return

        event = ResponseRepeatEvent(
            previous=previous,
            current=current,
            similarity=similarity,
            threshold=self.similarity_threshold,
            attempt=attempt,
        )
        try:
            self.on_response_repeat(event)
        except Exception:
            logger.warning(
                "on_response_repeat subscriber raised; continuing without "
                "breaking the agent loop",
                exc_info=True,
            )

    async def _arun_loop(
        self,
        *,
        initial_turn_messages: List[Message],
        initial_request: str,
        commit_final_answer: bool,
    ) -> Tuple[str, Optional[Message]]:
        """Core ReAct loop shared by arun() and arun_with_validator().

        initial_turn_messages is the pending-commit buffer at loop start.
        For arun() the buffer holds the user message; for
        arun_with_validator's retry attempts it is empty (the user message
        has already been pre-committed to memory by the caller).

        commit_final_answer controls whether the FinalAnswer planner
        message is added to memory before return. arun() commits it (the
        public contract is "this is the final answer"); arun_with_validator
        defers the commit until after the validator approves so a rejected
        attempt leaves no trace beyond intermediate tool observations
        (which must persist for subsequent steps to read them).

        Returns:
            (response_text, final_answer_msg). final_answer_msg is None
            when commit_final_answer was True (the caller does not need
            it; the framework already committed it).
        """
        turn_messages: List[Message] = list(initial_turn_messages)
        current_request = initial_request

        _consecutive_parse_failures = 0

        for step in range(self.max_steps):
            logger.info(f"--- Step {step + 1}/{self.max_steps} ---")

            history = await self.memory.aget_history()

            # Parse errors are recoverable once via re-prompt; adapter
            # errors are not, and propagate immediately. After two
            # consecutive parse failures we give up and propagate too,
            # so the caller can route on the typed cause.
            try:
                plan_result = await self.planner.aplan(history, current_request)
                _consecutive_parse_failures = 0
            except PlannerParseError:
                _consecutive_parse_failures += 1
                if _consecutive_parse_failures < 2:
                    logger.warning(
                        "Planner returned empty/unparseable response "
                        "(attempt %d). Retrying.",
                        _consecutive_parse_failures,
                    )
                    retry_msg = Message(
                        role="system",
                        content=(
                            "Your previous response was empty or could not "
                            "be parsed. Restate your thought process and "
                            "try again. You MUST adhere to formatting instructions!"
                        ),
                    )
                    self.memory.add_message(retry_msg)
                    continue
                logger.error(
                    "Planner failed %d consecutive times. Propagating "
                    "PlannerParseError to caller.",
                    _consecutive_parse_failures,
                )
                raise

            if isinstance(plan_result, FinalAnswer):
                final_answer_text = plan_result.text
                logger.info(f"Thought: {final_answer_text}")
                logger.info("Action: Final Answer")
                # Dispatch memory serialization through the abstract
                # planner contract. The planner decides how its own
                # output must look in history so that the next turn's
                # prompt is consistent with its parser.
                final_msg = self.planner.format_turn_for_memory(plan_result)

                if commit_final_answer:
                    turn_messages.append(final_msg)
                    for msg in turn_messages:
                        self.memory.add_message(msg)
                    return final_answer_text, None

                # Commit everything in the pending buffer except the final
                # answer. Tool observations must persist (later steps in
                # this same loop already committed them); the user message
                # if present in the buffer also persists. The final answer
                # is returned to the caller for it to commit on validator
                # approval.
                for msg in turn_messages:
                    self.memory.add_message(msg)
                return final_answer_text, final_msg

            try:
                thought, action = plan_result
            except (ValueError, TypeError) as exc:
                logger.error(
                    "Planner returned a value that is neither a "
                    "FinalAnswer nor a (Thought, Action) tuple: %r",
                    plan_result,
                )
                raise PlannerParseError(
                    "Planner returned a malformed plan_result. The "
                    "planner contract requires either a FinalAnswer "
                    "or a (Thought, Action) tuple.",
                    raw_output=repr(plan_result),
                ) from exc
            logger.info(f"Thought: {thought.text}")
            logger.info(f"Action: Using tool '{action.tool_name}' with input '{action.tool_input}'")

            # Memory format is owned by the planner — the agent only hands
            # the plan_result back to be serialized. This keeps SimpleAgent
            # free of any knowledge about concrete planner subclasses.
            turn_messages.append(
                self.planner.format_turn_for_memory(plan_result)
            )

            try:
                # Use async execution if available (for MCP tools, etc.)
                if hasattr(self.tool_executor, 'aexecute'):
                    observation_output = await self.tool_executor.aexecute(action.tool_name, action.tool_input)
                else:
                    observation_output = self.tool_executor.execute(action.tool_name, action.tool_input)
                logger.info(f"Observation: {observation_output}")
            except ToolInvocationError as exc:
                # Executor already typed the failure. Use the carried
                # tool_name verbatim so downstream consumers can route
                # on it without parsing the observation string.
                observation_output = (
                    f"Error in tool '{exc.tool_name}': {exc}"
                )
                logger.error(observation_output)
            except Exception as exc:
                # Executor raised an untyped error. Wrap it so the
                # tool-failure channel is uniform regardless of which
                # executor implementation is plugged in.
                wrapped = ToolInvocationError(
                    f"Tool '{action.tool_name}' raised: {exc}",
                    tool_name=action.tool_name,
                    raw_output=str(exc),
                )
                observation_output = (
                    f"Error in tool '{wrapped.tool_name}': {wrapped}"
                )
                logger.error(observation_output)

            # This creates the 'Observation' message for the LLM to react to in the next step.
            observation_message = Message(
                role="system",
                content=f"Observation: {str(observation_output)}"
            )
            turn_messages.append(observation_message)

            # Add all messages from this turn to the main memory.
            for msg in turn_messages:
                self.memory.add_message(msg)

            turn_messages = []

            # Clear the user request after the first turn.
            current_request = ""

        # Loop ended without a FinalAnswer. Raise so the caller can
        # route on cause and inspect partial_history if desired.
        exc = MaxStepsExceeded(
            self.max_steps,
            partial_history=await self.memory.aget_history(),
        )
        logger.warning(str(exc))
        raise exc
