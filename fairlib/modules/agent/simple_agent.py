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

arun() is the single entry point. Without a validator it runs one ReAct
cycle and returns the final answer. With validator= it runs the cycle,
hands the response to the consumer-supplied async validator, and on
rejection rewrites the response via a direct llm.ainvoke call carrying
the full history. The retry preserves context (tool observations and
intermediate reasoning persist in memory) but does NOT re-enter the
planner — the contract is "your work was correct, only the wrap-up
needs to change." Rejected responses are never committed to memory;
validator feedback is ephemeral retry context, not session state.
"""

import difflib
import logging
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


# Public type alias for the validator contract handed to arun(validator=).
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
        """
        self.llm = llm
        self.planner = planner
        self.tool_executor = tool_executor
        self.memory = memory
        self.max_steps = max_steps
        self.stateless = stateless
        self.capability = capability
        self.role_description: str = "A helpful AI assistant."

    def _normalize_user_input(
        self, user_input: Union[str, Message]
    ) -> Tuple[Message, str]:
        """Normalize the public user_input to (Message, current_request).

        Same role contract for both the no-validator and validator paths
        of arun(): only Messages with role="user" are accepted at the
        public entry point.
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

    async def arun(
        self,
        user_input: Union[str, Message],
        *,
        validator: Optional[Validator] = None,
        max_retries: int = 2,
        on_response_repeat: Optional[Callable[[ResponseRepeatEvent], None]] = None,
        similarity_threshold: float = 0.95,
    ) -> str:
        """Run the agent and return the final answer.

        Without a validator, runs one ReAct cycle: plan, act, observe,
        repeat until the planner returns a FinalAnswer or max_steps is
        reached. This matches v0.3.2 behavior exactly.

        With validator= set, runs the cycle and hands the final answer
        text to the validator. If approved, returns immediately. If
        rejected, the rejected answer is dropped (never committed to
        memory), and the agent retries up to max_retries times by
        calling the LLM directly — preserving the full conversation
        history (user turn, intermediate Thought/Action/Observation,
        tool results) and passing the rejected response plus the
        validator's feedback as ephemeral context. The retry does NOT
        re-enter the planner or re-run tools; the contract is "your
        work was correct, only the wrap-up needs to change." Validator
        feedback strings are never committed to memory.

        Args:
            user_input: Either a plain string (the agent constructs a
                default user Message internally) or a pre-built Message
                with role="user". The Message form lets callers attach
                importance="pinned" or metadata to the user turn so
                those signals survive summarization in SummarizingMemory.
            validator: Optional async callable receiving the final
                answer string and returning a Verdict. Pure pass/fail
                oracle on the response; extra context is the consumer's
                closure. A validator that raises is treated as a
                consumer bug and surfaces as ValidatorError. Default
                None preserves the v0.3.2 arun() contract — no
                validation, no retries.
            max_retries: When validator is set, how many corrective
                retries to attempt after the first rejection.
                max_retries=0 means a single attempt with no retry on
                rejection. Default 2 (total: 1 original + 2 corrective).
                Ignored when validator is None.
            on_response_repeat: Optional single-subscriber callback
                fired exactly once per detected near-duplicate response
                across validator retries. Synchronous by design;
                consumers needing async work spawn their own task.
                Subscriber exceptions are caught and logged so a
                misbehaving subscriber cannot break the agent loop.
                Ignored when validator is None.
            similarity_threshold: Threshold (0.0 to 1.0) above which
                consecutive responses are considered near-duplicates.
                Default 0.95 catches near-identical output without
                false-positives on genuine variation. Uses
                difflib.SequenceMatcher.ratio(). Ignored when validator
                is None.

        Raises:
            InvalidAgentInputError: when user_input is a Message whose
                role is not "user", or when max_retries < 0.
            PlannerParseError: when the planner fails to produce a
                parsable response on two consecutive attempts during
                the first ReAct cycle. Not raised from validator
                retries — those bypass the planner.
            AdapterError: when the LLM provider itself fails (timeout,
                quota, malformed response) on any attempt.
            ToolInvocationError: when a tool's use() or ause() method
                fails during the first ReAct cycle. Not raised from
                validator retries — those do not invoke tools.
            MaxStepsExceeded: when the first ReAct cycle reaches
                max_steps without the planner producing a FinalAnswer.
            ValidatorRejectedError: when every attempt under validator=
                was rejected. Carries last_response, last_feedback,
                attempt_count.
            ValidatorError: when the consumer-supplied validator itself
                raises. Original exception preserved on __cause__.

        Returns:
            The agent's final answer as a string. Never returns a
            placeholder or apology copy on failure; failures raise.
        """
        # For stateless worker agents, clear memory at the start of each task.
        if self.stateless:
            self.memory.clear()

        user_msg, current_request = self._normalize_user_input(user_input)

        # Fast path: no validator, byte-identical to v0.3.2 arun().
        if validator is None:
            response, _ = await self._arun_loop(
                initial_turn_messages=[user_msg],
                initial_request=current_request,
                commit_final_answer=True,
            )
            return response

        # Validator path.
        if max_retries < 0:
            raise InvalidAgentInputError(
                f"max_retries must be >= 0, got {max_retries}."
            )

        # Pre-commit the user message. Rejected attempts add nothing to
        # memory beyond intermediate tool observations from the first
        # ReAct cycle, which _arun_loop persists as it goes.
        self.memory.add_message(user_msg)

        # First attempt: full ReAct cycle. Intermediate steps commit;
        # the final answer is deferred so a rejection drops it cleanly.
        response, final_msg = await self._arun_loop(
            initial_turn_messages=[],
            initial_request=current_request,
            commit_final_answer=False,
        )

        verdict = await self._safe_validate(validator, response, attempt=1)
        if verdict.approved:
            self.memory.add_message(final_msg)
            return response

        last_response = response
        last_feedback = verdict.feedback
        total_attempts = max_retries + 1

        # Retries 2..N: direct LLM rewrites preserving history context.
        # The planner is bypassed; tools do not re-run. Only AdapterError
        # is plausible from these calls.
        for attempt in range(2, total_attempts + 1):
            retry_response = await self._retry_via_direct_llm(
                previous_response=last_response,
                feedback=last_feedback,
            )

            self._maybe_emit_response_repeat(
                previous=last_response,
                current=retry_response,
                attempt=attempt,
                callback=on_response_repeat,
                threshold=similarity_threshold,
            )

            verdict = await self._safe_validate(
                validator, retry_response, attempt=attempt
            )
            if verdict.approved:
                # Serialize through the planner's memory format so the
                # next turn's planner sees a history shape consistent
                # with what its parser expects.
                approved_msg = self.planner.format_turn_for_memory(
                    FinalAnswer(text=retry_response)
                )
                self.memory.add_message(approved_msg)
                return retry_response

            last_response = retry_response
            last_feedback = verdict.feedback

        # All attempts rejected. Raise so the caller can route on the
        # typed cause and substitute its own fallback if appropriate.
        raise ValidatorRejectedError(
            last_response=last_response,
            last_feedback=last_feedback,
            attempt_count=total_attempts,
        )

    async def _safe_validate(
        self, validator: Validator, response: str, *, attempt: int
    ) -> Verdict:
        """Invoke the validator and wrap non-FairlibError exceptions in
        ValidatorError.

        A validator that raises a FairlibError (e.g., a nested adapter
        call that failed) propagates uncaught — the framework's typed-
        error contract takes precedence over the validator's "I errored"
        signal. Any other exception is treated as a consumer bug and
        wrapped in ValidatorError, which aborts the retry loop.
        """
        try:
            return await validator(response)
        except FairlibError:
            raise
        except Exception as exc:
            raise ValidatorError(
                f"Validator raised on attempt {attempt}: {exc!r}."
            ) from exc

    async def _retry_via_direct_llm(
        self, *, previous_response: str, feedback: str
    ) -> str:
        """Direct LLM rewrite of a rejected final answer.

        Assembles a message list of [role system, *history, rejected
        assistant turn, feedback user turn] and calls llm.ainvoke. The
        planner is bypassed; tools do not re-run. The rejected response
        is shown ephemerally — passed to this call but never committed
        to memory. The framing tells the LLM that the reasoning and
        tool observations earlier in history are correct and only the
        wrap-up should change.
        """
        history = await self.memory.aget_history()
        system_msg = Message(
            role="system",
            content=self.role_description,
        )
        rejected_turn = Message(
            role="assistant",
            content=previous_response,
        )
        feedback_msg = Message(
            role="user",
            content=(
                f"Your previous response was rejected. Reason: {feedback}\n\n"
                "Keep the work and reasoning above intact — they are correct. "
                "Only the way you presented your answer to the user needs to "
                "change. Address the user directly and apply the rejection "
                "reason above."
            ),
        )
        response_msg = await self.llm.ainvoke(
            [system_msg, *history, rejected_turn, feedback_msg]
        )
        return (
            response_msg.content
            if hasattr(response_msg, "content")
            else str(response_msg)
        )

    def _maybe_emit_response_repeat(
        self,
        *,
        previous: str,
        current: str,
        attempt: int,
        callback: Optional[Callable[[ResponseRepeatEvent], None]],
        threshold: float,
    ) -> None:
        """Compute response similarity and fire the on_response_repeat
        callback if it crosses the threshold.

        Detection-only: the event fires; the framework does not abort.
        Subscriber isolation matches v0.3.2's MemorySummarizedEvent
        pattern — the event is frozen, the framework re-reads its own
        variables afterward, and a misbehaving subscriber is caught and
        logged.
        """
        if callback is None:
            return

        similarity = difflib.SequenceMatcher(None, previous, current).ratio()
        if similarity < threshold:
            return

        event = ResponseRepeatEvent(
            previous=previous,
            current=current,
            similarity=similarity,
            threshold=threshold,
            attempt=attempt,
        )
        try:
            callback(event)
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
        """Core ReAct loop. Used by both arun() entry paths internally.

        initial_turn_messages is the pending-commit buffer at loop start.
        For the no-validator path the buffer holds the user message; for
        the validator path's first attempt it is empty (the user message
        has already been pre-committed to memory by arun()).

        commit_final_answer controls whether the FinalAnswer planner
        message is added to memory before return. The no-validator path
        commits it (the public contract is "this is the final answer");
        the validator path defers the commit until after the validator
        approves so a rejected attempt leaves no trace beyond intermediate
        tool observations (which must persist for subsequent steps to
        read them).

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
