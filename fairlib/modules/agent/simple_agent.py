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
cycle and returns the final answer. With a validator set it runs the cycle,
hands the response to the consumer-supplied async validator, and on
rejection rewrites the response via a direct llm.ainvoke call carrying
the full history. The retry preserves context (tool observations and
intermediate reasoning persist in memory) but does NOT re-enter the
planner - the contract is "your work was correct, only the wrap-up
needs to change." Rejected responses are never committed to memory;
validator feedback is ephemeral retry context, not session state.
"""

import copy
import difflib
import logging
from typing import List, Optional, Tuple, Union

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import (
    FairlibError,
    InvalidAgentInputError,
    MaxStepsExceeded,
    PlannerParseError,
    ToolInputValidationError,
    ToolInvocationError,
    ValidatorError,
    ValidatorRejectedError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AgentStepEvent,
    GuardType,
    LoopGuardTrippedEvent,
    PlannerParseErrorEvent,
    ResponseRepeatEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    UnverifiedCompletionEvent,
    Validator,
    Verdict,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import FinalAnswer, Message, ToolCallBatch
from fairlib.core.capabilities import AgentCapability

logger = logging.getLogger(__name__)

# Upper bound on the raw planner output carried on PlannerParseErrorEvent.
# The verbatim model output can be large and may echo system or user
# context that triggered the parse failure; truncating before the event
# fans out to subscribers bounds both payload size and exposure. The full
# output remains on the raised PlannerParseError for in-process handling.
_RAW_OUTPUT_EVENT_MAX = 500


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
        *,
        events: Optional[AbstractEventBus] = None,
        repeat_signature_threshold: int = 3,
        consecutive_error_threshold: int = 3,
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
            events: Optional event bus. When None, a fresh AgentEventBus
                is constructed and assigned to self.events. Provided so
                callers that build several agents in one trace can share
                a bus, or hand in an instrumented subclass without
                subclassing SimpleAgent. The bus is the single
                observability substrate for the agent loop.
            repeat_signature_threshold: How many times the same
                (tool_name, tool_input) signature may be emitted by the
                planner in consecutive steps before a
                LoopGuardTrippedEvent fires. Default 3. Set to 0 to
                disable the guard. Detection only - the agent does not
                abort the loop when the guard trips; max_steps remains
                the hard ceiling.
            consecutive_error_threshold: How many consecutive tool
                dispatch failures may occur before a
                LoopGuardTrippedEvent fires. Default 3. Set to 0 to
                disable the guard. Detection only.
        """
        self.llm = llm
        self.planner = planner
        self.tool_executor = tool_executor
        self.memory = memory
        self.max_steps = max_steps
        self.stateless = stateless
        self.capability = capability
        self.role_description: str = "A helpful AI assistant."
        self.events: AbstractEventBus = events if events is not None else AgentEventBus()
        self.repeat_signature_threshold = repeat_signature_threshold
        self.consecutive_error_threshold = consecutive_error_threshold
        self._checkpoints = []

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
        calling the LLM directly - preserving the full conversation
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
                None preserves the v0.3.2 arun() contract - no
                validation, no retries.
            max_retries: When validator is set, how many corrective
                retries to attempt after the first rejection.
                max_retries=0 means a single attempt with no retry on
                rejection. Default 2 (total: 1 original + 2 corrective).
                Ignored (and not validated) when validator is None - the
                kwarg has no effect on the v0.3.2 fast path.
            similarity_threshold: Threshold (0.0 to 1.0) above which
                consecutive responses are considered near-duplicates.
                Default 0.95 catches near-identical output without
                false-positives on genuine variation. Uses
                difflib.SequenceMatcher.ratio(). When a near-duplicate is
                detected across validator retries, a ResponseRepeatEvent
                is emitted on the agent's event bus. Ignored when validator
                is None.

        Raises:
            InvalidAgentInputError: when user_input is a Message whose
                role is not "user", or when validator is set and
                max_retries < 0. max_retries is not validated when
                validator is None.
            PlannerParseError: when the planner fails to produce a
                parsable response on two consecutive attempts during
                the first ReAct cycle. Not raised from validator
                retries - those bypass the planner.
            AdapterError: when the LLM provider itself fails (timeout,
                quota, malformed response) on any attempt.
            ToolInvocationError: when a tool's use() or ause() method
                fails during the first ReAct cycle. Not raised from
                validator retries - those do not invoke tools.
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
        call that failed) propagates uncaught - the framework's typed-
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
                f"Validator raised on attempt {attempt}: {exc!r}.",
                attempt=attempt,
            ) from exc

    async def _retry_via_direct_llm(
        self, *, previous_response: str, feedback: str
    ) -> str:
        """Direct LLM rewrite of a rejected final answer.

        Assembles a message list of [role system, *history, rejected
        assistant turn, feedback user turn] and calls llm.ainvoke. The
        planner is bypassed; tools do not re-run. The rejected response
        is shown ephemerally - passed to this call but never committed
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
                "Keep the work and reasoning above intact - they are correct. "
                "Only the way you presented your answer to the user needs to "
                "change. Address the user directly and apply the rejection "
                "reason above."
            ),
        )
        response_msg = await self.llm.ainvoke(
            [system_msg, *history, rejected_turn, feedback_msg]
        )
        return response_msg.content

    def _maybe_emit_response_repeat(
        self,
        *,
        previous: str,
        current: str,
        attempt: int,
        threshold: float,
    ) -> None:
        """Emit a ResponseRepeatEvent on the agent's bus when consecutive
        validator-retry responses cross the similarity threshold.

        Detection-only: the event fires; the framework does not abort. The
        bus handles subscriber-exception isolation on its own.
        """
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
        self.events.emit(event)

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

        # Loop-guard state. Detection only - these never break the loop;
        # max_steps remains the hard ceiling. Thresholds <= 0 disable.
        _last_action_signature: Optional[Tuple[str, object]] = None
        _repeat_signature_count = 0
        _consecutive_tool_errors = 0
        _repeat_signature_tripped = False
        _consecutive_error_tripped = False
        # Run-level tallies for the unverified-completion check: an agent that
        # tries tools, never succeeds, and then declares a final answer is
        # asserting a result no tool produced.
        _tool_attempts = 0
        _tool_successes = 0

        for step in range(self.max_steps):
            logger.info(f"--- Step {step + 1}/{self.max_steps} ---")

            history = await self.memory.aget_history()

            self.events.emit(
                AgentStepEvent(
                    step=step,
                    max_steps=self.max_steps,
                    history_length=len(history),
                )
            )

            # Parse errors are recoverable once via re-prompt; adapter
            # errors are not, and propagate immediately. After two
            # consecutive parse failures we give up and propagate too,
            # so the caller can route on the typed cause.
            try:
                plan_result = await self.planner.aplan(history, current_request)
                _consecutive_parse_failures = 0
            except PlannerParseError as exc:
                _consecutive_parse_failures += 1
                # Control flow is governed by the retry budget alone, so
                # the existing behavior (re-prompt within budget, else
                # propagate) is unchanged. The event's will_retry field is
                # narrower: the retry budget is necessary but not
                # sufficient, because a parse error on the final step has
                # no next iteration to retry into - the loop's continue
                # falls out and MaxStepsExceeded propagates. Reporting
                # will_retry on the budget alone would promise a replan
                # the loop cannot honor, so the event also checks that a
                # step remains.
                retry_budget_remaining = _consecutive_parse_failures < 2
                will_retry = retry_budget_remaining and step < self.max_steps - 1
                raw_output = getattr(exc, "raw_output", None)
                if raw_output is not None and len(raw_output) > _RAW_OUTPUT_EVENT_MAX:
                    raw_output = raw_output[:_RAW_OUTPUT_EVENT_MAX]
                self.events.emit(
                    PlannerParseErrorEvent(
                        attempt=_consecutive_parse_failures,
                        raw_output=raw_output,
                        will_retry=will_retry,
                    )
                )
                if retry_budget_remaining:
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
                # The agent is declaring completion. If it attempted tools and
                # none ever succeeded, the answer asserts a result no tool
                # produced - a likely hallucinated success. Emit a typed event so
                # consumers can flag the answer rather than trust it. Detection
                # only, consistent with the loop guards: the loop still returns
                # the answer, but the degraded state is observable, not silent.
                if _tool_attempts > 0 and _tool_successes == 0:
                    self.events.emit(
                        UnverifiedCompletionEvent(
                            tool_attempts=_tool_attempts,
                            tool_failures=_tool_attempts,
                            step=step,
                            output=final_answer_text,
                        )
                    )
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

            if isinstance(plan_result, ToolCallBatch):
                if not plan_result.actions:
                    # The contract requires at least one action; an empty batch
                    # is a malformed plan. Route it through the parse-retry path
                    # rather than committing an empty, no-op turn.
                    raise PlannerParseError(
                        "Planner returned a ToolCallBatch with no actions.",
                        raw_output=repr(plan_result),
                    )
                thought = plan_result.thought
                actions = plan_result.actions
                logger.info(f"Thought: {thought.text}")
                logger.info(
                    "Action: batch of %d tool calls [%s]",
                    len(actions),
                    ", ".join(a.tool_name for a in actions),
                )

                # Repeat-signature guard over the whole batch: the signature is
                # the ordered tuple of every (tool, input) in the turn, so a
                # planner re-issuing the same batch step after step trips the
                # guard. Edge-triggered, identical to the single-action path.
                batch_signature = tuple(
                    (a.tool_name, a.tool_input) for a in actions
                )
                if _last_action_signature == batch_signature:
                    _repeat_signature_count += 1
                else:
                    _repeat_signature_count = 1
                    _repeat_signature_tripped = False
                _last_action_signature = batch_signature
                if (
                    self.repeat_signature_threshold > 0
                    and _repeat_signature_count == self.repeat_signature_threshold
                    and not _repeat_signature_tripped
                ):
                    _repeat_signature_tripped = True
                    self.events.emit(
                        LoopGuardTrippedEvent(
                            guard_type=GuardType.REPEAT_SIGNATURE,
                            count=_repeat_signature_count,
                            threshold=self.repeat_signature_threshold,
                            step=step,
                        )
                    )

                # The planner owns serialization; one assistant message carries
                # the whole batch so it round-trips through the planner's parser.
                turn_messages.append(
                    self.planner.format_turn_for_memory(plan_result)
                )

                # Side-effect-aware batch dispatch. The executor schedules
                # read-only calls in parallel and mutating/external ones as
                # barriers, never raises per call, and returns one result per
                # action in original order. The per-call ToolCallPreEvent and
                # ToolCallPostEvent (and the ToolBatchScheduledEvent) are emitted
                # by the executor on its own bus, not here - cross-cutting
                # observability wires through the layer that owns the scheduling
                # decision, and emitting here too would double-count.
                results = await self.tool_executor.aexecute_batch(actions)

                # One Observation per result, in original call order, so the
                # call/observation pairing in history stays balanced (N actions
                # to N observations) and the turn is safe to summarize/resume.
                for result in results:
                    observation_str = str(result.observation)
                    logger.info(f"Observation: {observation_str}")
                    if not result.succeeded:
                        logger.error(observation_str)
                    turn_messages.append(
                        Message(
                            role="system",
                            content=f"Observation [{result.tool_name}]: {observation_str}",
                        )
                    )

                # Tally each call for the unverified-completion check.
                _tool_attempts += len(results)
                _tool_successes += sum(1 for r in results if r.succeeded)

                # Consecutive-error guard, per turn: a batch in which every call
                # failed is one error crossing; any success resets the counter.
                if any(r.succeeded for r in results):
                    _consecutive_tool_errors = 0
                    _consecutive_error_tripped = False
                else:
                    _consecutive_tool_errors += 1
                    if (
                        self.consecutive_error_threshold > 0
                        and _consecutive_tool_errors == self.consecutive_error_threshold
                        and not _consecutive_error_tripped
                    ):
                        _consecutive_error_tripped = True
                        self.events.emit(
                            LoopGuardTrippedEvent(
                                guard_type=GuardType.CONSECUTIVE_ERROR,
                                count=_consecutive_tool_errors,
                                threshold=self.consecutive_error_threshold,
                                step=step,
                            )
                        )

                # Commit the whole turn and clear the buffer, mirroring the
                # single-action path's end-of-step commit.
                for msg in turn_messages:
                    self.memory.add_message(msg)
                turn_messages = []
                current_request = ""
                continue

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

            # Repeat-signature guard: detect when the planner asks for
            # the same (tool, input) tuple step after step. The guard
            # is edge-triggered - it fires once on the step the counter
            # reaches the threshold, then stays armed but quiet on
            # subsequent repeats until the signature changes and resets.
            current_signature: Tuple[str, object] = (action.tool_name, action.tool_input)
            if _last_action_signature == current_signature:
                _repeat_signature_count += 1
            else:
                _repeat_signature_count = 1
                _repeat_signature_tripped = False
            _last_action_signature = current_signature
            if (
                self.repeat_signature_threshold > 0
                and _repeat_signature_count == self.repeat_signature_threshold
                and not _repeat_signature_tripped
            ):
                _repeat_signature_tripped = True
                self.events.emit(
                    LoopGuardTrippedEvent(
                        guard_type=GuardType.REPEAT_SIGNATURE,
                        count=_repeat_signature_count,
                        threshold=self.repeat_signature_threshold,
                        step=step,
                    )
                )

            # Memory format is owned by the planner - the agent only hands
            # the plan_result back to be serialized. This keeps SimpleAgent
            # free of any knowledge about concrete planner subclasses.
            turn_messages.append(
                self.planner.format_turn_for_memory(plan_result)
            )

            # Hand the event a deep copy of the input. frozen=True blocks
            # rebinding the event's field but not in-place mutation of a
            # mutable input; without the copy a ToolCallPreEvent subscriber
            # could mutate the dict the very next line dispatches to the
            # tool (and the value stored in the repeat-signature guard).
            self.events.emit(
                ToolCallPreEvent(
                    step=step,
                    tool_name=action.tool_name,
                    tool_input=copy.deepcopy(action.tool_input),
                )
            )

            _tool_error: Optional[ToolInvocationError] = None
            try:
                # Tool execution is async by contract; the executor normalizes the
                # raw tool_input into the tool's schema and renders its output.
                observation_output = await self.tool_executor.aexecute(action.tool_name, action.tool_input)
                logger.info(f"Observation: {observation_output}")
            except ToolInvocationError as exc:
                # Executor already typed the failure. Use the carried
                # tool_name verbatim so downstream consumers can route
                # on it without parsing the observation string.
                observation_output = (
                    f"Error in tool '{exc.tool_name}': {exc}"
                )
                # A validation rejection means the model's tool_input did not fit
                # the schema and the tool never ran - the fix is in the model's
                # next message. Echo the tool's expected input shape, the same
                # field spec the catalog showed up front, so it can self-correct
                # instead of retrying the same malformed call. An in-tool failure
                # carries no hint and is left as-is.
                if isinstance(exc, ToolInputValidationError) and exc.schema_hint:
                    observation_output += (
                        f"\nExpected input for '{exc.tool_name}':\n{exc.schema_hint}"
                    )
                logger.error(observation_output)
                _tool_error = exc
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
                _tool_error = wrapped

            observation_str = str(observation_output)
            self.events.emit(
                ToolCallPostEvent(
                    step=step,
                    tool_name=action.tool_name,
                    # Deep copy for the same reason as the pre event: a
                    # subscriber must not be able to reach back into the
                    # live action input through the event payload.
                    tool_input=copy.deepcopy(action.tool_input),
                    succeeded=_tool_error is None,
                    observation=observation_str,
                    error=_tool_error,
                )
            )

            # A tool was dispatched this step; tally it for the
            # unverified-completion check at final-answer time.
            _tool_attempts += 1

            # Consecutive-error guard: success resets the counter, failure
            # bumps it. Edge-triggered like the repeat-signature guard;
            # one fire per crossing.
            if _tool_error is None:
                _tool_successes += 1
                _consecutive_tool_errors = 0
                _consecutive_error_tripped = False
            else:
                _consecutive_tool_errors += 1
                if (
                    self.consecutive_error_threshold > 0
                    and _consecutive_tool_errors == self.consecutive_error_threshold
                    and not _consecutive_error_tripped
                ):
                    _consecutive_error_tripped = True
                    self.events.emit(
                        LoopGuardTrippedEvent(
                            guard_type=GuardType.CONSECUTIVE_ERROR,
                            count=_consecutive_tool_errors,
                            threshold=self.consecutive_error_threshold,
                            step=step,
                        )
                    )

            # This creates the 'Observation' message for the LLM to react to in the next step.
            observation_message = Message(
                role="system",
                content=f"Observation: {observation_str}"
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
