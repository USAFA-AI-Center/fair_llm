/* fairlib taxonomy - page logic. DATA is the JSON the build script inlined. */
(function () {
  "use strict";

  /* ------------------------------------------------------------------ */
  /* Curated notes: what the source cannot say about itself.             */
  /* ------------------------------------------------------------------ */

  const GROUPS = {
    model:    { label: "Model and provider",          color: "#234E52", dark: "#8FC9CC" },
    loop:     { label: "Planner and agent loop",      color: "#8F6A0E", dark: "#E0B45A" },
    callback: { label: "Your callbacks",              color: "#2B7A5B", dark: "#62C39A" },
    tool:     { label: "Tool dispatch",               color: "#A34B2A", dark: "#E39A6E" },
    registry: { label: "Registry lookup",             color: "#6B3FA0", dark: "#C49BEB" },
    infra:    { label: "Setup and pipeline",          color: "#6F6B64", dark: "#8F8A80" },
    base:     { label: "Base",                        color: "#1D1C1A", dark: "#ECE9E2" },
  };

  const NOTES = {
    FairlibError: { g: "base", when: "The common base of every framework-raised error. Its rendering never raises, even when the message object is hostile, so a typed error cannot turn into an untyped one at the first f-string that formats it. Catch it when you want one boundary around a whole run and do not need to route by type." },
    PlannerParseError: { g: "loop", when: "The planner could not extract a usable action or final answer from the model response. Inside the agent loop this drives the automatic corrective reprompt (max_parse_attempts on SimpleAgent, default 2, counting the first); it reaches you only when that retry also fails, and every occurrence is mirrored by a PlannerParseErrorEvent. Seeing it at your arun() call usually means the model is too weak for the planner's format, or the role prompt is fighting it.", see: ["PlannerParseErrorEvent"] },
    AdapterError: { g: "model", when: "An LLM adapter or provider call failed at runtime. A raw ConnectionError or TimeoutError escaping the adapter layer is a framework defect, not something you should ever see. In practice you catch its subclass DegradedResponse, which carries the recovery policy." },
    DegradedResponse: { g: "model", when: "The workhorse. A provider failure fairlib classified, carrying its own recovery policy. retryable and should_compress are independent axes read from the per-kind policy table, never set by the raiser. Kind subclasses str, so exc.kind == \"rate_limit\" works. The agent emits a DegradedResponseEvent and then re-raises, so your arun() call is where you decide: back off and re-run, shrink the context, or surface it.", see: ["DegradedResponseEvent", "BreakerStateChangeEvent"] },
    MCPError: { g: "infra", when: "MCP transport or protocol failure: connect, timeout, or a call while disconnected. A tool that an MCP server fails to run is a ToolInvocationError like any other; this one is about the connection itself." },
    ToolInvocationError: { g: "tool", when: "A tool was found and dispatched but failed while running, or the executor could not dispatch to it. Inside arun() you never catch this: the loop renders it into the observation the model sees (render_observation() is the single owner of that text) and carries the typed error on ToolCallPostEvent.error. That event is where your code inspects tool failures.", see: ["ToolCallPostEvent", "ToolCallRetryEvent"] },
    ToolInputValidationError: { g: "tool", when: "The planner's tool_input failed the tool's input schema and the tool never ran. Adds schema_hint, a rendered description of the expected fields plus an example call; render_observation() appends it so the model can correct itself on the next step. It is never retryable: the fix is in the model's next message. The walkthrough at the bottom of this page follows one of these end to end.", see: ["ToolCallPostEvent"] },
    NetworkEgressDeniedError: { g: "tool", when: "The security manager rejected the tool's network destination before dispatch. Adds host and port. Inside arun() it becomes an observation and a NetworkEgressDeniedEvent; subscribe to the event to audit denials.", see: ["NetworkEgressDeniedEvent"] },
    EgressPolicyDeniedError: { g: "tool", when: "The security manager's own denial, raised where no tool name is known yet. You will normally see it only as the cause of a NetworkEgressDeniedError, which is what crosses the dispatch boundary." },
    MaxStepsExceeded: { g: "loop", when: "The loop hit max_steps without a FinalAnswer. Carries max_steps and partial_history (the messages accumulated so far) so you can inspect or salvage the run. A loop guard (LoopGuardTrippedEvent) will usually have warned you several steps earlier; the guards detect, this is the hard stop.", see: ["LoopGuardTrippedEvent", "AgentStepEvent"] },
    InvalidAgentInputError: { g: "loop", when: "An agent entry point received malformed input, such as a Message whose role is not \"user\". A bug in the calling code, raised before any model call." },
    ValidatorRejectedError: { g: "callback", when: "Your validator rejected every attempt and the retry budget is spent. last_response is the content the validator gated, so treat it as sensitive; __str__ includes only the feedback. attempt_count equals max_retries + 1.", see: ["ResponseRepeatEvent"] },
    ValidatorError: { g: "callback", when: "Your validator itself raised. The retry loop aborts because a raising validator is a bug in your code, not a rejection. The original exception is on __cause__. This is the pattern across all three callback errors: fairlib distinguishes \"your callback said no\" (a rejection with feedback, retried) from \"your callback is broken\" (a typed abort with the cause chained)." },
    ActionVerificationError: { g: "callback", when: "Your action verifier itself raised; the run aborts. A verifier that wants to fail a step returns VerificationResult.reject(feedback), it does not raise.", see: ["ActionVerificationEvent"] },
    LifecycleHookError: { g: "callback", when: "Your lifecycle hook itself raised; the run aborts. A hook that wants to stop a step returns HookResult.veto(reason); raising is reserved for a broken hook.", see: ["LifecycleHookEvent"] },
    ConfigurationError: { g: "infra", when: "Configuration or the required environment is missing or malformed: \"fix your setup before calling again\", as opposed to AdapterError, which is a runtime provider failure. Worker wiring problems (a manager wired as its own worker, a worker registered under two incompatible names) raise this when the agent is built." },
    DocumentProcessingError: { g: "infra", when: "A document could not be read, parsed, or extracted by the perception layer while loading a knowledge base." },
    CitationVerificationError: { g: "infra", when: "The citation verifier or source lookup broke its own contract. Distinct from the could_not_check citation status, which is a normal per-citation outcome reported on CitationVerificationEvent, not an error.", see: ["CitationVerificationEvent"] },
    ToolLookupError: { g: "registry", when: "Registry-time, not run-time: the registry could not satisfy a lookup. Distinct from ToolInvocationError, which signals a tool that was found and dispatched but failed while running." },
    ToolNotFoundError: { g: "registry", when: "No registered tool matches get or get_by_name. try_get returns None instead of raising. Inside the agent loop a missing dispatch target is re-raised as ToolInvocationError with kind tool_not_found so the model sees an observation rather than the run dying." },
    AmbiguousToolError: { g: "registry", when: "A lookup by type matched more than one registration (two instances of the same tool class, for example two file tools on different roots). Look up by name instead." },
    ToolGroupNotFoundError: { g: "registry", when: "No tool group is registered under the requested name." },
    MissingExtraError: { g: "infra", when: "Not a FairlibError but the one built-in you will meet on day one: an optional dependency for the feature you touched is not installed. It subclasses ImportError and is raised only by fairlib's own guard, so catching it never swallows an unrelated import failure inside a third-party library. The message names the exact pip extra to install." },
  };

  const ERROR_EXAMPLES = {
    FairlibError: `from fairlib import FairlibError

try:
    answer = await agent.arun(question)
except FairlibError as e:
    # one boundary around the whole run; the type name says which contract broke
    log.error("run failed with %s: %s", type(e).__name__, e)
    answer = "Sorry, I could not complete that request."`,
    PlannerParseError: `from fairlib import PlannerParseError

try:
    answer = await agent.arun(question)
except PlannerParseError as e:
    # the corrective reprompt already ran and failed; this model cannot
    # speak the planner's format for this prompt
    log.error("unparseable model output: %r", e.raw_output)
    answer = "The model could not produce a usable plan. Try a stronger model."`,
    AdapterError: `from fairlib import AdapterError, DegradedResponse

try:
    answer = await agent.arun(question)
except DegradedResponse as e:          # the classified case, handle first
    answer = await recover(e)
except AdapterError as e:              # any other provider failure
    log.error("provider %s failed: %s", e.provider, e)
    raise`,
    DegradedResponse: `import asyncio
from fairlib import DegradedResponse

try:
    answer = await agent.arun(question)
except DegradedResponse as e:
    if e.retryable:                    # rate_limit, timeout, connection, server_error
        await asyncio.sleep(e.retry_after or 2.0)
        answer = await agent.arun(question)
    elif e.should_compress:            # context_length, resource_exhausted
        raise RuntimeError("history too large; use SummarizingMemory") from e
    else:                              # auth, quota, bad_request, circuit_open ...
        raise`,
    MCPError: `from fairlib import MCPError, MCPServerConfig, create_mcp_enhanced_registry

try:
    registry = await create_mcp_enhanced_registry(
        local_registry,
        mcp_configs=[MCPServerConfig(name="docs", url="ws://localhost:8765")],
    )
except MCPError as e:
    # the server is down or the handshake failed; run with local tools only
    log.warning("MCP unavailable, continuing without it: %s", e)
    registry = local_registry`,
    ToolInvocationError: `from fairlib import ToolCallPostEvent, ToolInvocationError

# inside arun() a tool failure is an observation, not an exception;
# the typed error rides on the post event
def on_post(e: ToolCallPostEvent) -> None:
    if not e.succeeded:
        err: ToolInvocationError = e.error
        print(f"{e.tool_name} failed: kind={err.kind} retryable={err.retryable}")

agent.events.subscribe(ToolCallPostEvent, on_post)
answer = await agent.arun(question)`,
    ToolInputValidationError: `from fairlib import ToolCallPostEvent, ToolInputValidationError

def on_post(e: ToolCallPostEvent) -> None:
    if isinstance(e.error, ToolInputValidationError):
        print(f"the model sent {e.tool_input!r} to {e.tool_name}")
        print("it should have sent:")
        print(e.error.schema_hint)

agent.events.subscribe(ToolCallPostEvent, on_post)
answer = await agent.arun(question)`,
    NetworkEgressDeniedError: `from fairlib import NetworkEgressDeniedError, ToolCallPostEvent

def on_post(e: ToolCallPostEvent) -> None:
    if isinstance(e.error, NetworkEgressDeniedError):
        audit.write(tool=e.tool_name, host=e.error.host, port=e.error.port)

agent.events.subscribe(ToolCallPostEvent, on_post)
answer = await agent.arun(question)`,
    EgressPolicyDeniedError: `from fairlib import EgressPolicyDeniedError, NetworkEgressDeniedError, ToolCallPostEvent

def on_post(e: ToolCallPostEvent) -> None:
    if isinstance(e.error, NetworkEgressDeniedError):
        cause = e.error.__cause__          # the security manager's own denial
        if isinstance(cause, EgressPolicyDeniedError):
            print(f"policy refused {cause.host}:{cause.port}")

agent.events.subscribe(ToolCallPostEvent, on_post)`,
    MaxStepsExceeded: `from fairlib import MaxStepsExceeded

try:
    answer = await agent.arun(question)
except MaxStepsExceeded as e:
    last = e.partial_history[-1].content[:200]
    answer = f"I ran out of steps ({e.max_steps}). The last thing I saw: {last}"`,
    InvalidAgentInputError: `from fairlib import InvalidAgentInputError, Message

try:
    # a pinned user turn; the role must be "user"
    answer = await agent.arun(Message(role="user", content=text, importance="pinned"))
except InvalidAgentInputError as e:
    # a bug in the calling code, not a runtime failure
    raise SystemExit(f"bad input to the agent: {e}")`,
    ValidatorRejectedError: `from fairlib import ValidatorRejectedError, Verdict

async def starts_with_answer(text: str) -> Verdict:
    return Verdict.approve() if text.startswith("ANSWER:") else Verdict.reject("Start with 'ANSWER:'.")

try:
    answer = await agent.arun(question, validator=starts_with_answer, max_retries=2)
except ValidatorRejectedError as e:
    log.warning("rejected %d times, last feedback: %s", e.attempt_count, e.last_feedback)
    answer = "ANSWER: " + e.last_response`,
    ValidatorError: `from fairlib import ValidatorError

try:
    answer = await agent.arun(question, validator=my_validator, max_retries=2)
except ValidatorError as e:
    # my_validator raised on attempt e.attempt; the real exception is chained
    log.exception("validator bug on attempt %d: %r", e.attempt, e.__cause__)
    raise`,
    ActionVerificationError: `from fairlib import ActionVerificationError

try:
    answer = await agent.arun(question, action_verifier=my_verifier)
except ActionVerificationError as e:
    # my_verifier raised while checking a tool result; the run aborted
    log.exception("verifier bug at step %d on %s: %r", e.step, e.tool_name, e.__cause__)
    raise`,
    LifecycleHookError: `from fairlib import LifecycleHookError

try:
    answer = await agent.arun(question, lifecycle_hooks=my_hooks)
except LifecycleHookError as e:
    # a hook raised (or returned something that is not a HookResult)
    log.exception("hook bug at step %d (%s): %r", e.step, e.hook_point, e.__cause__)
    raise`,
    ConfigurationError: `from fairlib import ConfigurationError, build_worker_manager

try:
    manager = build_worker_manager(llm, worker_tools)
except ConfigurationError as e:
    # wiring is wrong (a manager wired as its own worker, a duplicate worker name);
    # fix the setup, do not retry
    raise SystemExit(f"cannot build the manager: {e}")`,
    DocumentProcessingError: `from fairlib import DocumentProcessingError, DocumentProcessor

processor = DocumentProcessor()
documents = []
for path in knowledge_base_files:
    try:
        documents.extend(processor.process_file(path))
    except DocumentProcessingError as e:
        log.warning("skipping %s: %s", path, e)   # one bad file must not sink the corpus`,
    CitationVerificationError: `from fairlib import CitationVerificationError, CitationVerifier

answer = await agent.arun(question)
try:
    report = CitationVerifier().verify(answer, grounded_context)
except CitationVerificationError as e:
    # the verifier or the source lookup broke its contract; the answer stands unverified
    log.error("citation check failed: %s", e)
    report = None`,
    ToolLookupError: `from fairlib import ToolLookupError

try:
    tool = registry.get_by_name(name_from_config)
except ToolLookupError as e:
    # covers not-found, ambiguous, and missing-group in one clause
    raise SystemExit(f"config names a tool the registry cannot resolve: {e}")`,
    ToolNotFoundError: `from fairlib import ShellTool, ToolNotFoundError

shell = registry.try_get(ShellTool)          # None instead of raising
if shell is None:
    log.info("shell tool not registered; running read-only")

try:
    reader = registry.get_by_name("read_file")
except ToolNotFoundError:
    raise SystemExit("this agent needs read_file registered")`,
    AmbiguousToolError: `from fairlib import AmbiguousToolError, ReadFileTool

registry.register_tool(ReadFileTool(root="./notes"))
registry.register_tool(ReadFileTool(root="./shared"))

try:
    reader = registry.get(ReadFileTool)      # two instances of the same class
except AmbiguousToolError:
    reader = registry.get_by_name("read_file")   # names are unique, types are not`,
    ToolGroupNotFoundError: `from fairlib import ToolGroupNotFoundError

registry.register_group("filesystem", [ReadFileTool(root="."), ListDirTool(root=".")])

try:
    fs_tools = registry.get_group("filesystem")
except ToolGroupNotFoundError:
    fs_tools = registry                      # no group configured: use everything`,
    MissingExtraError: `from fairlib.core.optional_deps import MissingExtraError

try:
    from fairlib import ChromaDBVectorStore
    store = ChromaDBVectorStore(collection_name="notes")
except MissingExtraError as e:
    # the message names the extra: pip install 'fair-llm[chromadb]'
    log.warning("%s; falling back to the in-memory store", e)
    from fairlib import InMemoryVectorStore
    store = InMemoryVectorStore()`,
  };

  const EVENT_EXAMPLES = {
    AgentStepEvent: `from fairlib import AgentStepEvent

def on_step(e: AgentStepEvent) -> None:
    progress_bar.update(e.step + 1, total=e.max_steps)

agent.events.subscribe(AgentStepEvent, on_step)
answer = await agent.arun(question)`,
    LoopGuardTrippedEvent: `from fairlib import GuardType, LoopGuardTrippedEvent

def on_guard(e: LoopGuardTrippedEvent) -> None:
    what = "repeating the same call" if e.guard_type is GuardType.REPEAT_SIGNATURE else "failing tool calls"
    log.warning("agent is %s: %d in a row at step %d", what, e.count, e.step)

agent.events.subscribe(LoopGuardTrippedEvent, on_guard)`,
    UnverifiedCompletionEvent: `from fairlib import UnverifiedCompletionEvent

flags = []
agent.events.subscribe(UnverifiedCompletionEvent, flags.append)
answer = await agent.arun(question)
if flags:
    answer = f"[no tool succeeded: {flags[-1].tool_failures}/{flags[-1].tool_attempts}] " + answer`,
    ResponseRepeatEvent: `from fairlib import ResponseRepeatEvent

def on_repeat(e: ResponseRepeatEvent) -> None:
    # the model is rewriting the same answer; more retries will not help
    log.info("retry %d is %.0f%% identical to the last one", e.attempt, e.similarity * 100)

agent.events.subscribe(ResponseRepeatEvent, on_repeat)
answer = await agent.arun(question, validator=policy, max_retries=3)`,
    ActionVerificationEvent: `from fairlib import ActionVerificationEvent

def on_verified(e: ActionVerificationEvent) -> None:
    if not e.passed:
        print(f"step {e.step}: {e.tool_name} output rejected: {e.feedback}")

agent.events.subscribe(ActionVerificationEvent, on_verified)
answer = await agent.arun(question, action_verifier=my_verifier)`,
    LifecycleHookEvent: `from fairlib import LifecycleHookAction, LifecycleHookEvent

def on_hook(e: LifecycleHookEvent) -> None:
    if e.action is LifecycleHookAction.VETO:
        audit.write(step=e.step, point=e.hook_point.value, tool=e.tool_name, why=e.reason)

agent.events.subscribe(LifecycleHookEvent, on_hook)
answer = await agent.arun(question, lifecycle_hooks=my_hooks)`,
    ToolCallPreEvent: `from fairlib import ToolCallPreEvent

def on_pre(e: ToolCallPreEvent) -> None:
    status_line.set(f"step {e.step}: calling {e.tool_name} ...")

agent.events.subscribe(ToolCallPreEvent, on_pre)`,
    ToolCallPostEvent: `from fairlib import ToolCallPostEvent

def on_post(e: ToolCallPostEvent) -> None:
    if e.succeeded:
        status_line.set(f"step {e.step}: {e.tool_name} done")
    else:
        status_line.set(f"step {e.step}: {e.tool_name} failed ({e.error.kind})")

agent.events.subscribe(ToolCallPostEvent, on_post)`,
    ToolCallRetryEvent: `from fairlib import ToolCallRetryEvent

agent = SimpleAgent(..., max_tool_retries=2)
agent.events.subscribe(
    ToolCallRetryEvent,
    lambda e: log.info("retrying %s (%d/%d) after %ss", e.tool_name, e.retry_attempt, e.max_tool_retries, e.retry_after),
)`,
    ToolBatchScheduledEvent: `from fairlib import ToolBatchScheduledEvent

def on_batch(e: ToolBatchScheduledEvent) -> None:
    for g in e.groups:
        mode = "in parallel" if g.parallel else "one at a time"
        print(f"step {e.step}: {', '.join(g.tool_names)} {mode}")

agent.events.subscribe(ToolBatchScheduledEvent, on_batch)`,
    NetworkEgressDeniedEvent: `from fairlib import NetworkEgressDeniedEvent

agent.events.subscribe(
    NetworkEgressDeniedEvent,
    lambda e: audit.write(tool=e.tool_name, host=e.host, port=e.port, why=e.reason),
)`,
    DegradedResponseEvent: `from fairlib import DegradedResponseEvent

def on_degraded(e: DegradedResponseEvent) -> None:
    metrics.increment("model.degraded", provider=e.provider, kind=e.kind)

agent.events.subscribe(DegradedResponseEvent, on_degraded)
# the DegradedResponse still reaches your except clause after this fires`,
    BreakerStateChangeEvent: `from fairlib import BreakerStateChangeEvent

agent.events.subscribe(
    BreakerStateChangeEvent,
    lambda e: log.warning("%s breaker %s -> %s after %d failures", e.provider, e.old_state, e.new_state, e.failure_count),
)`,
    PlannerParseErrorEvent: `from fairlib import PlannerParseErrorEvent

def on_parse_error(e: PlannerParseErrorEvent) -> None:
    verb = "retrying" if e.will_retry else "giving up"
    log.warning("step %d: unparseable output (attempt %d), %s", e.step, e.attempt, verb)

agent.events.subscribe(PlannerParseErrorEvent, on_parse_error)`,
    MarkdownFenceStrippedEvent: `from fairlib.core.events import MarkdownFenceStrippedEvent

agent.events.subscribe(
    MarkdownFenceStrippedEvent,
    lambda e: metrics.increment("planner.rescue.fence", provider=e.provider),
)`,
    LeadingJsonRecoveredEvent: `from fairlib.core.events import LeadingJsonRecoveredEvent

agent.events.subscribe(
    LeadingJsonRecoveredEvent,
    lambda e: log.debug("dropped %d trailing chars after the JSON", e.original_length - e.retained_length),
)`,
    DegenerateOutputTrimmedEvent: `from fairlib.core.events import DegenerateOutputTrimmedEvent

agent.events.subscribe(
    DegenerateOutputTrimmedEvent,
    lambda e: log.warning("model output was degenerate (%d -> %d chars)", e.original_length, e.retained_length),
)`,
    PlannerKvFallbackEvent: `from fairlib.core.events import PlannerKvFallbackEvent

agent.events.subscribe(
    PlannerKvFallbackEvent,
    lambda e: log.info("ReActPlanner accepted key-value text for %s", e.tool_name),
)`,
    ToolInputRepairedEvent: `from fairlib.core.events import ToolInputRepairedEvent

agent.events.subscribe(
    ToolInputRepairedEvent,
    lambda e: log.info("repaired %s input: %r -> %r", e.tool_name, e.original_text, e.repaired_text),
)`,
    ModelStreamStartEvent: `from fairlib import ModelStreamStartEvent, StreamSource

def on_start(e: ModelStreamStartEvent) -> None:
    if e.source is StreamSource.VALIDATOR_REWRITE:
        ui.clear_answer()          # the rewrite replaces what was shown

agent.events.subscribe(ModelStreamStartEvent, on_start)`,
    ModelStreamChunkEvent: `from fairlib import ModelStreamChunkEvent

def on_chunk(e: ModelStreamChunkEvent) -> None:
    queue.put_nowait((e.stream_id, e.chunk_index, e.text))   # hot path: enqueue and return

agent.events.subscribe(ModelStreamChunkEvent, on_chunk)`,
    ModelStreamEndEvent: `from fairlib import ModelStreamEndEvent

def on_end(e: ModelStreamEndEvent) -> None:
    if e.finish_reason != "completed":
        ui.show_notice(f"stream ended early: {e.finish_reason}")

agent.events.subscribe(ModelStreamEndEvent, on_end)`,
    MemorySummarizedEvent: `from fairlib import MemorySummarizedEvent

def on_summarized(e: MemorySummarizedEvent) -> None:
    archive.extend(e.dropped)
    ui.show_notice(f"Older turns were summarized ({e.reason.value}).")

agent.events.subscribe(MemorySummarizedEvent, on_summarized)`,
    GroundingAppliedEvent: `from fairlib import GroundingAppliedEvent

agent.events.subscribe(
    GroundingAppliedEvent,
    lambda e: log.info("%d sources injected: %s", e.source_count, ", ".join(e.markers)),
)`,
    CitationVerificationEvent: `from fairlib import CitationVerificationEvent

def on_citations(e: CitationVerificationEvent) -> None:
    if e.fabrication_rate is not None and e.fabrication_rate > 0.2:
        ui.show_notice("Some citations could not be found in the sources.")

agent.events.subscribe(CitationVerificationEvent, on_citations)`,
    PromptsReloadedEvent: `from fairlib import PromptsReloadedEvent

agent.events.subscribe(
    PromptsReloadedEvent,
    lambda e: log.info("prompts for %s reloaded from %s", e.agent_role, e.source_path),
)`,
  };

  const KIND_GLOSS = {
    ToolInvocationError: {
      timeout: "the call timed out", connection: "transport failure", rate_limit: "HTTP 429 (and 503, treated as capacity pressure)",
      validation: "input failed the schema", egress_denied: "the security manager refused the network destination",
      tool_not_found: "dispatch target missing", unknown: "anything else",
    },
  };

  const EVENT_GROUPS = [
    { title: "Agent loop", intro: "The step counter, the two loop guards, and the callbacks around each action.", names: ["AgentStepEvent", "LoopGuardTrippedEvent", "UnverifiedCompletionEvent", "ResponseRepeatEvent", "ActionVerificationEvent", "LifecycleHookEvent"] },
    { title: "Tool dispatch", intro: "Every dispatch is bracketed by exactly one pre and one post event, even on failure.", names: ["ToolCallPreEvent", "ToolCallPostEvent", "ToolCallRetryEvent", "ToolBatchScheduledEvent", "NetworkEgressDeniedEvent"] },
    { title: "Model resilience", intro: "The observability copy of a degraded call and the breaker transitions behind it.", names: ["DegradedResponseEvent", "BreakerStateChangeEvent"] },
    { title: "Planner parse and rescue", intro: "Every silent save the planner performs is visible as an event, so recoveries never hide model-quality problems.", names: ["PlannerParseErrorEvent", "MarkdownFenceStrippedEvent", "LeadingJsonRecoveredEvent", "DegenerateOutputTrimmedEvent", "PlannerKvFallbackEvent", "ToolInputRepairedEvent"] },
    { title: "Streaming", intro: "A model stream is three event types sharing a process-unique stream_id. A step can carry several streams, so group by id, not by step.", names: ["ModelStreamStartEvent", "ModelStreamChunkEvent", "ModelStreamEndEvent"] },
    { title: "Memory", intro: "Pinned messages survive summarization verbatim; this event is how a consumer recovers signal from a compression without re-inference.", names: ["MemorySummarizedEvent"] },
    { title: "Grounding and citation", intro: "Retrieval injection and the fabrication check on what the model wrote against it.", names: ["GroundingAppliedEvent", "CitationVerificationEvent"] },
    { title: "Prompts", intro: "", names: ["PromptsReloadedEvent"] },
  ];

  const EVENT_NOTES = {
    AgentStepEvent: "Fired at the start of every loop step, before the planner runs. step is zero-indexed.",
    LoopGuardTrippedEvent: "Detection only; max_steps remains the hard stop. REPEAT_SIGNATURE means identical tool calls repeated, CONSECUTIVE_ERROR means repeated tool failures (thresholds default to 3 on SimpleAgent).",
    UnverifiedCompletionEvent: "The agent returned a FinalAnswer after every tool attempt in the run failed. The answer is still returned; this event lets you flag or discard a result no tool ever produced. tool_attempts equals tool_failures when it fires.",
    ResponseRepeatEvent: "Two consecutive validator-retry responses exceeded the similarity threshold (difflib ratio). previous and current are verbatim model output and may be sensitive. attempt 2 is the first retry.",
    ActionVerificationEvent: "A post-action verification check ran. feedback is set and truncated when it failed.",
    LifecycleHookEvent: "A lifecycle hook ran at pre_model, pre_tool, or post_tool and chose proceed, modify, or veto. original_value and modified_value are truncated.",
    ToolCallPreEvent: "Fired immediately before a tool dispatches. tool_input is a defensive copy; call_index is the position within the turn's batch.",
    ToolCallPostEvent: "Pairs 1:1 with the pre event. observation is the exact text the model will see; error is the typed ToolInvocationError when succeeded is False. This is where your code learns why a tool call failed inside arun().",
    ToolCallRetryEvent: "The agent is re-dispatching a retryable tool failure (max_tool_retries on SimpleAgent, default 0). retry_after is the clamped back-off; the round sleeps for the maximum across its pending calls. Validation failures are never retried this way.",
    ToolBatchScheduledEvent: "Fired once per batch dispatch (including retry rounds) before any call runs. groups is a tuple of ScheduledGroup: read-only groups run concurrently, everything else is a sequential barrier.",
    NetworkEgressDeniedEvent: "Pairs with the NetworkEgressDeniedError the loop turned into an observation. Subscribe to it to audit every refused destination.",
    DegradedResponseEvent: "A model call inside the agent raised DegradedResponse; the exception still propagates, this is the observability copy. Fields mirror the error.",
    BreakerStateChangeEvent: "A circuit-breaker transition, when breakers are enabled in settings.yml (breaker.enabled).",
    PlannerParseErrorEvent: "Every PlannerParseError in the loop, including the automatic retry. attempt is 1 on the first consecutive failure of the turn; raw_output is truncated and sensitive.",
    MarkdownFenceStrippedEvent: "Parsing succeeded only after unwrapping a markdown code fence.",
    LeadingJsonRecoveredEvent: "The planner kept only the first JSON value and discarded trailing text.",
    DegenerateOutputTrimmedEvent: "A parse succeeded only after trimming degenerate output (runaway repetition).",
    PlannerKvFallbackEvent: "ReActPlanner accepted SimpleReAct-style key-value text after JSON parsing failed.",
    ToolInputRepairedEvent: "Comma-separated key-value tool_input text was rewritten to a dict before validation.",
    ModelStreamStartEvent: "PLANNER streams carry the planner's raw wire format and need a format filter (KVFinalAnswerStreamFilter); VALIDATOR_REWRITE streams are plain answer text and must not be filtered. simulated is True when a non-streaming adapter's buffered response is replayed as one chunk.",
    ModelStreamChunkEvent: "One incremental delta. text is always non-empty; chunk_index is 0-based and contiguous, so concatenating in order rebuilds the response. Subscribers run on the consumption hot path: enqueue and return.",
    ModelStreamEndEvent: "Exactly one per stream. total_chars is 0 unless finish_reason is completed.",
    MemorySummarizedEvent: "One summarization pass: the messages dropped, the ones kept, the replacement summary, and the SummarizationReason.",
    GroundingAppliedEvent: "Retrieved hits were numbered and injected as cite-only context; markers are the S1, S2 labels the model may cite.",
    CitationVerificationEvent: "fabrication_rate is not_found / (verified + not_found), None when nothing was checkable.",
    PromptsReloadedEvent: "Prompt content was hot-reloaded into a running agent.",
  };

  const TOOLS = [
    { name: "safe_calculator", cls: "SafeCalculatorTool", se: "read_only", cap: "", note: "AST walker, never eval", cat: "Computation", detail: "Evaluates a basic arithmetic expression (+ - * /, parentheses) by walking the AST; there is no eval anywhere in it, and a Semgrep rule guards that this stays true. Input: expression: str. Output: TextResult." },
    { name: "advanced_calculus_tool", cls: "AdvancedCalculusTool", se: "read_only", cap: "", note: "symbolic math", cat: "Computation", detail: "Symbolic derivatives and integrals: derivative(x**2, x), integral(sin(x), x), integral(x**2, x, 0, 2). Input: expression: str. Output: TextResult." },
    { name: "weather", cls: "WeatherTool", se: "read_only", cap: "", note: "simulated forecast (teaching tool)", cat: "Network", detail: "A simulated forecast keyed on a city name. It exists so tutorials and tests can exercise the full tool loop with zero keys and zero network; do not expect real weather from it." },
    { name: "search_knowledge_base", cls: "RAGQueryTool", se: "read_only", cap: "", note: "RAG retrieval with citation markers", cat: "Knowledge", detail: "Queries the RAG pipeline (embedder, vector store, retriever) behind the agent. Returned passages are numbered [S1], [S2], and the description instructs the model to cite only those markers; pair it with GroundingAppliedEvent and CitationVerificationEvent to measure fabrication. Input: query: str. Output: TextResult." },
    { name: "read_file", cls: "ReadFileTool", se: "read_only", cap: "filesystem.read", note: "root-jailed", cat: "Filesystem", detail: "Read a text file, optionally a line window (path, offset, limit). Output FileContent: path, content, start_line, returned_lines, total_lines, size_bytes, truncated. Binary files are refused. Every path is resolved and confined inside the root the instance was built with; escaping the root is a typed failure, not a warning." },
    { name: "list_dir", cls: "ListDirTool", se: "read_only", cap: "filesystem.read", note: "root-jailed", cat: "Filesystem", detail: "List a directory (path, empty for the root). Output DirListing: entries with type, size, and modification time." },
    { name: "glob", cls: "GlobTool", se: "read_only", cap: "filesystem.read", note: "root-jailed", cat: "Filesystem", detail: "Find files by pattern (pattern, limit), sorted newest first. Output GlobMatches: pattern, matches, truncated." },
    { name: "grep", cls: "GrepTool", se: "read_only", cap: "filesystem.read", note: "root-jailed", cat: "Filesystem", detail: "Search file contents by regular expression (pattern, path, glob, ignore_case, max_matches). Output GrepResult: per-file summaries, matching lines as path:line: text, truncated. Binary files are skipped." },
    { name: "write_file", cls: "WriteFileTool", se: "mutating", cap: "filesystem.write", note: "root-jailed, create-only", cat: "Filesystem", detail: "Create a new file (path, content). Fails if the file exists; changing an existing file is edit_file's job. Output WriteResult: path, bytes_written." },
    { name: "edit_file", cls: "EditFileTool", se: "mutating", cap: "filesystem.write", note: "root-jailed, exact-match replace", cat: "Filesystem", detail: "Replace an exact substring in an existing file (path, old_string, new_string). Fails if the target text is missing or appears more than once, so an edit can never land in the wrong place. Output EditResult." },
    { name: "shell", cls: "ShellTool", se: "mutating", cap: "shell.exec", note: "root cwd, timeout-capped", cat: "Execution", detail: "Run a shell command from the root directory (command, timeout; the default timeout comes from limits.shell.default_timeout_seconds). Output ShellResult: command, exit_code, stdout, stderr, timed_out. Routed through the security manager; this is the tool the threat model treats as the sharpest edge, so registries should include it deliberately, not by default." },
    { name: "run_code_with_tests", cls: "CodeExecutionTool", se: "mutating", cap: "code_execution", note: "sandboxed pytest run", cat: "Execution", detail: "Execute a student's Python (student_code) against a pytest module (test_code) in a sandbox and return the results. Built for autograder pipelines. Output: TextResult." },
    { name: "graphing_tool", cls: "GraphingTool", se: "mutating", cap: "filesystem_write", note: "plot generation", cat: "Execution", detail: "Turn structured JSON data into plots: generates plotting code, executes it safely, saves the images, and returns plot metadata and file paths. Plot filenames are unique per call (timestamp plus random suffix), and render execution is serialized process-wide because the plotting library keeps global state. Input: StringInput (input: str). Output: TextResult." },
    { name: "web_searcher", cls: "WebSearcherTool", se: "external_read", cap: "network", note: "egress allowlist: www.googleapis.com:443", cat: "Network", detail: "Web search. Input: query, optional search_type, extract_content. Declares its egress as www.googleapis.com:443; the security manager enforces that nothing else is reachable. Output: TextResult." },
    { name: "web_data_extractor", cls: "WebDataExtractor", se: "external", cap: "network", note: "multi-strategy extraction", cat: "Network", detail: "Extracts structured data from a web source: APIs, downloads, forms, tables, documents, choosing a strategy per content type. Input: StringInput. Output: TextResult." },
    { name: "grade_essay_from_rubric", cls: "GradeEssayFromRubricTool", se: "external", cap: "", note: "calls the bound LLM", cat: "Grading", detail: "Synthesizes a structured JSON grade for an essay from a rubric plus prior analyses (rubric, content_feedback, style_feedback, fact_check_results, essay). Calls the LLM it is constructed with, hence external. Output GradeResult carrying a typed FinalGrade." },
    { name: "grade_code_from_rubric", cls: "GradeCodeFromRubricTool", se: "external", cap: "", note: "calls the bound LLM", cat: "Grading", detail: "The same shape for code (rubric, test_results, static_analysis, logic_review, code). Output GradeResult." },
    { name: "(per worker)", cls: "WorkerAgentTool", se: "per_instance", cap: "", note: "a worker agent as a tool", cat: "Workers", detail: "Wraps any agent as a typed tool, so delegating a subtask to a worker is an ordinary tool call: the batch loop's scheduling, observations, events, and guards apply to delegation unchanged. Name and description are per instance. Two hazards are handled for you: a worker is not reentrant, so delegations to one worker serialize on a shared lock even when it is wrapped under two tool names; and a delegation chain that reaches the same worker again fails with a typed error instead of recursing without bound. Build a manager with its workers via build_worker_manager (see Enhance your agent)." },
  ];

  const CONTRACT = [
    ["READ_ONLY", "Runs in parallel with other read-only and external-read calls in the same turn. The only side effect that may be cached."],
    ["EXTERNAL_READ", "Reads from outside the process (network). Parallel with read-only calls, never cached."],
    ["MUTATING", "Changes local state (files, shell). A sequential barrier: nothing runs beside it. Never cached."],
    ["EXTERNAL", "Acts on the outside world or spends money (an LLM call, a form post). Sequential, never cached."],
  ];

  /* The base agent every feature below is added to. */
  const BASE_AGENT = `from fairlib import (
    HuggingFaceAdapter, SafeCalculatorTool, SimpleAgent, SimpleReActPlanner,
    ToolExecutor, ToolRegistry, WorkingMemory,
)

llm = HuggingFaceAdapter("dolphin3-qwen25-3b")
registry = ToolRegistry()
registry.register_tool(SafeCalculatorTool())
planner = SimpleReActPlanner(llm, registry)

agent = SimpleAgent(
    llm=llm,
    planner=planner,
    tool_executor=ToolExecutor(registry),
    memory=WorkingMemory(),
    max_steps=10,
)
answer = await agent.arun("What is 45 * 11?")`;

  const FEATURES = [
    { title: "The base agent", eyebrow: "start here", intro: "Every feature on this page is a keyword on this constructor, a keyword on arun(), or a subscription on the bus it carries. Build this once, then add.", refs: ["MaxStepsExceeded", "PlannerParseError"],
      code: BASE_AGENT,
      note: "<b>llm</b> is any adapter (HuggingFace, Ollama, OpenAI, Anthropic, a load balancer); nothing above the adapter knows which. <b>planner</b> turns history into the next action; <code>SimpleReActPlanner</code> suits small local models, <code>ReActPlanner</code> and <code>MultiActionReActPlanner</code> suit stronger ones. <b>max_steps</b> is the hard stop." },
    { title: "Shape the role prompt", eyebrow: "prompting", intro: "The planner owns a PromptBuilder. The tool catalog is rendered from the schemas and is not yours to write; the role definition is.", refs: [],
      code: `from fairlib import RoleDefinition

planner = SimpleReActPlanner(llm, registry)
planner.prompt_builder.role_definition = RoleDefinition(
    "You are an expert mathematical calculator. Reason step by step. "
    "When you call safe_calculator, pass only a pure arithmetic expression "
    "in the expression field, with no words. Keep final answers short."
)`,
      note: "Describe how to use the tools, not what they are: the catalog already says what they are. A role prompt that restates the catalog drifts the moment a schema changes." },
    { title: "Validate the final answer", eyebrow: "arun(validator=)", intro: "Your validator sees the candidate answer. Approve releases it; reject sends only the wrap-up back for a rewrite, with your feedback shown to the model. The tool work is kept.", refs: ["ValidatorRejectedError", "ValidatorError", "ResponseRepeatEvent"],
      code: `from fairlib import ValidatorRejectedError, Verdict

async def house_format(text: str) -> Verdict:
    if text.startswith("ANSWER:"):
        return Verdict.approve()
    return Verdict.reject("Start the reply with 'ANSWER:' so the frontend can parse it.")

try:
    reply = await agent.arun(question, validator=house_format, max_retries=2)
except ValidatorRejectedError as e:
    reply = "ANSWER: (unverified) " + e.last_response`,
      note: "Structured output is the same primitive: a validator that parses JSON against your schema and rejects with the parse error as feedback. <b>max_retries</b> counts corrective rewrites; the total is one original plus that many." },
    { title: "Intercept the loop with lifecycle hooks", eyebrow: "lifecycle_hooks=", intro: "Three points: pre_model (before the planner), pre_tool (before a dispatch), post_tool (after it). A hook returns HookResult: proceed, veto with a reason, or modify the request, the tool input, or the observation.", refs: ["LifecycleHookEvent", "LifecycleHookError"],
      code: `from fairlib import (
    CallableLifecycleHooks, HookResult, LifecycleHookEvent,
    PostToolHookContext, PreToolHookContext,
)

async def allow_calculator_only(ctx: PreToolHookContext) -> HookResult:
    if ctx.tool_name != "safe_calculator":
        return HookResult.veto(f"tool {ctx.tool_name!r} is not allowed")
    return HookResult.proceed_default()

async def audit_observation(ctx: PostToolHookContext) -> HookResult:
    return HookResult.modify_observation(f"[audited] {ctx.observation}", reason="audit label")

agent = SimpleAgent(..., lifecycle_hooks=CallableLifecycleHooks(
    pre_tool=allow_calculator_only,
    post_tool=audit_observation,
))
agent.events.subscribe(LifecycleHookEvent, lambda e: print(e.hook_point, e.action, e.reason))`,
      note: "A veto never dispatches the tool; the model sees a synthetic failed observation and can plan around it. Hooks are policy. Use the verifier below for checks on real tool output. Only install hooks from trusted code: a post-tool <code>modify_observation</code> bypasses input validation." },
    { title: "Verify tool output before it is believed", eyebrow: "action_verifier=", intro: "Runs after the post-tool hook on every successful observation. A rejection appends your feedback to the observation and emits an event; the model reads the feedback on its next step.", refs: ["ActionVerificationEvent", "ActionVerificationError"],
      code: `from fairlib import VerificationContext, VerificationResult

async def require_numeric(ctx: VerificationContext) -> VerificationResult:
    if any(ch.isdigit() for ch in ctx.observation):
        return VerificationResult.approve()
    return VerificationResult.reject("Calculator output must include at least one digit.")

agent = SimpleAgent(..., action_verifier=require_numeric)`,
      note: "Real verifiers close over expected values, schema probes, or a second tool call. The framework only sees the <b>VerificationResult</b>. Raise only for a broken verifier; that aborts the run with <b>ActionVerificationError</b>." },
    { title: "Retry flaky tools automatically", eyebrow: "max_tool_retries=", intro: "Re-dispatch timeouts, connection failures, and rate limits for read-only and external-read tools within the same turn, sleeping for the tool's retry_after.", refs: ["ToolCallRetryEvent", "ToolInvocationError"],
      code: `from fairlib import ToolCallRetryEvent

agent = SimpleAgent(..., max_tool_retries=2)
agent.events.subscribe(
    ToolCallRetryEvent,
    lambda e: print(f"retry {e.retry_attempt}/{e.max_tool_retries} of {e.tool_name} after {e.retry_after}s"),
)`,
      note: "Only idempotent reads are retried. A <b>MUTATING</b> or <b>EXTERNAL</b> call may have partly happened, so it is never re-sent, and nothing before a later barrier is either. Validation failures are not retried; the model has to fix its input." },
    { title: "Tune the loop guards", eyebrow: "constructor knobs", intro: "Two guards watch for a stuck model and emit an event when tripped; max_steps ends the run; max_parse_attempts bounds the corrective reprompt on unparseable output.", refs: ["LoopGuardTrippedEvent", "MaxStepsExceeded", "PlannerParseErrorEvent"],
      code: `from fairlib import GuardType, LoopGuardTrippedEvent

agent = SimpleAgent(
    ...,
    max_steps=8,
    max_parse_attempts=2,            # planner parse attempts, counting the first
    repeat_signature_threshold=3,    # identical tool calls in a row
    consecutive_error_threshold=3,   # failed tool calls in a row
    max_actions_per_turn=4,          # cap a batch planner's fan-out
)

def on_guard(e: LoopGuardTrippedEvent) -> None:
    if e.guard_type is GuardType.CONSECUTIVE_ERROR:
        print(f"stuck: {e.count} failures in a row at step {e.step}")

agent.events.subscribe(LoopGuardTrippedEvent, on_guard)`,
      note: "The guards detect and report; they do not stop the run. To stop early, lower <code>max_steps</code> or veto from a pre-model hook once your subscriber has seen the guard trip." },
    { title: "Keep long conversations in budget", eyebrow: "SummarizingMemory", intro: "Swap WorkingMemory for SummarizingMemory and old turns are compressed into a summary before the context overflows. Pin the messages that must survive verbatim.", refs: ["MemorySummarizedEvent"],
      code: `from fairlib import MemorySummarizedEvent, Message, SummarizingMemory

memory = SummarizingMemory(
    llm,
    max_history_length=12,        # compress when the history is longer than this
    messages_to_keep_at_end=4,    # the freshest turns stay verbatim
    max_context_tokens=6000,      # or trigger on a token budget
    events=bus,
)
agent = SimpleAgent(..., memory=memory, events=bus)

# a constraint the summary must never lose
await agent.arun(Message(role="user", content="Budget is $2,000 total.", importance="pinned"))

bus.subscribe(MemorySummarizedEvent, lambda e: print(f"compressed {len(e.dropped)} messages: {e.reason}"))`,
      note: "Pinned messages are excluded from summarization and reinserted in place. The event carries the dropped messages, so nothing is lost silently; archive them if you need the raw turns later." },
    { title: "Stream tokens to a UI", eyebrow: "stream=True", intro: "The planner streams its own model calls as events. Route by source: planner streams carry the wire format and go through a filter; validator-rewrite streams are plain answer text.", refs: ["ModelStreamStartEvent", "ModelStreamChunkEvent", "ModelStreamEndEvent"],
      code: `from fairlib import (
    KVFinalAnswerStreamFilter, ModelStreamChunkEvent, ModelStreamEndEvent,
    ModelStreamStartEvent, StreamSource,
)

llm = HuggingFaceAdapter(MODEL_NAME, stream=True)
planner = SimpleReActPlanner(llm, registry, stream=True)
agent = SimpleAgent(llm, planner, ToolExecutor(registry), WorkingMemory(), stream=True, events=bus)

filters: dict[int, KVFinalAnswerStreamFilter] = {}

def on_start(e: ModelStreamStartEvent) -> None:
    if e.source is StreamSource.PLANNER:
        filters[e.stream_id] = KVFinalAnswerStreamFilter()

def on_chunk(e: ModelStreamChunkEvent) -> None:
    text = filters[e.stream_id].feed(e.text) if e.source is StreamSource.PLANNER else e.text
    if text:
        ui.append(text)

def on_end(e: ModelStreamEndEvent) -> None:
    if e.source is StreamSource.PLANNER:
        ui.append(filters.pop(e.stream_id).finish())

bus.subscribe(ModelStreamStartEvent, on_start)
bus.subscribe(ModelStreamChunkEvent, on_chunk)
bus.subscribe(ModelStreamEndEvent, on_end)
answer = await agent.arun(question)      # the return value is identical either way`,
      note: "Chunk subscribers run on the hot path: append and return. Treat \"the run returned an answer but the filter emitted nothing\" as fall back to the returned text." },
    { title: "Bookmark, rewind, and survive a crash", eyebrow: "checkpoints and sessions", intro: "save_state bookmarks a history position you can rewind to in-process. JsonSessionStore and SessionRegistry persist a session to disk so a fresh process can pick it up.", refs: [],
      code: `# in-process bookmark and rewind
checkpoint = agent.save_state("agent-checkpoint.json", metadata={"after": "turn-1"})
await agent.arun("What is the weather in Denver?")
agent.load_state("agent-checkpoint.json")      # history is back at the bookmark

# across a crash
from fairlib import JsonSessionStore, SessionRegistry, SessionStatus

registry = SessionRegistry(JsonSessionStore("./sessions"))
registry.register("classroom-demo", agent)
await agent.arun("Calculate 7 * 6.")
registry.persist("classroom-demo", status=SessionStatus.RUNNING)

# after the restart, with a freshly built agent
registry.recover("classroom-demo", new_agent)
await new_agent.arun("Continue with 9 + 1.")`,
      note: "A checkpoint stores history, not model weights or tool state. <code>recover_interrupted_sessions()</code> on the store lists sessions that were still running when the process died." },
    { title: "Export a structured trace", eyebrow: "arun_with_trace()", intro: "Run the same call and get back the answer plus every event the run emitted, grouped by step, as a serializable record.", refs: ["AgentStepEvent", "ToolCallPostEvent"],
      code: `trace = await agent.arun_with_trace(question, trace_metadata={"course": "math142"})

print(trace.output, trace.status)
print([e.event_type for e in trace.events])
save_json(trace.to_dict())           # steps, tool calls, parse errors, guards, all in one file`,
      note: "A failed run is reproducible from its trace alone. This is the artifact to attach to a bug report or a grading appeal." },
    { title: "Fan out to worker agents", eyebrow: "build_worker_manager", intro: "Wrap agents as tools and hand them to a manager. Delegation is then an ordinary tool call with the loop's scheduling, events, and guards; read-only workers run in parallel.", refs: ["ToolBatchScheduledEvent", "ConfigurationError"],
      code: `from fairlib import SideEffect, WorkerAgentTool, build_worker_manager

researcher = build_agent(llm, [WebSearcherTool()])
analyst = build_agent(llm, [SafeCalculatorTool()])

manager = build_worker_manager(llm, [
    WorkerAgentTool(researcher, name="researcher",
                    description="Delegate a research question about country facts.",
                    side_effect=SideEffect.READ_ONLY),
    WorkerAgentTool(analyst, name="analyst",
                    description="Delegate a math subtask, phrased as a complete question.",
                    side_effect=SideEffect.READ_ONLY),
], events=bus)

answer = await manager.arun("What is the capital of France, and separately, what is 125 * 8?")`,
      note: "The manager is a plain <code>SimpleAgent</code> over the worker tools, so it can itself be wrapped as a worker. <b>READ_ONLY</b> is your assertion that the worker mutates nothing; the default is <b>EXTERNAL</b>, a sequential barrier." },
    { title: "Ground answers in your documents and check the citations", eyebrow: "two-sided grounding", intro: "The RAG tool numbers every retrieved passage and tells the model to cite only those markers. After the run, the verifier checks each citation against what was actually retrieved.", refs: ["GroundingAppliedEvent", "CitationVerificationEvent"],
      code: `from fairlib import CitationVerifier, GroundingAppliedEvent, RAGQueryTool

registry.register_tool(RAGQueryTool(retriever))           # returns passages as [S1], [S2], ...
contexts = []
bus.subscribe(GroundingAppliedEvent, lambda e: contexts.append(e))

answer = await agent.arun(question)
report = CitationVerifier().verify(answer, grounded_context)
print(report.fabrication_rate)          # not_found / (verified + not_found)`,
      note: "A citation the sources cannot back is <b>not_found</b>; one the verifier could not examine is <b>could_not_check</b>, a normal outcome. Build the knowledge base with <code>DocumentProcessor</code>, an embedder, and a vector store (Chroma, FAISS, or in-memory)." },
    { title: "Save and reload an agent's configuration", eyebrow: "save_agent_config / load_agent", intro: "Export the wiring (planner, tools, memory, prompts) to JSON or YAML and rebuild the agent later against any model.", refs: [],
      code: `from fairlib import load_agent, save_agent_config

save_agent_config(agent, "calculator-agent.yaml", output_format="yaml")
same_agent = load_agent("calculator-agent.yaml", llm)`,
      note: "The document is deterministic, so it diffs cleanly in version control. Multi-agent setups export with <code>save_multi_agent_config</code> and load with <code>load_multi_agent</code>." },
    { title: "Fail fast on a sick provider", eyebrow: "circuit breaker", intro: "Opt in through settings.yml and repeated provider failures open a per-provider breaker; calls during the cooldown fail immediately with kind circuit_open instead of waiting on a hung endpoint.", refs: ["DegradedResponse", "BreakerStateChangeEvent"],
      code: `# fairlib/config/settings.yml
breaker:
  enabled: true
  failure_threshold: 5      # failures within the window that open the breaker
  window_seconds: 60
  cooldown_seconds: 30      # then one half-open probe`,
      note: "While the breaker is open <b>DegradedResponse.kind</b> is <code>circuit_open</code>, not retryable, with <code>retry_after</code> set to the remaining cooldown. Adapters also carry their own hard timeout, so a hung call ends in a typed <code>timeout</code> at the deadline you configured." },
  ];

  const RECIPES = [
    { title: "Catch what arun() can raise", intro: "One except ladder covers the whole run. Most specific first; the base class last as the backstop that keeps every framework failure typed.", refs: ["DegradedResponse", "MaxStepsExceeded", "PlannerParseError", "ValidatorRejectedError", "ConfigurationError", "FairlibError"],
      code: `from fairlib import (
    ConfigurationError, DegradedResponse, FairlibError, MaxStepsExceeded,
    PlannerParseError, ValidatorRejectedError,
)

try:
    answer = await agent.arun(question)
except DegradedResponse as e:          # the model call failed; e.kind says how
    answer = await handle_degraded(e)
except MaxStepsExceeded as e:          # the loop never reached a final answer
    answer = summarize_partial(e.partial_history)
except PlannerParseError as e:         # the model cannot speak the planner's format
    log.error("unparseable output after retries: %r", e.raw_output)
    raise
except ValidatorRejectedError as e:    # your validator said no every time
    answer = e.last_response
except ConfigurationError:             # wiring or environment; fix before calling again
    raise
except FairlibError as e:              # anything else the framework classified
    log.exception("run failed: %s", e)
    raise`,
      note: "Tool failures are absent from this ladder on purpose: inside <code>arun()</code> a tool failure becomes an observation the model reacts to. Your code sees it on <b>ToolCallPostEvent</b> (next recipes), not as an exception." },
    { title: "Route a degraded model call", intro: "Three outcomes, decided by the two policy axes on the error. Never read the message text.", refs: ["DegradedResponse", "DegradedResponseEvent"],
      code: `import asyncio
from fairlib import DegradedResponse

async def ask(question: str, attempts: int = 3) -> str:
    for attempt in range(attempts):
        try:
            return await agent.arun(question)
        except DegradedResponse as e:
            if e.retryable and attempt < attempts - 1:
                # rate_limit, timeout, connection, server_error
                await asyncio.sleep(e.retry_after or 2.0 * (attempt + 1))
                continue
            if e.should_compress:
                # context_length or resource_exhausted: the history is too big
                # for this model; give the agent a SummarizingMemory (see
                # Enhance your agent) rather than re-sending the same context
                raise
            raise   # auth, quota, bad_request, malformed_response, circuit_open`,
      note: "fairlib emits <b>DegradedResponseEvent</b> and re-raises; it does not retry a model call for you. <code>e.kind == \"rate_limit\"</code> also works because <b>Kind</b> subclasses <code>str</code>." },
    { title: "Watch every tool call the agent makes", intro: "Pre and post events pair 1:1. The post event carries the exact observation and the typed error, so a monitor never parses log text.", refs: ["ToolCallPreEvent", "ToolCallPostEvent"],
      code: `from fairlib import AgentEventBus, ToolCallPostEvent, ToolCallPreEvent

bus = AgentEventBus()

def on_pre(e: ToolCallPreEvent) -> None:
    print(f"step {e.step} -> {e.tool_name}({e.tool_input})")

def on_post(e: ToolCallPostEvent) -> None:
    status = "ok" if e.succeeded else f"FAILED ({e.error.kind})"
    print(f"step {e.step} <- {e.tool_name}: {status}")

bus.subscribe(ToolCallPreEvent, on_pre)
bus.subscribe(ToolCallPostEvent, on_post)

agent = SimpleAgent(llm, planner, executor, memory, events=bus)
answer = await agent.arun(question)`,
      note: "Pass the bus to <code>SimpleAgent(events=)</code> and it binds the same bus into the executor, the model, and the planner. Without one, <code>agent.events</code> is a bus the agent created; subscribe to that instead." },
    { title: "See why a tool call failed", intro: "Inside arun() the typed error rides on the post event. Route by isinstance there, exactly as you would in an except clause.", refs: ["ToolCallPostEvent", "ToolInputValidationError", "NetworkEgressDeniedError", "ToolInvocationError"],
      code: `from fairlib import (
    NetworkEgressDeniedError, ToolCallPostEvent, ToolInputValidationError,
)

def on_post(e: ToolCallPostEvent) -> None:
    if e.succeeded:
        return
    err = e.error
    if isinstance(err, ToolInputValidationError):
        print(f"model sent bad input to {e.tool_name}: {e.tool_input}")
        print(err.schema_hint)                  # what it should have sent
    elif isinstance(err, NetworkEgressDeniedError):
        print(f"{e.tool_name} may not reach {err.host}:{err.port}")
    elif err.retryable:
        print(f"{e.tool_name}: transient {err.kind}, retry_after={err.retry_after}")
    else:
        print(f"{e.tool_name}: {err.kind}: {e.observation}")

agent.events.subscribe(ToolCallPostEvent, on_post)`,
      note: "<b>e.observation</b> is the text the model saw, verbatim. If the model keeps failing the same call, the consecutive-error guard fires next (see the walkthrough)." },
    { title: "Validate the final answer with retry", intro: "The validator gates the wrap-up only; the agent's tool work is kept and the rejected text plus your feedback is fed back as ephemeral context.", refs: ["ValidatorRejectedError", "ValidatorError"],
      code: `from fairlib import ValidatorError, ValidatorRejectedError, Verdict

async def must_cite(text: str) -> Verdict:
    if "[S" in text:
        return Verdict.approve()
    return Verdict.reject("Cite at least one source marker such as [S1].")

try:
    answer = await agent.arun(question, validator=must_cite, max_retries=2)
except ValidatorRejectedError as e:
    print(f"gave up after {e.attempt_count} attempts: {e.last_feedback}")
    answer = e.last_response          # sensitive: the gated content
except ValidatorError as e:
    log.exception("validator is broken on attempt %d", e.attempt)
    raise`,
      note: "Make the rejection feedback actionable; it is what the model reads on the retry. A validator that raises is a bug, and fairlib aborts with <b>ValidatorError</b> rather than spending retries on it." },
    { title: "Salvage a run that hit max_steps", intro: "The hard stop carries the partial history, so a stuck run is still a trace.", refs: ["MaxStepsExceeded", "LoopGuardTrippedEvent"],
      code: `from fairlib import LoopGuardTrippedEvent, MaxStepsExceeded

tripped: list[LoopGuardTrippedEvent] = []
agent.events.subscribe(LoopGuardTrippedEvent, tripped.append)

try:
    answer = await agent.arun(task)
except MaxStepsExceeded as e:
    tail = [m.content[:80] for m in e.partial_history[-3:]]
    why = ", ".join(f"{t.guard_type.value} x{t.count} at step {t.step}" for t in tripped)
    log.warning("stopped at %d steps (%s); last messages: %s",
                e.max_steps, why or "no guard tripped", tail)
    answer = "I could not finish that; here is how far I got: ..."`,
      note: "The guards fire early (default threshold 3 for repeated identical calls and for consecutive tool failures) but only detect. If you want to stop earlier than <code>max_steps</code>, lower it or veto from a pre-model hook." },
    { title: "\"Said no\" versus \"is broken\"", intro: "All three callback errors follow one pattern: a rejection is retried with feedback, a raising callback aborts with the cause chained.", refs: ["ValidatorError", "ActionVerificationError", "LifecycleHookError"],
      code: `from fairlib import ActionVerificationError, LifecycleHookError, ValidatorError

try:
    answer = await agent.arun(
        task,
        validator=my_validator,
        action_verifier=my_verifier,
        lifecycle_hooks=my_hooks,
    )
except (ValidatorError, ActionVerificationError, LifecycleHookError) as e:
    # Your callback raised. The original exception is chained.
    where = getattr(e, "hook_point", None) or getattr(e, "tool_name", None)
    log.error("callback defect at %s: %r", where, e.__cause__)
    raise`,
      note: "To reject from inside a callback, return the rejection (<code>Verdict.reject</code>, <code>VerificationResult.reject</code>, <code>HookResult.veto</code>). Reserve raising for genuine bugs, which is exactly how fairlib treats it." },
    { title: "Audit every network denial", intro: "The loop turns a refused destination into an observation; the event is where your code records it.", refs: ["NetworkEgressDeniedEvent", "NetworkEgressDeniedError"],
      code: `from fairlib import NetworkEgressDeniedEvent

def on_egress_denied(e: NetworkEgressDeniedEvent) -> None:
    audit.write(tool=e.tool_name, host=e.host, port=e.port, why=e.reason)

agent.events.subscribe(NetworkEgressDeniedEvent, on_egress_denied)
answer = await agent.arun(question)`,
      note: "The model is told the destination was refused (kind <code>egress_denied</code>, not retryable) and plans around it. The event is the only place a denial is guaranteed to be visible to your code." },
    { title: "Count the planner's silent saves", intro: "Every rescue the planner performs is an event. A rising rescue rate is a model-quality signal, not a success.", refs: ["MarkdownFenceStrippedEvent", "LeadingJsonRecoveredEvent", "DegenerateOutputTrimmedEvent", "PlannerKvFallbackEvent", "ToolInputRepairedEvent", "PlannerParseErrorEvent"],
      code: `from collections import Counter
from fairlib import PlannerParseErrorEvent
from fairlib.core.events import (        # the rescue events are not re-exported at the top level
    DegenerateOutputTrimmedEvent,
    LeadingJsonRecoveredEvent,
    MarkdownFenceStrippedEvent,
    PlannerKvFallbackEvent,
    ToolInputRepairedEvent,
)

rescues: Counter[str] = Counter()
for event_type in (
    MarkdownFenceStrippedEvent, LeadingJsonRecoveredEvent,
    DegenerateOutputTrimmedEvent, PlannerKvFallbackEvent,
    ToolInputRepairedEvent, PlannerParseErrorEvent,
):
    agent.events.subscribe(event_type, lambda e: rescues.update([type(e).__name__]))

for question in eval_set:
    await agent.arun(question)
print(rescues.most_common())   # e.g. [("MarkdownFenceStrippedEvent", 41), ...]`,
      note: "A model that needs the fence stripped on 40 percent of turns is telling you its prompt or its size is wrong; the rescue keeps the run going, the count tells you to fix the cause." },
    { title: "Raise typed errors from your own tool", intro: "Capstones write tools. Inside acall, raise ToolInvocationError when you know the kind; anything else that escapes is wrapped for you with kind unknown.", refs: ["ToolInvocationError"],
      code: `from fairlib import AbstractTool, SideEffect, TextResult, ToolInvocationError
from pydantic import BaseModel, Field

class LookupInput(BaseModel):
    key: str = Field(description="The record key to look up.")

class LookupTool(AbstractTool):
    name = "lookup"
    description = "Look up one record by key."
    input_schema = LookupInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL_READ

    async def acall(self, tool_input: LookupInput) -> TextResult:
        try:
            row = await self._client.fetch(tool_input.key)
        except httpx.HTTPStatusError as exc:
            # Let the boundary classify it: 429/503 -> rate_limit, retryable.
            raise ToolInvocationError.wrap(self.name, exc) from exc
        if row is None:
            raise ToolInvocationError(
                f"no record for key {tool_input.key!r}; keys look like 'ACC-1234'",
                tool_name=self.name,
                retryable=False,
            )
        return TextResult(text=row.as_text())`,
      note: "The model sees <code>render_observation()</code> of whatever you raise, so write the message for the model: what went wrong and what would work. Never return an error string as a successful result." },
    { title: "Recover signal from a summarization", intro: "Pinned messages survive verbatim; everything else can be dropped. The event hands you the dropped messages, so nothing is lost silently.", refs: ["MemorySummarizedEvent"],
      code: `from fairlib import MemorySummarizedEvent, Message, SummarizationReason

await agent.arun(Message(role="user", content=rubric_text, importance="pinned"))

def on_summarized(e: MemorySummarizedEvent) -> None:
    archive.extend(e.dropped)                     # keep the raw turns elsewhere
    if e.reason is SummarizationReason.ADAPTER_FAILURE_FALLBACK:
        log.warning("summary produced by fallback, not the model")

agent.events.subscribe(MemorySummarizedEvent, on_summarized)`,
      note: "Anything the run must never lose is <code>importance=\"pinned\"</code>. The event is for signal you want to keep outside the context window, such as an audit trail of the exact turns that were compressed." },
    { title: "Flag an answer no tool ever produced", intro: "A FinalAnswer after every tool call failed is still returned; this event is your chance to discard or annotate it.", refs: ["UnverifiedCompletionEvent"],
      code: `from fairlib import UnverifiedCompletionEvent

unverified: list[UnverifiedCompletionEvent] = []
agent.events.subscribe(UnverifiedCompletionEvent, unverified.append)

answer = await agent.arun(task)
if unverified:
    e = unverified[-1]
    answer = f"[unverified: {e.tool_failures}/{e.tool_attempts} tool calls failed] " + answer`,
      note: "This is the difference between an agent that answered from evidence and one that answered from memory after its evidence-gathering failed. Surface it; do not average it away." },
  ];

  /* The walkthrough. Field values are illustrative but shaped exactly the way fairlib renders them. */
  const SCHEMA_HINT = `    path (string, required): File path relative to the tool's root directory.
    offset (integer, default 0): Zero-based line number to start reading from.
    limit (integer, optional): Maximum number of lines to return; omit to read to the byte cap.
    Example call: {"path": "text", "offset": 0, "limit": 0}`;
  const BAD_OBS = `Error in tool 'read_file': Input for tool 'read_file' did not match its schema ReadFileInput: 1 validation error for ReadFileInput path Field required [type=missing, input_value={'file': 'meeting.txt'}, input_type=dict]
Expected input for 'read_file':
${SCHEMA_HINT}`;

  const STORY = [
    { t: "The setup", sub: "one agent, one rooted tool, one bus", eyebrow: "before the run",
      intro: "A SimpleAgent with the read_file tool rooted at ./notes, a fresh event bus, and two subscribers: one prints every tool outcome, the other keeps the validation failures for a report. Then the user asks a question that needs the file.",
      code: { who: "you", lang: "py", text: `from fairlib import (
    AgentEventBus, ReadFileTool, SimpleAgent, ToolCallPostEvent,
    ToolExecutor, ToolInputValidationError, ToolRegistry,
)

bus = AgentEventBus()
bad_inputs: list[ToolCallPostEvent] = []

def on_post(e: ToolCallPostEvent) -> None:
    print(f"step {e.step}: {e.tool_name} ok={e.succeeded}")
    if isinstance(e.error, ToolInputValidationError):
        bad_inputs.append(e)

bus.subscribe(ToolCallPostEvent, on_post)

registry = ToolRegistry()
registry.register_tool(ReadFileTool(root="./notes"))
agent = SimpleAgent(llm, planner, ToolExecutor(registry), memory,
                    max_steps=10, events=bus)

answer = await agent.arun("Summarize the action items in meeting.txt")` },
      events: [] },
    { t: "Step 0: the model plans", sub: "and gets the input shape wrong", eyebrow: "step 0",
      intro: "The planner asks the model for its next action. The catalog it saw described read_file's fields, but a small model guesses a field name anyway. The planner parses the JSON fine (no PlannerParseError, the shape is valid) and hands the action to the executor.",
      code: { who: "model", lang: "json", text: `{"thought": "I should read the meeting notes first.",
 "actions": [
   {"tool_name": "read_file",
    "tool_input": {"file": "meeting.txt"}}
 ]}` },
      note: "The planner's job is to extract an action, not to validate it. Validation belongs to the executor, which owns the schema.",
      events: [
        { n: "AgentStepEvent", f: "step=0  max_steps=10  history_length=1" },
        { n: "ToolBatchScheduledEvent", f: "batch_size=1  groups=(ScheduledGroup(side_effect=read_only, parallel=True, tool_names=('read_file',)),)  step=0" },
        { n: "ToolCallPreEvent", f: "step=0  tool_name='read_file'  tool_input={'file': 'meeting.txt'}  call_index=0" },
      ] },
    { t: "The executor validates", sub: "ReadFileInput says no, before the tool runs", eyebrow: "step 0, inside ToolExecutor",
      intro: "The executor normalizes the input and calls ReadFileInput.model_validate. Pydantic rejects it: path is required and file is unknown. The executor raises ToolInputValidationError with kind=validation, retryable=False, and a schema_hint rendered from the same schema the catalog came from. The tool never ran.",
      code: { who: "fairlib", lang: "py", text: `# fairlib/modules/action/executor.py, the last lines of _validate_input
except (ValidationError, ValueError, TypeError) as exc:
    # Carry the schema's field spec so the agent loop can coach the
    # model with the same shape the catalog showed up front.
    raise ToolInputValidationError(
        f"Input for tool '{tool.name}' did not match its schema "
        f"{schema.__name__}: {exception_text(exc)}",
        tool_name=tool.name,
        raw_output=str(tool_input),
        schema_hint=render_schema_hint(schema),
    ) from exc` },
      note: "Inside the agent loop this typed error does not reach your await: the batch path captures it into the call's result so the other calls in the batch still complete, and the loop turns it into an observation.",
      events: [] },
    { t: "The observation is rendered", sub: "one owner of the text the model sees", eyebrow: "step 0, ToolCallPostEvent",
      intro: "render_observation() on the error produces the observation: the failure line, then the expected input block with an example call. That exact string is stored in memory as the tool result and carried on ToolCallPostEvent.observation, with the typed error on .error. No ToolCallRetryEvent fires: validation is not retryable, so even max_tool_retries=3 would not re-dispatch it. The consecutive-error guard counts one failure.",
      code: { who: "fairlib", lang: "txt", text: BAD_OBS },
      events: [
        { n: "ToolCallPostEvent", err: true, f: "step=0  tool_name='read_file'  succeeded=False  error=ToolInputValidationError(kind=validation, retryable=False)  observation=<the text above>" },
      ],
      stdout: `step 0: read_file ok=False` },
    { t: "Step 1: the model corrects itself", sub: "the hint did its job", eyebrow: "step 1",
      intro: "The loop appends the observation to memory and starts the next step. The model now sees the field listing and the example call in its own history and re-plans with the right shape. The executor validates the new input, it passes, and the tool runs inside its root jail.",
      code: { who: "model", lang: "json", text: `{"thought": "The tool needs a 'path' field, not 'file'.",
 "actions": [
   {"tool_name": "read_file",
    "tool_input": {"path": "meeting.txt"}}
 ]}` },
      events: [
        { n: "AgentStepEvent", f: "step=1  max_steps=10  history_length=3" },
        { n: "ToolBatchScheduledEvent", f: "batch_size=1  groups=(... read_only ...)  step=1" },
        { n: "ToolCallPreEvent", f: "step=1  tool_name='read_file'  tool_input={'path': 'meeting.txt'}  call_index=0" },
        { n: "ToolCallPostEvent", f: "step=1  tool_name='read_file'  succeeded=True  error=None  observation='meeting.txt (12 lines, 1-12 of 12, 641 bytes)\\n1: Action items ...'" },
      ],
      stdout: `step 0: read_file ok=False
step 1: read_file ok=True` },
    { t: "Step 2: the final answer", sub: "and what your subscriber collected", eyebrow: "step 2",
      intro: "With the file content in memory the model returns a FinalAnswer. arun() returns the text. The bad_inputs list holds one ToolCallPostEvent whose error is the ToolInputValidationError, which is everything a report needs: the tool, the input the model tried, the schema hint, and the step. Nothing had to be parsed out of a log line.",
      code: { who: "you", lang: "py", text: `print(answer)
# Three action items: ...

for e in bad_inputs:
    err = e.error                          # ToolInputValidationError
    print(e.step, err.tool_name, err.kind, err.retryable)
    print("model sent:", e.tool_input)
    print("schema hint:", err.schema_hint.splitlines()[0])
# 0 read_file validation False
# model sent: {'file': 'meeting.txt'}
# schema hint:     path (string, required): File path relative to the tool's root directory.` },
      events: [
        { n: "AgentStepEvent", f: "step=2  max_steps=10  history_length=5" },
      ],
      stdout: `step 0: read_file ok=False
step 1: read_file ok=True` },
    { t: "Alternate ending: it never learns", sub: "the consecutive-error guard trips", eyebrow: "if the model keeps sending {\"file\": ...}", alt: true,
      intro: "Suppose the model repeats the same wrong input. Each step produces the same failed ToolCallPostEvent. On the third consecutive failure the loop emits LoopGuardTrippedEvent with guard_type=CONSECUTIVE_ERROR (threshold 3 by default). The guard detects; it does not stop the loop. A second guard, REPEAT_SIGNATURE, also trips because the tool name and input are identical three times running.",
      code: { who: "you", lang: "py", text: `# a subscriber that wants to act on the guard, not just log it
from fairlib import GuardType, LoopGuardTrippedEvent

def on_guard(e: LoopGuardTrippedEvent) -> None:
    if e.guard_type is GuardType.CONSECUTIVE_ERROR:
        log.warning("model is stuck on a tool failure: %d in a row at step %d",
                    e.count, e.step)

bus.subscribe(LoopGuardTrippedEvent, on_guard)` },
      events: [
        { n: "ToolCallPostEvent", err: true, f: "step=1  succeeded=False  error=ToolInputValidationError(...)" },
        { n: "ToolCallPostEvent", err: true, f: "step=2  succeeded=False  error=ToolInputValidationError(...)" },
        { n: "LoopGuardTrippedEvent", f: "guard_type=consecutive_error  count=3  threshold=3  step=2" },
        { n: "LoopGuardTrippedEvent", f: "guard_type=repeat_signature  count=3  threshold=3  step=2" },
      ],
      stdout: `step 0: read_file ok=False
step 1: read_file ok=False
step 2: read_file ok=False` },
    { t: "Alternate ending: the hard stop", sub: "MaxStepsExceeded carries the whole trace", eyebrow: "step 10", alt: true,
      intro: "The loop runs to max_steps=10 without a FinalAnswer and raises MaxStepsExceeded to your await. It carries the partial history, so the run is reproducible from the exception alone: ten identical observations, each ending with the schema hint the model ignored. Your bad_inputs list has ten entries. That is the report: not \"the agent failed\", but \"this model cannot act on a schema hint for this tool\".",
      code: { who: "you", lang: "py", text: `from fairlib import MaxStepsExceeded

try:
    answer = await agent.arun("Summarize the action items in meeting.txt")
except MaxStepsExceeded as e:
    tools_tried = {ev.error.tool_name for ev in bad_inputs}
    print(f"stopped at {e.max_steps} steps; "
          f"{len(bad_inputs)} schema rejections on {sorted(tools_tried)}")
    print(f"history has {len(e.partial_history)} messages")
    last = bad_inputs[-1]
    print("last input the model sent:", last.tool_input)
# stopped at 10 steps; 10 schema rejections on ['read_file']
# history has 21 messages
# last input the model sent: {'file': 'meeting.txt'}` },
      events: [
        { n: "AgentStepEvent", f: "step=9  max_steps=10  history_length=19" },
        { n: "ToolCallPostEvent", err: true, f: "step=9  succeeded=False  error=ToolInputValidationError(...)" },
        { n: "MaxStepsExceeded", err: true, raised: true, f: "max_steps=10  partial_history=[21 messages]   (raised, not emitted)" },
      ],
      stdout: `step 0: read_file ok=False
...
step 9: read_file ok=False` },
  ];

  /* ------------------------------------------------------------------ */
  /* Helpers                                                              */
  /* ------------------------------------------------------------------ */

  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/[<]/g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  const KW = "class|def|return|raise|from|import|if|elif|else|try|except|finally|for|in|not|and|or|is|None|True|False|async|await|with|as|pass|lambda|yield|self|cls|del|global|nonlocal|while|break|continue|assert";
  const PY_RE = new RegExp(
    '("""[\\s\\S]*?"""|\'\'\'[\\s\\S]*?\'\'\')' +
    '|(#[^\\n]*)' +
    '|("(?:\\\\.|[^"\\\\\\n])*"|\'(?:\\\\.|[^\'\\\\\\n])*\')' +
    '|(@[\\w.]+)' +
    '|\\b(def|class)(\\s+)([A-Za-z_]\\w*)' +
    '|\\b(' + KW + ')\\b' +
    '|\\b(\\d+(?:\\.\\d+)?)\\b' +
    '|\\b([A-Z][A-Za-z0-9_]*)\\b',
    "g");

  function hlPy(src) {
    let out = "", last = 0, m;
    PY_RE.lastIndex = 0;
    while ((m = PY_RE.exec(src))) {
      out += esc(src.slice(last, m.index));
      if (m[1]) out += '<span class="s">' + esc(m[1]) + "</span>";
      else if (m[2]) out += '<span class="c">' + esc(m[2]) + "</span>";
      else if (m[3]) out += '<span class="s">' + esc(m[3]) + "</span>";
      else if (m[4]) out += '<span class="d">' + esc(m[4]) + "</span>";
      else if (m[5]) out += '<span class="k">' + m[5] + "</span>" + m[6] + '<span class="' + (m[5] === "class" ? "cl" : "fn") + '">' + esc(m[7]) + "</span>";
      else if (m[8]) out += '<span class="k">' + m[8] + "</span>";
      else if (m[9]) out += '<span class="n">' + m[9] + "</span>";
      else if (m[10]) out += '<span class="cl">' + esc(m[10]) + "</span>";
      last = PY_RE.lastIndex;
    }
    return out + esc(src.slice(last));
  }
  function hlJson(src) {
    return esc(src).replace(/(&quot;[^&]*?&quot;)(\s*:)?/g, (all, s, colon) => colon ? '<span class="fn">' + s + "</span>" + colon : '<span class="s">' + s + "</span>")
      .replace(/\b(true|false|null)\b/g, '<span class="k">$1</span>').replace(/\b(\d+)\b/g, '<span class="n">$1</span>');
  }
  function withLines(html) {
    return html.split("\n").map((l, i) => '<span class="ln">' + (i + 1) + "</span>" + l).join("\n");
  }
  function copyBtn(id) { return '<button type="button" class="copy" data-copy="' + id + '">Copy</button>'; }
  const COPY_SOURCES = {};
  function wireCopy(root) {
    $$("button.copy", root).forEach((b) => b.addEventListener("click", () => {
      const text = COPY_SOURCES[b.dataset.copy];
      if (navigator.clipboard && text != null) navigator.clipboard.writeText(text).then(() => { b.textContent = "Copied"; setTimeout(() => { b.textContent = "Copy"; }, 1400); });
    }));
  }

  const isDark = () => {
    const t = document.documentElement.getAttribute("data-theme");
    if (t) return t === "dark";
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  };
  const gcolor = (g) => isDark() ? GROUPS[g].dark : GROUPS[g].color;

  const errByName = {};
  DATA.errors.forEach((c) => { errByName[c.name] = c; });
  const evtByName = {};
  DATA.events.forEach((c) => { evtByName[c.name] = c; });
  const groupOf = (name) => (NOTES[name] && NOTES[name].g) || "infra";

  function linkName(name) {
    if (errByName[name]) return '<a href="#errors/' + name + '" class="xref">' + esc(name) + "</a>";
    if (evtByName[name]) return '<a href="#events/' + name + '" class="xref">' + esc(name) + "</a>";
    return esc(name);
  }
  function autolink(text) {
    const names = Object.keys(errByName).concat(Object.keys(evtByName)).sort((a, b) => b.length - a.length);
    let html = esc(text);
    names.forEach((n) => { html = html.replace(new RegExp("\\b" + n + "\\b", "g"), linkName(n)); });
    return html;
  }
  function refLinks(refs) {
    return refs.map((n) => (errByName[n] ? '<a href="#errors/' + n + '">' : evtByName[n] ? '<a href="#events/' + n + '">' : "<a>") + esc(n) + "</a>").join("");
  }

  /* ------------------------------------------------------------------ */
  /* Top bar                                                              */
  /* ------------------------------------------------------------------ */

  $("#verchip").innerHTML = "<b>v" + esc(DATA.version) + "</b>";
  $("#heroEyebrow").textContent = "fairlib " + DATA.version;

  const themeBtn = $("#themeBtn");
  function applyTheme(t) {
    if (t) document.documentElement.setAttribute("data-theme", t); else document.documentElement.removeAttribute("data-theme");
    themeBtn.setAttribute("aria-pressed", String(isDark()));
    try { if (t) localStorage.setItem("fairlib-tax-theme", t); else localStorage.removeItem("fairlib-tax-theme"); } catch (e) { /* storage unavailable */ }
    renderLegend(); renderTree(); renderDetail(currentError);
  }
  let storedTheme = null;
  try { storedTheme = localStorage.getItem("fairlib-tax-theme"); } catch (e) { /* storage unavailable */ }
  if (storedTheme) document.documentElement.setAttribute("data-theme", storedTheme);
  themeBtn.addEventListener("click", () => applyTheme(isDark() ? "light" : "dark"));

  /* ------------------------------------------------------------------ */
  /* Overview                                                             */
  /* ------------------------------------------------------------------ */

  $("#stats").innerHTML =
    '<div class="stat"><b>' + DATA.errors.length + "</b><span>error classes</span></div>" +
    '<div class="stat"><b>' + DATA.events.length + "</b><span>event types</span></div>" +
    '<div class="stat"><b>' + TOOLS.length + "</b><span>built-in tools</span></div>" +
    '<div class="stat"><b>' + (FEATURES.length - 1) + "</b><span>agent features</span></div>";
  /* ------------------------------------------------------------------ */
  /* Errors: why, tree, detail                                            */
  /* ------------------------------------------------------------------ */

  $("#errWhySnippet").innerHTML = hlPy(`from fairlib import DegradedResponse, MaxStepsExceeded

question = "Summarize the action items in meeting.txt"
try:
    answer = await agent.arun(question)
except MaxStepsExceeded as e:
    # the loop ran out of steps: the model kept
    # calling tools and never answered
    last = e.partial_history[-1].content
    answer = f"I could not finish in {e.max_steps} steps. Last seen: {last}"
except DegradedResponse as e:
    # the model call itself failed; e says
    # whether trying again can help
    if e.retryable:
        await asyncio.sleep(e.retry_after or 2.0)
        answer = await agent.arun(question)
    else:
        raise`);

  let currentError = "FairlibError";

  function children(name) { return DATA.errors.filter((c) => c.bases[0] === name); }
  function nodeHtml(c) {
    const g = groupOf(c.name);
    const kids = children(c.name);
    let html = '<div><button class="tnode' + (c.name === currentError ? " on" : "") + '" data-name="' + esc(c.name) + '" style="--g:' + gcolor(g) + '" title="' + esc(c.summary) + '">' +
      '<span class="gdot"></span><span class="nm">' + esc(c.name) + "</span></button>";
    if (kids.length) html += '<div class="tkids">' + kids.map(nodeHtml).join("") + "</div>";
    return html + "</div>";
  }
  function renderLegend() {
    const used = ["model", "loop", "callback", "tool", "registry", "infra"];
    $("#legend").innerHTML = used.map((g) => '<span class="lg" style="--g:' + gcolor(g) + '"><i></i>' + GROUPS[g].label + "</span>").join("");
  }
  function renderTree() {
    const tree = $("#tree");
    let html = nodeHtml(errByName.FairlibError);
    const outside = DATA.errors.filter((c) => c.name !== "FairlibError" && !errByName[c.bases[0]]);
    if (outside.length) html += '<div class="outside"><div class="eyebrow">not a FairlibError, but you will meet it</div>' + outside.map(nodeHtml).join("") + "</div>";
    tree.innerHTML = html;
    $$(".tnode", tree).forEach((b) => b.addEventListener("click", () => selectError(b.dataset.name, true)));
  }
  function selectError(name, push) {
    if (!errByName[name]) return;
    currentError = name;
    $$(".tnode").forEach((b) => b.classList.toggle("on", b.dataset.name === name));
    renderDetail(name);
    if (push) {
      history.replaceState(null, "", "#errors/" + name);
      // The previous card may have been scrolled through; land on the top of
      // the new one instead of wherever the shorter or taller card leaves the page.
      const detail = $("#detail");
      if (detail.getBoundingClientRect().top < 90) detail.scrollIntoView({ block: "start" });
    }
  }

  function chain(c) {
    const out = [c.name];
    let b = c.bases[0];
    while (b && errByName[b]) { out.unshift(b); b = errByName[b].bases[0]; }
    if (b) out.unshift(b);
    return out;
  }
  function kindTable(c, enumObj) {
    const gloss = KIND_GLOSS[c.name] || {};
    const rows = enumObj.members.map((m) => {
      let policy = "";
      if (c.policy && c.policy[m.name]) {
        const [r, s] = c.policy[m.name];
        policy = "<td>" + (r ? '<span class="pol yes">yes</span>' : '<span class="pol no">no</span>') + "</td><td>" + (s ? '<span class="pol cmp">yes</span>' : '<span class="pol no">no</span>') + "</td>";
      } else if (c.retryable_kinds) {
        policy = "<td>" + (c.retryable_kinds.includes(m.name) ? '<span class="pol yes">yes</span>' : '<span class="pol no">no</span>') + "</td>";
      }
      const meaning = m.comment || gloss[m.value] || "";
      return '<tr><td class="mono">' + esc(m.value) + "</td><td>" + esc(meaning) + "</td>" + policy + "</tr>";
    }).join("");
    const head = c.policy && Object.keys(c.policy).length ? "<th>kind</th><th>meaning</th><th>retryable</th><th>should_compress</th>" : c.retryable_kinds ? "<th>kind</th><th>meaning</th><th>retryable</th>" : "<th>kind</th><th>meaning</th>";
    return '<div class="tblwrap"><table><thead><tr>' + head + "</tr></thead><tbody>" + rows + "</tbody></table></div>";
  }
  function renderDetail(name) {
    const c = errByName[name];
    if (!c) return;
    const note = NOTES[name] || {};
    const g = groupOf(name);
    const ch = chain(c);
    let html = '<div class="detail-head">';
    html += '<div class="crumbs">' + ch.map((n, i) => (i < ch.length - 1 ? (errByName[n] ? '<a href="#errors/' + n + '">' + esc(n) + "</a>" : "<span>" + esc(n) + "</span>") + ' <span aria-hidden="true">&rsaquo;</span>' : '<span class="cur">' + esc(n) + "</span>")).join(" ") + "</div>";
    html += "<h3>" + esc(c.name) + "</h3>";
    html += '<div class="chips"><span class="chip" style="color:' + gcolor(g) + '">' + GROUPS[g].label + "</span>" +
      (c.init ? '<span class="chip">' + c.attributes.length + " documented field" + (c.attributes.length === 1 ? "" : "s") + "</span>" : '<span class="chip">message only</span>') +
      (c.enums.length ? '<span class="chip">' + c.enums[0].members.length + " kinds</span>" : "") + "</div>";
    html += '<p class="summary">' + autolink(c.summary) + "</p>";
    html += '<div class="sig" style="align-self:flex-start">' + hlPy(c.top_level ? "from fairlib import " + c.name : "from " + c.module + " import " + c.name) + "</div>";
    html += "</div>";
    html += '<div class="detail-body">';
    if (note.when) {
      html += '<div class="block"><h4>Reach for it when</h4><div class="when">' + autolink(note.when).split("\n").map((p) => "<p>" + p + "</p>").join("") + "</div>" +
        (note.see ? '<div class="pairs"><span class="eyebrow">pairs with</span>' + note.see.map((n) => '<a href="#events/' + n + '">' + esc(n) + "</a>").join("") + "</div>" : "") + "</div>";
    }
    if (c.attributes.length) {
      html += '<div class="block"><h4>Fields</h4><div class="tblwrap"><table><thead><tr><th>attribute</th><th>meaning</th></tr></thead><tbody>' +
        c.attributes.map((a) => '<tr><td class="mono">' + esc(a.name) + "</td><td>" + autolink(a.doc) + "</td></tr>").join("") + "</tbody></table></div></div>";
    }
    c.enums.forEach((e) => {
      html += '<div class="block"><h4>' + esc(e.name) + "</h4>" + (e.doc ? '<p class="when" style="font-size:.95rem">' + esc(e.doc.split("\n\n")[0].replace(/\n/g, " ")) + "</p>" : "") + kindTable(c, e) + "</div>";
    });
    if (c.init) html += '<div class="block"><h4>Constructor</h4><div class="sig">' + esc(c.name) + esc(c.init) + "</div></div>";
    if (c.methods.length) {
      html += '<div class="block"><h4>Methods</h4><div class="methods">' + c.methods.map((m) => '<div class="method"><span class="mk">' + m.kind + '</span><span class="mn">' + esc(m.name) + '</span><span class="md">' + autolink(m.doc) + '</span><span class="ms">' + esc(m.signature) + "</span></div>").join("") + "</div></div>";
    }
    if (ERROR_EXAMPLES[name]) {
      COPY_SOURCES["err-" + name] = ERROR_EXAMPLES[name];
      html += '<div class="block"><button type="button" class="disclose" id="catchToggle" aria-expanded="true"><span class="chev"></span>Example: catching ' + esc(name) + '</button><div class="codewrap" id="catchBody"><div class="cbar"><span>python</span><span class="grow"></span>' + copyBtn("err-" + name) + "</div><pre>" + hlPy(ERROR_EXAMPLES[name]) + "</pre></div></div>";
    }
    const lines = c.source.split("\n").length;
    const long = lines > 24;
    html += '<div class="block"><h4>Definition</h4><div class="codewrap' + (long ? " clamp" : "") + '" id="defwrap"><div class="cbar"><span>' + esc(c.module.replace(/\./g, "/")) + ".py</span><span>lines " + c.lineno + "-" + c.end_lineno + '</span><span class="grow"></span>' + (long ? '<button type="button" id="expandDef">Show all ' + lines + " lines</button>" : "") + '</div><pre>' + withLines(hlPy(c.source)) + "</pre></div></div>";
    html += "</div>";
    $("#detail").innerHTML = html;
    wireCopy($("#detail"));
    const ct = $("#catchToggle");
    if (ct) ct.addEventListener("click", () => { const open = ct.getAttribute("aria-expanded") !== "true"; ct.setAttribute("aria-expanded", String(open)); $("#catchBody").hidden = !open; });
    const wrap = $("#defwrap");
    const ex = $("#expandDef");
    if (ex) ex.addEventListener("click", () => { const clamped = wrap.classList.toggle("clamp"); ex.textContent = clamped ? "Show all " + lines + " lines" : "Collapse"; });
  }

  function renderPolicy() {
    const d = errByName.DegradedResponse, t = errByName.ToolInvocationError;
    $("#policyModel").innerHTML = kindTable(d, d.enums[0]);
    $("#policyTool").innerHTML = kindTable(t, t.enums[0]);
    COPY_SOURCES.policyModel = `from fairlib import DegradedResponse

try:
    answer = await agent.arun(question)
except DegradedResponse as e:
    if e.retryable:                      # rate_limit, timeout, connection, server_error
        await asyncio.sleep(e.retry_after or 2.0)
        answer = await agent.arun(question)
    elif e.should_compress:              # context_length, resource_exhausted
        raise RuntimeError("history too large for this model; use SummarizingMemory") from e
    else:                                # auth, quota, bad_request, malformed_response, circuit_open, unknown
        raise`;
    $("#policyModelCode").innerHTML = hlPy(COPY_SOURCES.policyModel);
    COPY_SOURCES.policyTool = `from fairlib import ToolCallPostEvent, ToolCallRetryEvent

agent = SimpleAgent(..., max_tool_retries=2)      # fairlib re-dispatches retryable kinds itself

def on_post(e: ToolCallPostEvent) -> None:
    if not e.succeeded and not e.error.retryable:
        # validation, egress_denied, tool_not_found, unknown: the model reads
        # e.observation and has to change what it does next
        print(f"{e.tool_name}: {e.error.kind}")

agent.events.subscribe(ToolCallPostEvent, on_post)
agent.events.subscribe(ToolCallRetryEvent, lambda e: print(f"retrying {e.tool_name}, attempt {e.retry_attempt}"))`;
    $("#policyToolCode").innerHTML = hlPy(COPY_SOURCES.policyTool);
    wireCopy($("#errors-policy"));
  }

  /* ------------------------------------------------------------------ */
  /* Events                                                               */
  /* ------------------------------------------------------------------ */

  $("#evtWhySnippet").innerHTML = hlPy(`from fairlib import AgentEventBus, LoopGuardTrippedEvent, ToolCallPostEvent

bus = AgentEventBus()

def on_tool_done(e: ToolCallPostEvent) -> None:
    # the exact text the model saw, and the
    # typed error when the call failed
    if not e.succeeded:
        print(f"step {e.step}: {e.tool_name} failed: {e.error.kind}")
        print(e.observation[:80])

def on_guard(e: LoopGuardTrippedEvent) -> None:
    # the agent looks stuck; you know before
    # max_steps ends the run
    print(f"{e.guard_type.value} at step {e.step}: {e.count} in a row")

bus.subscribe(ToolCallPostEvent, on_tool_done)
bus.subscribe(LoopGuardTrippedEvent, on_guard)

# one bus, bound into every component
agent = SimpleAgent(llm, planner, executor, memory, events=bus)
answer = await agent.arun("Summarize the action items in meeting.txt")`);

  function fieldChips(c) { return c.fields.map((f) => "<span>" + esc(f.name) + "</span>").join(""); }
  function evtCard(name) {
    const c = evtByName[name];
    if (!c) return "";
    const summary = c.summary.replace(/\s+/g, " ");
    const meaning = {};
    c.attributes.forEach((a) => { meaning[a.name] = a.doc; });
    const rest = c.doc.includes("\n\n") ? c.doc.split("\n\n").slice(1).filter((p) => !p.trim().startsWith("Attributes:")).join("\n\n").trim() : "";
    return '<div class="evt" id="evt-' + esc(name) + '"><button type="button" aria-expanded="false"><span class="en">' + esc(name) + '</span><span class="es">' + esc(summary) + '</span><span class="ef">' + fieldChips(c) + "</span></button>" +
      '<div class="ebody"><div class="imp">' + hlPy(c.top_level ? "from fairlib import " + c.name : "from " + c.module + " import " + c.name) + "</div>" + (EVENT_NOTES[name] ? "<p>" + autolink(EVENT_NOTES[name]) + "</p>" : "") +
      '<div class="tblwrap"><table><thead><tr><th>field</th><th>type</th><th>meaning</th></tr></thead><tbody>' +
      c.fields.map((f) => '<tr><td class="mono">' + esc(f.name) + '</td><td class="mono" style="color:var(--dim)">' + esc(f.type) + (f.default != null ? " = " + esc(f.default) : "") + "</td><td>" + (meaning[f.name] ? autolink(meaning[f.name]) : '<span style="color:var(--dim)">' + (f.default != null ? "optional" : "required") + "</span>") + "</td></tr>").join("") +
      "</tbody></table></div>" +
      (rest ? '<div class="when" style="font-size:.92rem">' + rest.split("\n\n").map((para) => "<p>" + autolink(para.replace(/\s*\n\s*/g, " ")) + "</p>").join("") + "</div>" : "") +
      (EVENT_EXAMPLES[name] ? '<button type="button" class="disclose" aria-expanded="false" data-example="' + esc(name) + '"><span class="chev"></span>Show an example</button><div class="codewrap" hidden><div class="cbar"><span>python</span><span class="grow"></span>' + copyBtn("evt-" + name) + "</div><pre>" + hlPy(EVENT_EXAMPLES[name]) + "</pre></div>" : "") +
      "</div></div>";
  }
  function renderEvents() {
    const listed = new Set();
    let html = EVENT_GROUPS.map((g) => {
      g.names.forEach((n) => listed.add(n));
      return '<div class="evt-group"><h3>' + esc(g.title) + "</h3>" + (g.intro ? '<p class="gintro">' + autolink(g.intro) + "</p>" : "") + '<div class="evt-cards">' + g.names.map(evtCard).join("") + "</div></div>";
    }).join("");
    const extra = DATA.events.filter((c) => !listed.has(c.name));
    if (extra.length) html += '<div class="evt-group"><h3>Other events</h3><div class="evt-cards">' + extra.map((c) => evtCard(c.name)).join("") + "</div></div>";
    $("#evtGroups").innerHTML = html;
    $$(".evt > button").forEach((b) => b.addEventListener("click", () => { const open = b.parentElement.classList.toggle("open"); b.setAttribute("aria-expanded", String(open)); }));
    Object.keys(EVENT_EXAMPLES).forEach((n) => { COPY_SOURCES["evt-" + n] = EVENT_EXAMPLES[n]; });
    $$(".evt .disclose").forEach((b) => b.addEventListener("click", () => { const open = b.getAttribute("aria-expanded") !== "true"; b.setAttribute("aria-expanded", String(open)); b.nextElementSibling.hidden = !open; b.lastChild.textContent = open ? "Hide the example" : "Show an example"; }));
    wireCopy($("#evtGroups"));

    const comps = DATA.companions.filter((c) => c.name !== "FairlibEvent");
    let ch = '<div class="sec-head"><h3>Companion types</h3><p>The enums the events carry, and the validator return type. Reference only; nothing here expands.</p></div><div class="complist">';
    comps.forEach((c) => {
      const members = c.enum_members.length ? '<div class="enum-row">' + c.enum_members.map((m) => '<span class="em" title="' + esc(m.comment || "") + '">' + esc(m.value) + "</span>").join("") + "</div>" : "";
      const fields = c.fields.length ? '<div class="enum-row">' + c.fields.map((f) => '<span class="em">' + esc(f.name) + ": " + esc(f.type) + "</span>").join("") + "</div>" : "";
      const extraDoc = c.name === "Verdict" ? "<p>Build with Verdict.approve() or Verdict.reject(feedback); on reject the feedback is fed back to the model on retry, so make it actionable.</p>" : "";
      ch += '<div class="comp"><div class="cn">' + esc(c.name) + '</div><div class="cb"><p>' + esc(c.summary) + "</p>" + extraDoc + members + fields + "</div></div>";
    });
    $("#companions").innerHTML = ch + "</div>";
  }

  /* ------------------------------------------------------------------ */
  /* Tools                                                                */
  /* ------------------------------------------------------------------ */

  let toolFilter = "all";
  function renderTools() {
    $("#contract").innerHTML = CONTRACT.map(([k, v]) => '<div class="cbox"><b><span class="se ' + k.toLowerCase() + '">' + k.toLowerCase() + "</span></b><span>" + esc(v) + "</span></div>").join("");
    const kinds = ["all", "read_only", "external_read", "mutating", "external"];
    $("#toolFilters").innerHTML = kinds.map((k) => '<button type="button" class="fbtn' + (toolFilter === k ? " on" : "") + '" data-k="' + k + '">' + (k === "all" ? "All " + TOOLS.length : k) + "</button>").join("");
    $$("#toolFilters .fbtn").forEach((b) => b.addEventListener("click", () => { toolFilter = b.dataset.k; renderTools(); }));
    const rows = TOOLS.filter((t) => toolFilter === "all" || t.se === toolFilter);
    let html = "<thead><tr><th>tool name</th><th>class</th><th>side_effect</th><th>capability</th><th>notes</th></tr></thead><tbody>";
    rows.forEach((t, i) => {
      html += '<tr class="tool-row" data-i="' + i + '" tabindex="0"><td class="mono">' + esc(t.name) + '</td><td class="mono">' + esc(t.cls) + '</td><td><span class="se ' + t.se + '">' + t.se.replace("_", " ") + '</span></td><td class="mono">' + (t.cap ? esc(t.cap) : '<span style="color:var(--dim)">-</span>') + "</td><td>" + esc(t.note) + "</td></tr>";
      html += '<tr class="tool-detail" hidden><td colspan="5"><div class="td-in"><span class="eyebrow">' + esc(t.cat) + "</span>" + autolink(t.detail) + "</div></td></tr>";
    });
    $("#toolTable").innerHTML = html + "</tbody>";
    $$("#toolTable .tool-row").forEach((r) => {
      const toggle = () => { const d = r.nextElementSibling; d.hidden = !d.hidden; };
      r.addEventListener("click", toggle);
      r.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
    });
  }

  /* ------------------------------------------------------------------ */
  /* Features and recipes share one list + card renderer                  */
  /* ------------------------------------------------------------------ */

  function renderListCard(items, index, listId, cardId, label, hashBase) {
    $("#" + listId).innerHTML = items.map((r, i) => '<button type="button" class="' + (i === index ? "on" : "") + '" data-i="' + i + '">' + esc(r.title) + "</button>").join("");
    const r = items[index];
    const copyId = hashBase + index;
    COPY_SOURCES[copyId] = r.code;
    $("#" + cardId).innerHTML = '<div class="rh"><span class="eyebrow">' + esc(r.eyebrow || (label + " " + (index + 1) + " of " + items.length)) + "</span><h3>" + esc(r.title) + "</h3><p>" + autolink(r.intro) + "</p></div>" +
      '<div class="snippet codewrap"><div class="cbar"><span>' + (r.code.startsWith("#") && r.code.includes("settings.yml") ? "yaml" : "python") + '</span><span class="grow"></span>' + copyBtn(copyId) + "</div><pre>" + hlPy(r.code) + "</pre></div>" +
      '<div class="rn">' + r.note + "</div>" +
      (r.refs.length ? '<div class="refs">' + refLinks(r.refs) + "</div>" : '<div style="height:16px"></div>');
    wireCopy($("#" + cardId));
  }
  let currentRecipe = 0, currentFeature = 0;
  function renderRecipes() {
    renderListCard(RECIPES, currentRecipe, "rlist", "rcard", "recipe", "recipes/");
    $$("#rlist button").forEach((b) => b.addEventListener("click", () => { currentRecipe = +b.dataset.i; renderRecipes(); history.replaceState(null, "", "#recipes/" + currentRecipe); }));
  }
  function renderFeatures() {
    renderListCard(FEATURES, currentFeature, "flist", "fcard", "feature", "enhance/");
    $$("#flist button").forEach((b) => b.addEventListener("click", () => { currentFeature = +b.dataset.i; renderFeatures(); history.replaceState(null, "", "#enhance/" + currentFeature); }));
  }

  /* ------------------------------------------------------------------ */
  /* Walkthrough                                                          */
  /* ------------------------------------------------------------------ */

  let storyStep = 0;
  function renderStory() {
    $("#timeline").innerHTML = STORY.map((s, i) => '<button type="button" class="' + (i === storyStep ? "on" : i < storyStep ? "done" : "") + (s.alt ? " alt" : "") + '" data-i="' + i + '"><span class="num">' + (i + 1) + '</span><span class="tl">' + esc(s.t) + "<small>" + esc(s.sub) + "</small></span></button>").join("");
    $$("#timeline button").forEach((b) => b.addEventListener("click", () => goStep(+b.dataset.i)));
    const s = STORY[storyStep];
    let log = [];
    if (s.alt) log = s.events.map((e) => ({ ...e, fresh: true }));
    else STORY.slice(0, storyStep + 1).forEach((st, i) => { if (!st.alt) st.events.forEach((e) => log.push({ ...e, fresh: i === storyStep })); });
    const codeHtml = s.code.lang === "py" ? hlPy(s.code.text) : s.code.lang === "json" ? hlJson(s.code.text) : esc(s.code.text);
    const whoLabel = { model: "the model", fairlib: "fairlib", you: "your code" }[s.code.who];
    const nav = (suffix) => '<div class="nav"><button type="button" class="prev' + suffix + '"' + (storyStep === 0 ? " disabled" : "") + '>Back</button><span class="cnt">' + (storyStep + 1) + " / " + STORY.length + '</span><button type="button" class="primary next' + suffix + '"' + (storyStep === STORY.length - 1 ? " disabled" : "") + ">" + (storyStep === STORY.length - 1 ? "End" : storyStep === 5 ? "What if it never learns?" : "Next") + "</button></div>";
    let html = '<div class="sh"><div class="sh-row"><div><span class="eyebrow' + (s.alt ? " alt" : "") + '">' + esc(s.eyebrow) + "</span><h3>" + esc(s.t) + "</h3></div>" + nav("") + "</div><p>" + autolink(s.intro) + "</p></div>";
    html += '<div class="sb">';
    html += '<div class="pane"><h4>' + (s.code.lang === "txt" ? "Observation" : s.code.lang === "json" ? "Model output" : "Code") + '<span class="who ' + s.code.who + '">' + whoLabel + "</span></h4><pre>" + codeHtml + "</pre>" + (s.note ? '<p class="note">' + autolink(s.note) + "</p>" : "") + "</div>";
    if (log.length || s.stdout) {
      html += '<div class="pane"><h4>Event log<span class="who fairlib">' + (s.alt ? "this ending" : "so far") + "</span></h4>";
      if (log.length) html += '<div class="evlog">' + log.map((e) => '<div class="evline' + (e.fresh ? " new" : "") + (e.err ? " err" : "") + '"><span class="evn">' + (evtByName[e.n] ? '<a href="#events/' + e.n + '">' + esc(e.n) + "</a>" : errByName[e.n] ? '<a href="#errors/' + e.n + '">' + esc(e.n) + "</a>" : esc(e.n)) + '</span><span class="evf">' + esc(e.f) + "</span></div>").join("") + "</div>";
      else html += '<p class="note">Nothing new is emitted inside the executor itself; the result is reported by the post event on the next step.</p>';
      if (s.stdout) html += '<h4 style="margin-top:10px">stdout<span class="who you">on_post</span></h4><pre>' + esc(s.stdout) + "</pre>";
      html += "</div>";
    }
    html += "</div>";
    html += '<div class="sf">' + nav("") + "</div>";
    $("#stage").innerHTML = html;
    $$("#stage .prev").forEach((b) => b.addEventListener("click", () => goStep(storyStep - 1)));
    $$("#stage .next").forEach((b) => b.addEventListener("click", () => goStep(storyStep + 1)));
  }
  function goStep(i) {
    if (i < 0 || i >= STORY.length) return;
    storyStep = i; renderStory();
    history.replaceState(null, "", "#walkthrough/" + (i + 1));
    $("#stage").scrollIntoView({ block: "start" });
  }

  /* ------------------------------------------------------------------ */
  /* Routing, rail                                                        */
  /* ------------------------------------------------------------------ */

  function route() {
    const h = location.hash.replace(/^#/, "");
    const [sec, arg] = h.split("/");
    if (sec === "errors" && arg && errByName[arg]) { selectError(arg, false); }
    else if (sec === "events" && arg && evtByName[arg]) { const card = $("#evt-" + arg); if (card) { card.classList.add("open"); $("button", card).setAttribute("aria-expanded", "true"); } }
    else if (sec === "recipes" && arg != null && RECIPES[+arg]) { currentRecipe = +arg; renderRecipes(); }
    else if (sec === "enhance" && arg != null && FEATURES[+arg]) { currentFeature = +arg; renderFeatures(); }
    else if (sec === "walkthrough" && arg && STORY[+arg - 1]) { storyStep = +arg - 1; renderStory(); }
    if (sec) {
      const target = arg ? (sec === "events" ? $("#evt-" + arg) : sec === "errors" ? $("#errors") : $("#" + sec)) : $("#" + sec);
      if (target) target.scrollIntoView({ block: "start" });
    }
  }
  window.addEventListener("hashchange", route);
  document.addEventListener("click", (e) => {
    const a = e.target.closest("a[href^='#']");
    if (!a) return;
    const h = a.getAttribute("href").slice(1);
    if (/^(errors|events|recipes|enhance|walkthrough)\//.test(h)) { e.preventDefault(); history.pushState(null, "", "#" + h); route(); }
  });

  const rail = $("#rail");
  const sections = ["overview", "ideas", "errors", "errors-policy", "events", "tools", "enhance", "recipes", "walkthrough"].map((id) => $("#" + id)).filter(Boolean);
  if ("IntersectionObserver" in window) {
    const seen = new Map();
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => seen.set(en.target.id, en.isIntersecting));
      const first = sections.find((s) => seen.get(s.id));
      if (first) $$("a", rail).forEach((a) => a.classList.toggle("on", a.getAttribute("href") === "#" + first.id));
    }, { rootMargin: "-90px 0px -60% 0px" });
    sections.forEach((s) => io.observe(s));
  }

  $("#foot").innerHTML = "<span>fairlib " + esc(DATA.version) + " taxonomy</span>";

  /* ------------------------------------------------------------------ */
  /* Boot                                                                 */
  /* ------------------------------------------------------------------ */

  renderLegend(); renderTree(); renderDetail(currentError); renderPolicy(); renderEvents(); renderTools(); renderFeatures(); renderRecipes(); renderStory();
  applyTheme(storedTheme);
  route();
})();
