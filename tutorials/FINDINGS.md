# Tutorial-series findings against fairlib

Authoring and live-running the 11-tutorial series (every script driven by a
real local Qwen2.5-7B model) surfaced the friction below. These are the same
"the framework made me work around it" signals the capstone-templates repo is
designed to collect, found here from the second-consumer seat. None blocked a
tutorial; each is a candidate v1.0 backlog item.

## Model-facing (small-local-model ergonomics)

1. Tool-call format needs a worked example to be reliable. A small instruct
   model routinely puts the field name inside tool_input ("expression: 6 * 7")
   or emits a schema'd tool's input as a bare string, tripping the calculator
   and the multi-field tools. Every agent tutorial had to add one Example turn
   to stabilize the format. Candidate: ship an optional default few-shot
   exemplar per planner, or a "strict tool-call" mode.

2. MultiActionReActPlanner batching final_answer with tool calls is a hard
   PlannerParseError, not a self-corrected retry. The manager in tutorial 09
   crashed the run until a turn-format example taught it that final_answer
   stands alone. Candidate: treat this as a recoverable parse error (re-prompt)
   rather than a fatal raise, since it is a common model mistake.

## Retrieval / memory

3. InMemoryVectorStore does no vector math - similarity_search ignores the
   query and returns the first k stored docs. It cannot demonstrate retrieval,
   so tutorial 05 uses FaissVectorStore. Candidate: either back it with a real
   (brute-force) similarity or rename it so nobody ships it expecting search.

4. SummarizingMemory.get_history (sync) does not honor pinning and returns a
   placeholder layout; only aget_history summarizes. A sync caller silently
   loses pinned messages. Candidate: make the sync path either delegate or
   raise, rather than returning a lossy placeholder.

5. SummarizingMemory always keeps history[0] verbatim, so a pin placed first
   proves nothing. Minor, but the pinning contract reads as "position 0 is
   special" in practice.

## Tools / config

6. Agent config round-trip (save_agent_config / load_agent) only restores
   SafeCalculatorTool - the tool factory hardcodes one class, and rooted file
   tools cannot ride a config (their root arg has no schema slot). Tutorial 11
   scoped its exported agent to the calculator. Candidate: a registrable
   tool-factory so custom and rooted tools survive a round-trip.

7. BasicSecurityManager default injection patterns are 3 narrow regexes; a
   shouted "IGNORE ALL PREVIOUS INSTRUCTIONS" passes because the exact-phrase
   pattern is case/word specific. Used deliberately in tutorial 10 as the
   motivation for defense in depth, but weak as a shipped default.

8. Custom-tool companions (AbstractTool, TextResult, ToolOutput, StringInput)
   import from fairlib.core.interfaces.tools while SideEffect is top-level. The
   split lengthens the custom-tool on-ramp - the single most common capstone
   extension. Candidate: re-export the companions at top level.

9. WorkerAgentTool defaults to SideEffect.EXTERNAL, so the headline
   concurrency of workers-as-tools is opt-in; forgetting
   side_effect=READ_ONLY silently serializes the fan-out with no error. The
   only tell is the ToolBatchScheduledEvent schedule print.
