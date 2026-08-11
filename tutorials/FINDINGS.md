# Tutorial-series findings against fairlib

Authoring and live-running the 12-tutorial series (every script driven by a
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
   loses pinned messages. Hit live in tutorial 05's memory inspection: the
   money-shot cell printed a history with no [pinned] row while the agent,
   on the async path, still knew the constraint; the tutorial now inspects
   via aget_history. Candidate: make the sync path a thin wrapper over the
   async one, or make it raise rather than return a lossy placeholder - a
   silently pin-less history is worse than no answer.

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

8. RESOLVED (2026-07-31, tutorial comment round). Custom-tool companions
   (TextResult, ToolOutput, StringInput) plus BreakerState,
   CircuitBreakerRegistry, load_agent, and save_agent_config are now
   re-exported from the fairlib top level (locked by
   tests/test_public_api.py); the tutorials no longer deep-import
   anything.

9. WorkerAgentTool defaults to SideEffect.EXTERNAL, so the headline
   concurrency of workers-as-tools is opt-in; forgetting
   side_effect=READ_ONLY silently serializes the fan-out with no error. The
   only tell is the ToolBatchScheduledEvent schedule print.

10. Every planner-rendered system prompt opens its format section as two
    stacked banners: "# --- Output Format ---" immediately followed by the
    mandatory instruction's own "# --- YOUR RESPONSE FORMAT (MANDATORY) ---"
    header, and when an application adds no FormatInstruction of its own the
    outer banner reads as an empty section. The tutorials now always append a
    FormatInstruction, but roughly twenty demos show the bare double banner.
    Candidate: render the planner's mandatory rules under the Output Format
    header without a second banner (or skip the outer header when only
    mandatory content exists). Prompt bytes change for every consumer, so
    this needs its own eval-gated PR, not a drive-by edit.

11. (Folded into finding 4 - same sync get_history pin-dropping defect,
    recorded twice during different tutorial rounds. Number kept so later
    references stay stable.)

12. SimpleReActPlanner's key-value parser mangles a tool name when a small
    model stutters the action block - repeating the "tool_name:" line
    (e.g. "tool_name: list_dir" twice) or starting a second action inline.
    The parser reads the tool_name value greedily to the next recognized
    key, so it captures "list_dir\ntool_name: list_dir" and dispatch fails
    with a confusing "Tool 'list_dir\ntool_name: list_dir' not found." The
    agent recovers (the miss returns as an observation and the next turn
    corrects), so it is cosmetic, but it looks alarming in a notebook.
    Seen live in tutorial 04's multi-step clerk tasking on Qwen2.5-7B,
    roughly 2 runs in 8 even with a one-action-per-turn instruction.
    Candidate: clip the tool_name value at the first newline, and/or
    de-duplicate repeated keys, in the KV parser. Behavior change to the
    parser, so eval-gated, not a drive-by edit. Tutorial 04 mitigates with
    a one-action-per-turn role rule plus quieting the recovered-error log.

## Ingestion / MCP (tutorial 12)

13. RESOLVED (2026-08-11, pre-merge review round). DocumentProcessor's
    PDF path depended on pdfplumber, pdf2image, and pytesseract, none
    declared in any pyproject extra - and when absent, process_file
    returned an EMPTY list with only a log warning. Hit live building
    tutorial 12 in a fresh venv: two real PDFs in, zero chunks out, no
    error - the "degrade quietly" failure the no-silent-fallback rule
    exists to prevent, made worse once DocumentProcessor was promoted
    to the public root. Fixed with the FaissVectorStore pattern: a
    [documents] extra declaring the three packages, and a
    missing_extra_error raise from the PDF path (ImportError now
    propagates out of process_file instead of being swallowed into the
    extraction-error fallback). Python-side only; tesseract and poppler
    system packages still install via the OS, per the README.

14. RESOLVED (2026-08-10, tutorial 12 build). DocumentProcessor and
    create_mcp_enhanced_registry were not importable from the fairlib
    package root - both had to be deep-imported, against the series'
    top-level-import rule (and create_mcp_enhanced_registry is the MCP
    module's own docstring-documented recommended setup path). Promoted in
    fairlib/__init__.py and locked in tests/test_public_api.py.

15. create_mcp_enhanced_registry degrades QUIETLY when an MCP server
    fails to connect: the exception is caught, a warning is logged, and
    the returned registry simply lacks the remote tools - so an agent
    discovers the missing capability mid-conversation, as a tool-not-
    found error the model then reasons around. Tutorial 12 counters by
    counting the mcp_-prefixed tools immediately after assembly and
    printing a loud warning when none arrived. Candidate: a strict flag
    (raise MCPError on any enabled server that fails) or a returned
    connection report the caller can check, so missing capability is a
    construction-time fact instead of a runtime surprise.

16. KnowledgeBaseQueryTool.name is hardcoded to "course_knowledge_query".
    Tutorial 12's domain happens to literally be courses, so the name
    reads perfectly there - but every other consumer (the telescope ops
    library in tutorial 05 included) presents the model a course-flavored
    tool name for a corpus that has nothing to do with courses, and there
    is no constructor override. Candidate: name and description
    constructor parameters defaulting to the current values.

17. RESOLVED (2026-08-10, tutorial 12 build). MCPToolAdapter dropped the
    per-property descriptions from an MCP tool's inputSchema when building
    the Pydantic input model, so the rendered tool catalog showed
    "no description" for every parameter of every MCP tool - the model
    got named, typed parameters with zero guidance about what any of
    them meant. Hit live: the archives server declares descriptions for
    all four search parameters and the agent saw none of them. Fixed by
    carrying the description through to each generated Field; locked by
    test_adapter_input_model_carries_property_descriptions.

18. Small models write key: value text where an MCP tool needs a JSON
    object. SimpleReActPlanner's KV format teaches "tool_input: bare
    text", which fits single-string local tools - but an MCP tool with a
    multi-field object schema rejects that text at validation
    ("Invalid JSON: expected value at line 1"), the call fails, and on
    Qwen2.5-7B the failure observation's example did not reliably steer
    the retry. Worse, a failed lookup invites fabrication: in one run
    the archivist invented plausible course numbers for a question whose
    tool calls had all FAILED - visible only in the event trail. Hit
    live on tutorial 12's first full run (4 of 4 database calls failed).
    Tutorial mitigates with a worked Example showing a JSON tool_input
    for the database tool next to a bare-text one for retrieval.
    Candidate: when a tool's input_schema is a multi-field object and
    the model supplies non-JSON text, coerce simple "key: value" lines
    into a dict before validation - planner behavior change, so
    eval-gated, not a drive-by edit.

## Adapter loading (hardware study, 2026-08-11)

19. HuggingFaceAdapter(quantized=True) transiently allocates the FULL
    unquantized model on the GPU during load before settling at the
    4-bit size. Measured on Qwen2.5-7B: 14.3 GB peak allocated during
    load, 5.9 GB steady state after. The consequence is that 4-bit
    quantization cannot rescue exactly the GPUs it exists for - an
    8 GB laptop card OOMs at load on a model whose quantized steady
    state would fit twice over. Likely cause: the adapter's loading
    path materializes weights at full precision before bitsandbytes
    quantizes, instead of letting bnb quantize module-by-module as it
    loads. Found while measuring the tutorial series' minimum
    hardware (tutorials/HARDWARE.md). Candidate: pass the
    quantization_config so weights quantize on the fly during
    materialization, keeping load peak near steady state.

## Pre-merge review round (2026-08-11)

20. RESOLVED (2026-08-11). KnowledgeBaseQueryTool dropped every chunk's
    source metadata when formatting its observation - page_content only -
    so an agent asked to cite sources could only hallucinate the
    citations, while the chunks carried a ready-made human-readable
    metadata["source"] label the whole time. Found by review of tutorial
    12, whose pinned standing order demands file citations. Fixed: the
    tool now prefixes each retrieved chunk with "[source: ...]" when the
    label exists, so citations trace to real observation text.

21. A consumer that needs both RAG chunks and full text from the same
    file pays the extraction stack twice: process_file and
    read_file_text each run the full extractor path (including per-page
    OCR) with no cache between them, and get_stats double-counts the
    files. Tutorial 12 does exactly this - Step 2 chunks the corpus for
    the vector store, Step 4 re-extracts the same PDFs for deterministic
    course extraction - which doubles the multi-minute OCR cost on a
    laptop. Kept as-is in the tutorial: deriving full text by joining
    chunks would tie correctness to chunk-boundary behavior. Candidate:
    an extraction cache keyed on file content, or a process_file variant
    returning chunks and the joined full text from one pass.

22. Untrusted text reaches prompts as inline interpolation, not as
    delimited data. Two seams hit in review: MCP servers' schema
    descriptions render into the tool catalog (system prompt), and
    retrieval source labels render into tool observations. Both now
    collapse control characters and cap length at the seam (2026-08-11
    security round), which blocks multi-line instruction smuggling but
    is mitigation, not architecture. Candidate: a prompt-renderer
    convention that visibly fences server- and document-derived text as
    data ("untrusted metadata" blocks), so consumers get the delimiting
    for free instead of per-seam sanitizers.

23. LongTermMemory.add_document is per-document only: there is no
    batch path that carries per-document metadata, so a consumer
    ingesting N documents triggers N embed passes and N full index
    persists (FaissVectorStore persists on every add_documents call).
    Tutorial 05 wears this visibly for its six-section manual and now
    points readers at the store-level batch instead. Candidate: a
    LongTermMemory.add_documents(texts_with_metadata) that batches into
    one embed-and-persist.
