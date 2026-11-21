---
hide:
  - toc
---

<!-- guide: ch05 "Core Framework Modules (A Deep Dive)", sections "The Architectural Heart: core/interfaces/", "The Developer's Toolkit: the fairlib Import Surface and the Demos", "A Practical Navigation Habit" -->

# API reference

These pages list every name that `fairlib` exports.
Each page is built from the source docstrings when the site builds.
Every name imports from the top level, as `from fairlib import SimpleAgent`.

The Interfaces page holds the contracts.
To extend fairlib, implement a contract and pass your component to the class or seam that takes it.
The other pages hold the concrete classes, value types, events and errors, grouped by topic.

<div class="grid cards" markdown>

-   :material-puzzle-outline:{ .lg .middle } __Interfaces__

    ---

    The contracts you implement to extend fairlib, such as AbstractTool, AbstractPlanner and AbstractModelAdapter.

    [:octicons-arrow-right-24: Interfaces](interfaces.md)

-   :material-robot-outline:{ .lg .middle } __Agents and planner__

    ---

    SimpleAgent, ReActPlanner, the worker tools for teams, agent config files and lifecycle hooks.

    [:octicons-arrow-right-24: Agents and planner](agents.md)

-   :material-text-box-edit-outline:{ .lg .middle } __Prompts__

    ---

    PromptBuilder and the prompt items it renders.

    [:octicons-arrow-right-24: Prompts](prompts.md)

-   :material-wrench-outline:{ .lg .middle } __Tools and MCP__

    ---

    The built-in tools, ToolRegistry, ToolExecutor, and the MCP tool source and server.

    [:octicons-arrow-right-24: Tools and MCP](tools.md)

-   :material-swap-horizontal:{ .lg .middle } __Models__

    ---

    ChatModel, the provider adapters, ModelManager and the records of a model request.

    [:octicons-arrow-right-24: Models](models.md)

-   :material-cash-multiple:{ .lg .middle } __Usage and cost__

    ---

    Cost budgets, cost rates and the file cost ledger.

    [:octicons-arrow-right-24: Usage and cost](usage.md)

-   :material-database-outline:{ .lg .middle } __Memory and retrieval__

    ---

    Compactors, the embedder, vector stores, retrievers, long-term memory and citation checks.

    [:octicons-arrow-right-24: Memory and retrieval](memory.md)

-   :material-history:{ .lg .middle } __Sessions__

    ---

    SessionLog, its records, and the file and SQLite session stores.

    [:octicons-arrow-right-24: Sessions](sessions.md)

-   :material-pulse:{ .lg .middle } __Events and traces__

    ---

    AgentEventBus, the typed events and the run trace.

    [:octicons-arrow-right-24: Events and traces](events.md)

-   :material-alert-circle-outline:{ .lg .middle } __Errors__

    ---

    FairlibError and the typed errors under it, plus MissingExtraError (an ImportError) and the GrantKind enum.

    [:octicons-arrow-right-24: Errors](errors.md)

-   :material-shield-check-outline:{ .lg .middle } __Security__

    ---

    SecurityManager, LocalWorkspace, authorization decisions, grants and sandbox bounds.

    [:octicons-arrow-right-24: Security](security.md)

-   :material-account-group-outline:{ .lg .middle } __Orchestration and communication__

    ---

    The work queue, the job runner and its file job store, and the in-memory communicator.

    [:octicons-arrow-right-24: Orchestration and communication](orchestration.md)

-   :material-message-text-outline:{ .lg .middle } __Messages and types__

    ---

    Message and its blocks, the planner's Action and FinalAnswer, and the shared value types.

    [:octicons-arrow-right-24: Messages and types](types.md)

-   :material-cog-outline:{ .lg .middle } __Configuration__

    ---

    The settings object, its loaders and the AppSettings schema.

    [:octicons-arrow-right-24: Configuration](configuration.md)

-   :material-check-decagram-outline:{ .lg .middle } __Conformance__

    ---

    check_conformance and the case for each contract's suite.

    [:octicons-arrow-right-24: Conformance](conformance.md)

-   :material-clipboard-check-outline:{ .lg .middle } __Evaluation__

    ---

    Run an agent on its tasks and write the report.

    [:octicons-arrow-right-24: Evaluation](evaluation.md)

-   :material-toolbox-outline:{ .lg .middle } __Utilities__

    ---

    Document processing, chunking, the response pool, strict JSON data and atomic text writes.

    [:octicons-arrow-right-24: Utilities](utilities.md)

</div>
