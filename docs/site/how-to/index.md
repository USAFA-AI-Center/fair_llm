---
hide:
  - toc
---

<!-- guide: ch13 "Installing fairlib and Running the Demos", section "The Package and Its Demos"; ch05 "Core Framework Modules (A Deep Dive)", section "The Architectural Heart: core/interfaces/" -->

# How-to guides

Each recipe does one task in a few numbered steps.
It shows the least code the task needs and the result you should see.
A recipe links to the [Concepts](../concepts/index.md) page that explains the idea, and to the demos that run the task against a real model.

The recipes follow the topic folders of `demos/`.
The demos come with a clone of the repository, as [Install](../get-started/install.md#get-the-demos) shows.

## Build an agent

<div class="grid cards" markdown>

-   :material-wrench-outline:{ .lg .middle } __Add a tool__

    ---

    Write a tool class, register it and read the catalog entry the model sees.

    [:octicons-arrow-right-24: Add a tool](add-a-tool.md)

-   :material-swap-horizontal:{ .lg .middle } __Swap a model__

    ---

    Move an agent to another provider by changing one line, or one settings row.

    [:octicons-arrow-right-24: Swap a model](swap-a-model.md)

-   :material-head-cog-outline:{ .lg .middle } __Tune the planner__

    ---

    Fit the planner to a model and a task.

    [:octicons-arrow-right-24: Tune the planner](tune-the-planner.md)

-   :material-connection:{ .lg .middle } __Use MCP tools__

    ---

    Give an agent the tools of an MCP server beside its local tools.

    [:octicons-arrow-right-24: Use MCP tools](use-mcp-tools.md)

-   :material-folder-outline:{ .lg .middle } __Give an agent file access__

    ---

    Let an agent read, search and edit the files under one folder.

    [:octicons-arrow-right-24: Give file access](give-file-access.md)

</div>

## Knowledge and state

<div class="grid cards" markdown>

-   :material-book-search-outline:{ .lg .middle } __Add RAG__

    ---

    Chunk your files, store them and give the agent a search tool over them.

    [:octicons-arrow-right-24: Add RAG](add-rag.md)

-   :material-database-outline:{ .lg .middle } __Manage memory__

    ---

    Keep a long session inside the model's context, and keep facts past it.

    [:octicons-arrow-right-24: Manage memory](manage-memory.md)

-   :material-content-save-outline:{ .lg .middle } __Persist sessions__

    ---

    Keep a conversation on disk, reopen it later and recover a crashed run.

    [:octicons-arrow-right-24: Persist sessions](persist-sessions.md)

</div>

## Watch and control a run

<div class="grid cards" markdown>

-   :material-pulse:{ .lg .middle } __Subscribe to events__

    ---

    React to each step and tool call, and record a whole run as a trace.

    [:octicons-arrow-right-24: Subscribe to events](subscribe-to-events.md)

-   :material-refresh:{ .lg .middle } __Validate and retry__

    ---

    Check answers and actions, and let the agent retry, with no retry loop of your own.

    [:octicons-arrow-right-24: Validate and retry](validate-and-retry.md)

-   :material-counter:{ .lg .middle } __Track usage and cost__

    ---

    Read the tokens of each model call and cap a run's spend.

    [:octicons-arrow-right-24: Track usage and cost](track-usage-and-cost.md)

-   :material-shield-check-outline:{ .lg .middle } __Harden input__

    ---

    Screen tool input, user turns and tool results, and redact before anything is stored.

    [:octicons-arrow-right-24: Harden input](harden-input.md)

</div>

## Teams and proof

<div class="grid cards" markdown>

-   :material-account-group-outline:{ .lg .middle } __Build a team__

    ---

    Wrap worker agents as tools and let a manager delegate to them.

    [:octicons-arrow-right-24: Build a team](build-a-team.md)

-   :material-clipboard-check-outline:{ .lg .middle } __Grade with agents__

    ---

    Grade submissions against a rubric with a committee of agents.

    [:octicons-arrow-right-24: Grade with agents](grade-with-agents.md)

-   :material-chart-box-outline:{ .lg .middle } __Evaluate an agent__

    ---

    Run your agent on your own tasks and compare two versions of it.

    [:octicons-arrow-right-24: Evaluate an agent](evaluate-an-agent.md)

-   :material-check-decagram-outline:{ .lg .middle } __Run conformance__

    ---

    Prove a component you wrote against its contract, with no model.

    [:octicons-arrow-right-24: Run conformance](run-conformance.md)

</div>
