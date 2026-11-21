---
hide:
  - toc
---

<!-- guide: ch13 "Installing fairlib and Running the Demos", sections "The Package and Its Demos", "How to Approach the Demos as a Learner", "A Demo Difficulty Ladder", "A Good Learning Order Through the Repository" -->

# Tutorials

Each tutorial reads the demos of one topic folder in `demos/`.
It includes the demo code from the repository, says how to run it, and points at what to look for in the output.
The demos come with a clone of the repository, as [Install](../get-started/install.md#get-the-demos) shows.

The tutorials follow the guide's learning order.
Start with one agent and one tool.
Then add more tools, and study the model layer.
Then build a team of agents.
Then ground answers in documents, check typed answers, and evaluate an agent.
The larger applications and conformance come last.
A folder the guide's order does not name sits beside the topic it extends.

A learner who first understands how one `SimpleAgent` is assembled will recognize the larger demos.
They combine the same parts: a model, a tool registry, a planner and the agent.
The agent builds its executor and runs the loop.

<div class="grid cards" markdown>

-   :material-rocket-launch-outline:{ .lg .middle } __Your first agent__

    ---

    The smallest complete agent: one model, one calculator tool and a chat loop.

    [:octicons-arrow-right-24: Your first agent](first-agent.md)

-   :material-wrench-outline:{ .lg .middle } __Custom tools__

    ---

    Write a tool of your own: its schemas, its catalog entry, its checks and its state.

    [:octicons-arrow-right-24: Custom tools](custom-tools.md)

-   :material-swap-horizontal:{ .lg .middle } __Models and adapters__

    ---

    Talk to a model through `ChatModel`, run one agent on several models, and write an adapter.

    [:octicons-arrow-right-24: Models and adapters](models.md)

-   :material-content-save-outline:{ .lg .middle } __Persistence__

    ---

    Save an agent or a team to a file, recover a session, and run jobs from a queue.

    [:octicons-arrow-right-24: Persistence](persistence.md)

-   :material-head-cog-outline:{ .lg .middle } __The planner__

    ---

    See what each reply format asks of the model, and write a planner of your own.

    [:octicons-arrow-right-24: The planner](planner.md)

-   :material-pulse:{ .lg .middle } __Events and traces__

    ---

    Subscribe to the typed events of a run, and record a run as a trace.

    [:octicons-arrow-right-24: Events and traces](events.md)

-   :material-account-group-outline:{ .lg .middle } __Multi-agent teams__

    ---

    A manager agent delegates subtasks to narrow worker agents.

    [:octicons-arrow-right-24: Multi-agent teams](multi-agent.md)

-   :material-database-outline:{ .lg .middle } __Memory__

    ---

    The session log, compaction, pinned messages and long-term memory.

    [:octicons-arrow-right-24: Memory](memory.md)

-   :material-book-search-outline:{ .lg .middle } __Retrieval (RAG)__

    ---

    Ground an agent's answers in your documents.

    [:octicons-arrow-right-24: Retrieval (RAG)](rag.md)

-   :material-refresh:{ .lg .middle } __Reliability__

    ---

    Validators, retries, verifiers and guards that hold a run to a rule.

    [:octicons-arrow-right-24: Reliability](reliability.md)

-   :material-chart-box-outline:{ .lg .middle } __Evaluation__

    ---

    Evaluate an agent on your own tasks, and compare two versions of it.

    [:octicons-arrow-right-24: Evaluation](evaluation.md)

-   :material-counter:{ .lg .middle } __Usage and cost__

    ---

    Read the token counts of every model call, and hold a run to a budget.

    [:octicons-arrow-right-24: Usage and cost](usage-telemetry.md)

-   :material-shield-check-outline:{ .lg .middle } __Security__

    ---

    Grant an agent only what it needs, screen its input, and check where its tools connect.

    [:octicons-arrow-right-24: Security](security.md)

-   :material-folder-outline:{ .lg .middle } __File tools__

    ---

    An agent searches, edits and runs the files of a project.

    [:octicons-arrow-right-24: File tools](file-tools.md)

-   :material-connection:{ .lg .middle } __MCP__

    ---

    Give an agent the tools of an MCP server, and serve your own tools over MCP.

    [:octicons-arrow-right-24: MCP](mcp.md)

-   :material-clipboard-check-outline:{ .lg .middle } __Autograders__

    ---

    Committees of agents grade essays and code against a rubric.

    [:octicons-arrow-right-24: Autograders](autograders.md)

-   :material-check-decagram-outline:{ .lg .middle } __Conformance__

    ---

    Prove a component you wrote with its conformance suite before an agent uses it.

    [:octicons-arrow-right-24: Conformance](conformance.md)

</div>
