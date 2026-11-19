---
hide:
  - toc
---

<!-- guide: ch01 "The FAIR Agentic Framework Explained", section "The Anatomy of a fairlib Agent"; ch05 "Core Framework Modules (A Deep Dive)", section "The Architectural Heart: core/interfaces/" -->

# Concepts

These pages explain how a fairlib agent works, one part at a time.
Each part has one job.
A part you can replace sits behind a contract in `core/interfaces/`.
To extend fairlib, implement a contract and pass your component to the part that takes it.

Start with the agent loop.
It follows one request through the planner, the executor and the session log.

<div class="grid cards" markdown>

-   :material-sync:{ .lg .middle } __The agent loop__

    ---

    Follow one request through the loop: plan, act, observe, repeat.

    [:octicons-arrow-right-24: The agent loop](agent-loop.md)

-   :material-head-cog-outline:{ .lg .middle } __Planner__

    ---

    How the planner reads the model's reply and returns tool calls or a final answer.

    [:octicons-arrow-right-24: Planner](planner.md)

-   :material-text-box-edit-outline:{ .lg .middle } __Prompts__

    ---

    The prompt builder, its sections, the generated tool catalog and context providers.

    [:octicons-arrow-right-24: Prompts](prompts.md)

-   :material-wrench-outline:{ .lg .middle } __Tools__

    ---

    The tool contract, its declarations, the executor's checks and MCP tools.

    [:octicons-arrow-right-24: Tools](tools.md)

-   :material-swap-horizontal:{ .lg .middle } __Models__

    ---

    The Model Abstraction Layer: a `ChatModel` driving one provider's adapter.

    [:octicons-arrow-right-24: Models](models.md)

-   :material-database-outline:{ .lg .middle } __Memory__

    ---

    The session log, compaction, retrieval and long-term memory.

    [:octicons-arrow-right-24: Memory](memory.md)

-   :material-pulse:{ .lg .middle } __Events and errors__

    ---

    The typed events and errors of a run, and how to debug from them.

    [:octicons-arrow-right-24: Events and errors](events.md)

-   :material-shield-check-outline:{ .lg .middle } __Security__

    ---

    The security manager and the checks it adds around tool calls.

    [:octicons-arrow-right-24: Security](security.md)

</div>
