# action/tools/rag/intent_prompt_tool.py
from typing import Optional
import json
from action.tools.base import AbstractTool
from fairlib.utils.rag_prompts import RAGPromptBuilder

INTENT_LABELS = ("analysis", "summary", "comparison", "citation", "chart", "general")

def _pick_builder(intent: Optional[str]):
    i = (intent or "general").lower()
    if i == "analysis":
        return RAGPromptBuilder.create_analysis_prompt_builder()
    if i == "summary":
        return RAGPromptBuilder.create_summary_prompt_builder()
    if i in {"comparison", "compare"}:
        return RAGPromptBuilder.create_comparison_prompt_builder()
    if i == "citation":
        return RAGPromptBuilder.create_citation_prompt_builder()
    if i in {"chart", "visualize", "visualization"}:
        return RAGPromptBuilder.create_chart_prompt_builder()
    return RAGPromptBuilder.create_general_prompt_builder()

def _messages_to_prompt(messages) -> str:
    """Flatten a list of chat messages into a single prompt string."""
    parts = []
    for m in messages:
        role = getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else "system")
        content = getattr(m, "content", None) or (m.get("content") if isinstance(m, dict) else "")
        parts.append(f"{role.upper()}: {content}")
    return "\n".join(parts)

def _defer_context_to_kb_observation(prompt_str: str) -> str:
    """
    Replace any literal <CONTEXT> tokens with instructions that bind to the
    KnowledgeBaseQueryTool's Observation format:
      - It prefixes with 'Observation:'
      - If present, the useful block comes after 'The following information was found:'
    """
    guidance = (
        "**CONTEXT (to use at generation time):**\n"
        "- Use the most recent Observation produced by the tool named 'course_knowledge_query'.\n"
        "- Ignore the leading token 'Observation:'.\n"
        "- If the Observation contains the line 'The following information was found:', "
        "treat everything AFTER that line as the sole context.\n"
        "- If the Observation says 'No relevant information was found' or starts with 'Error:', "
        "state the limitation and answer narrowly; do not fabricate details.\n"
    )
    # Common builder pattern is to include a 'Context:' section with <CONTEXT>
    return prompt_str.replace("<CONTEXT>", guidance)

class IntentAndPromptTool(AbstractTool):
    """
    Tool: detect_intent
    - LLM classifies intent
    - Builds an intent-specific RAG prompt (from rag_prompts.py)
    - Rewrites the prompt to defer context to the next 'course_knowledge_query' Observation
    Returns a single string block the agent must follow.
    """

    name = "detect_intent"
    description = (
        "Detects the user's intent and returns an augmented RAG prompt string. "
        "Input may be a plain query string or JSON: {\"query\": \"...\"}."
    )

    def __init__(self, chat_model):
        self.chat_model = chat_model  # your OpenAI adapter or equivalent

    def _classify_intent(self, query: str) -> str:
        sys = (
            "You are an intent classifier. Given a user query, return ONLY one of: "
            "analysis | summary | comparison | citation | chart | general. No extra words."
        )
        msgs = [{"role": "system", "content": sys}, {"role": "user", "content": query}]
        out = self.chat_model.invoke(msgs)
        text = (getattr(out, "content", None) or "").strip().lower()
        for label in INTENT_LABELS:
            if label in text:
                return label
        return "general"

    def use(self, tool_input: str) -> str:
        # Accept plain string or JSON {"query": "..."}
        try:
            if tool_input.strip().startswith("{"):
                query = json.loads(tool_input).get("query", tool_input)
            else:
                query = tool_input
        except Exception:
            query = tool_input

        intent = self._classify_intent(query)
        builder = _pick_builder(intent)

        # Build a messages list with a placeholder <CONTEXT> that we'll replace with KB guidance.
        messages = builder.build_message_list(
            history=[],
            user_input=query,
            context="<CONTEXT>",  # DEFERRED: will be satisfied by the KB tool's Observation
        )
        prompt_str = _messages_to_prompt(messages)
        prompt_str = _defer_context_to_kb_observation(prompt_str)

        # Wrap for easy downstream parsing / visibility
        return f"[INTENT:{intent}]\nRAG_PROMPT_START\n{prompt_str}\nRAG_PROMPT_END"
