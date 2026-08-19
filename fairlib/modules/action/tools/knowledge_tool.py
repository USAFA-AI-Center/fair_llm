# fairlib.modules.action/tools/knowledge_tool.py
"""
Knowledge base query tool (RAG).

This module provides a specialized tool that allows an agent to perform
Retrieval-Augmented Generation (RAG) queries against a pre-built knowledge
base (vector store).

KnowledgeBaseQueryTool takes a natural language query (for example, a claim
from a student's essay) and uses a retriever to find the most semantically
similar text chunks from the course materials. It then formats these findings
into a clear Observation for the calling agent to use in its reasoning process.

This tool is the key component that enables the FactChecker agent.
"""
import logging
import unicodedata

from pydantic import BaseModel, Field

from fairlib import AbstractRetriever, AbstractTool
from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import SideEffect, TextResult, ToolOutput
from fairlib.core.text_hygiene import collapse_untrusted_text, strip_invisible_text
from fairlib.core.types import Document

# Configure a logger for this specific module
logger = logging.getLogger(__name__)

# Source labels ride inside a single observation line; anything longer
# than this is a pathological filename, not a citation.
_MAX_SOURCE_LABEL_CHARS = 200


# The bare token the genuine tool banner opens with. Any spelling of it
# in retrieved content is rewritten to the quoted form below.
_BANNER_WORD = "source"
_BANNER_QUOTED = "[source (quoted):"

# U+2800 BRAILLE PATTERN BLANK: an empty glyph that is category So, so it
# is not stripped as invisible yet can be planted inside the banner word to
# forge a citation. Named as a constant so the source stays ASCII.
_BRAILLE_BLANK = chr(0x2800)


def _fold_char(ch: str) -> str:
    """NFKC-fold one character to lower case for banner matching.

    Folding catches compatibility look-alikes (fullwidth 's', etc.) that a
    literal match would miss. A fold that is not a single character (a rare
    ligature) is treated as a non-match rather than guessed at.
    """
    folded = unicodedata.normalize("NFKC", ch).lower()
    return folded if len(folded) == 1 else "\x00"


def _folds_to(ch: str, target: str) -> bool:
    """Return whether ch is target or an NFKC compatibility look-alike of it.

    target is a single ASCII delimiter ("[" or ":") that has no case fold, so
    an ASCII character folds only to itself and takes the cheap path; only a
    non-ASCII character (a fullwidth bracket or colon, for example) pays the
    NFKC normalization. The delimiters must fold the same way the letters of
    the banner word do, or a fullwidth bracket or colon would slip a forged
    banner past the scan.
    """
    if ch == target:
        return True
    if ch.isascii():
        return False
    # Only a punctuation character can be a compatibility look-alike of an
    # ASCII bracket or colon, so letters and marks - the bulk of a non-
    # English corpus - skip the NFKC normalize they would otherwise pay on
    # every character of every retrieved chunk. A confusable that is not
    # compatibility-equivalent would not fold to target anyway.
    if not unicodedata.category(ch).startswith("P"):
        return False
    return _fold_char(ch) == target


def _is_banner_noise(ch: str) -> bool:
    """Whether ch is a zero-width or blank-glyph character tolerated between
    the letters of the banner word.

    Combining marks (category M) are zero-width by definition. U+2800
    BRAILLE PATTERN BLANK renders as an empty glyph but is category So, so
    it survives strip_invisible_text and would otherwise let a forged banner
    ("[s<U+2800>ource:") dodge the scan the same way a planted combining
    mark would. Whitespace is handled separately at the token boundaries.
    """
    return ch == _BRAILLE_BLANK or unicodedata.category(ch).startswith("M")


def _match_banner_open(text: str, start: int) -> int:
    """If a source-banner opener begins at text[start] == '[', return the
    index just past its closing colon; otherwise return -1.

    Tolerates combining marks and blank-glyph noise (see _is_banner_noise)
    interspersed anywhere in the token, so a zero-width mark or a Braille
    blank planted inside the word cannot dodge the match, and folds
    compatibility homoglyphs. This is why the match runs as a scan rather
    than a literal regex: a plain "[source:" regex is defeated by a single
    combining grapheme joiner between two letters. Confusables that are not
    compatibility-equivalent (for example Cyrillic look-alikes) are out of
    scope here; they need a confusables table, not this scan.
    """
    i = start + 1
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    for want in _BANNER_WORD:
        while i < n and _is_banner_noise(text[i]):
            i += 1
        if i >= n or _fold_char(text[i]) != want:
            return -1
        i += 1
    while i < n and _is_banner_noise(text[i]):
        i += 1
    while i < n and text[i].isspace():
        i += 1
    if i < n and _folds_to(text[i], ":"):
        return i + 1
    return -1


def _neutralize_forged_banners(text: str) -> str:
    """Rewrite in-text source banners so retrieved content cannot forge
    provenance. Only the tool writes a bare "[source:" banner; a chunk
    whose body carries one (however it got there) has it visibly marked
    as quoted text, so a fabricated chunk can never render identical to
    a genuinely labeled one. Runs strip_invisible_text first to keep
    zero-width and bidi characters in retrieved content out of the
    prompt, then rewrites every banner opener the scan recognizes.
    Combining marks elsewhere in the body are left intact, so legitimate
    accented or joined scripts survive. No length cap here on purpose:
    retrieved chunks are bounded by the chunking strategy at ingestion,
    which is the implicit bound for this scan. A retriever that starts
    returning unchunked whole documents must add its own cap first."""
    cleaned = strip_invisible_text(text)
    # Fast path only when there is no bracket to open a banner. An ASCII "["
    # is the common opener; a non-ASCII string might carry a fullwidth
    # bracket, so fall through to the scan rather than trust an ASCII check.
    if "[" not in cleaned and cleaned.isascii():
        return cleaned
    out: list[str] = []
    i = 0
    n = len(cleaned)
    while i < n:
        if _folds_to(cleaned[i], "["):
            end = _match_banner_open(cleaned, i)
            if end != -1:
                out.append(_BANNER_QUOTED)
                i = end
                continue
        out.append(cleaned[i])
        i += 1
    return "".join(out)


class KnowledgeQueryInput(BaseModel):
    """The claim or topic to look up in the knowledge base."""
    query: str = Field(description="A natural language query or claim to verify against course materials.")


class KnowledgeBaseQueryTool(AbstractTool):
    """
    A tool that allows an agent to query a RAG knowledge base to find
    relevant context or verify claims.
    """
    # The name the agent will use to call this tool.
    name = "course_knowledge_query"
    # The description helps the agent's planner understand when to use this tool.
    description = "Queries course materials to verify claims or find information relevant to a topic."
    input_schema = KnowledgeQueryInput
    output_schema = TextResult
    # Retrieval reads from the vector store and mutates nothing.
    side_effect = SideEffect.READ_ONLY

    def __init__(self, retriever: AbstractRetriever, top_k: int = 2):
        """
        Initializes the tool with a retriever instance. The retriever is the
        component that directly communicates with the vector store.

        Args:
            retriever: Any object implementing the AbstractRetriever interface.

            top_k: The number of results from the vector store to return.
        """
        self.retriever = retriever
        self.top_k = top_k
    
    async def acall(self, tool_input: KnowledgeQueryInput) -> ToolOutput:
        """
        Executes the RAG query against the knowledge base.

        Args:
            tool_input: The query carrying the natural language claim to verify.

        Returns:
            A TextResult containing the retrieved information, or a message
            indicating that no relevant information was found.

        Raises:
            ToolInvocationError: when the retriever fails.
        """
        query = tool_input.query
        logger.info(f"Querying knowledge base for: '{query}'")
        try:
            results = self.retriever.retrieve(query=query, top_k=self.top_k)
        except Exception as e:
            logger.error(f"RAG retrieval error: {e}", exc_info=True)
            raise ToolInvocationError(
                "Could not query the knowledge base due to an internal error.",
                tool_name=self.name,
                raw_output=str(e),
            ) from e

        if not results:
            return TextResult(
                result="Observation: No relevant information was found in the knowledge base for this query."
            )

        # Normalize results to strings for consistent formatting. A chunk
        # that knows where it came from says so: retrieval without the
        # source label makes any citation the model produces unverifiable.
        normalized_chunks = []
        for item in results:
            if isinstance(item, str):
                normalized_chunks.append(_neutralize_forged_banners(item))
            elif isinstance(item, Document):
                source = (item.metadata or {}).get("source")
                content = _neutralize_forged_banners(item.page_content or "")
                # The label comes from ingested filenames - untrusted
                # input on its way into a prompt. Collapsed to one
                # bounded, visible line; a single-line filename can
                # still read as text, so the label is framed as data,
                # never trusted as an instruction. Cleaning runs BEFORE
                # the emptiness check so a whitespace-only or
                # invisible-only source never renders an empty banner.
                label = ""
                if source is not None:
                    # Neutralization rewrites each banner token into a
                    # longer quoted form, so the cap is re-applied after
                    # it or the label could exceed the documented bound.
                    # Slicing cannot recreate a bare "[source:" because
                    # the rewrite inserts " (quoted)" before the colon.
                    label = _neutralize_forged_banners(
                        collapse_untrusted_text(source, _MAX_SOURCE_LABEL_CHARS)
                    )[:_MAX_SOURCE_LABEL_CHARS]
                if label:
                    normalized_chunks.append(f"[source: {label}]\n{content}")
                else:
                    normalized_chunks.append(content)
            else:
                normalized_chunks.append(_neutralize_forged_banners(str(item)))

        formatted_results = "\n---\n".join(normalized_chunks)
        return TextResult(result=f"Observation: The following information was found:\n{formatted_results}")
