# fairlib/core/text_hygiene.py
"""Hygiene for untrusted text on its way into a prompt.

Text that originates outside the process - MCP server schema
descriptions, ingested filenames, retrieved document metadata - renders
into prompts the model reads every turn. Left raw, such text can smuggle
multi-line instruction blocks, invisible characters (zero-width, bidi
overrides, escape bytes), or unbounded payloads into the prompt and its
logs. Collapsing it to one bounded, visible line keeps it legible as
data; framing it AS data (delimiters, labels) stays with each prompt
renderer.

Lives in core because callers span layers (action tools, the MCP
client); modules may import only core. These are stateless transforms,
so they are module functions, not a class.
"""

import unicodedata

__all__ = ["collapse_untrusted_text"]


def collapse_untrusted_text(text: str, max_chars: int) -> str:
    """Collapse whitespace, strip control and format characters, and cap
    length so untrusted text renders as one bounded, visible line.

    Whitespace runs (including newlines) collapse to single spaces,
    characters in Unicode categories Cc (control) and Cf (format) are
    removed, and output longer than max_chars is truncated with a
    trailing ellipsis. The result can still read as prose - a one-line
    instruction survives - so callers must present it as data, never
    execute it as an instruction.
    """
    collapsed = " ".join(str(text).split())
    cleaned = "".join(
        ch for ch in collapsed if unicodedata.category(ch) not in ("Cc", "Cf")
    )
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3] + "..."
    return cleaned
