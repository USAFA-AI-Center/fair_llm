# <NOT_REVIEWED>
# tests/github_expressions.py
"""Read the workflows and evaluate the GitHub Actions expressions they use.

The evaluator covers what the workflow files write: context paths, string,
number, boolean and null literals, ==, !=, !, && and || with parentheses,
and the fromJSON, startsWith and format functions. As in GitHub's own
evaluator, && and || return one of their operands, the falsy values are
null, false, 0 and the empty string, and strings compare without case.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"

_TOKEN = re.compile(
    r"\s*(?:(?P<string>'(?:[^']|'')*')|(?P<number>-?\d+(?:\.\d+)?)"
    r"|(?P<op>==|!=|&&|\|\||[!().,])|(?P<name>[A-Za-z_][A-Za-z0-9_-]*))"
)
_TEMPLATE = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)


def workflow(name: str) -> dict:
    """Load one workflow file; the on key is returned under "on"."""
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    if True in data:
        data["on"] = data.pop(True)
    return data


def workflow_names() -> list[str]:
    """The file names of every workflow, sorted."""
    return sorted(path.name for path in WORKFLOWS.glob("*.yml"))


def _tokens(text: str) -> list[tuple[str, str]]:
    """Split an expression into (kind, text) tokens; unreadable text raises."""
    found: list[tuple[str, str]] = []
    position = 0
    text = text.rstrip()
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None or match.end() == position:
            raise ValueError(f"cannot read the expression at {text[position:]!r}")
        kind = match.lastgroup or ""
        found.append((kind, match.group(kind)))
        position = match.end()
    return found


def truthy(value: Any) -> bool:
    """Whether GitHub treats value as true: null, false, 0 and "" are false."""
    return value not in (None, False, 0, "")


def _equal(left: Any, right: Any) -> bool:
    """Compare two values as GitHub does: strings without case."""
    if isinstance(left, str) and isinstance(right, str):
        return left.lower() == right.lower()
    return left == right


class _Parser:
    """A recursive-descent reader of one expression against a context."""

    def __init__(self, text: str, context: Mapping[str, Any]) -> None:
        """Tokenize text and hold the context its names are read from."""
        self.tokens = _tokens(text)
        self.index = 0
        self.context = context

    def peek(self) -> tuple[str, str]:
        """The next token, or an empty pair at the end."""
        return self.tokens[self.index] if self.index < len(self.tokens) else ("", "")

    def take(self, value: str | None = None) -> tuple[str, str]:
        """Consume the next token, which must be value when one is given."""
        token = self.peek()
        if value is not None and token[1] != value:
            raise ValueError(f"expected {value!r}, found {token[1]!r}")
        self.index += 1
        return token

    def parse(self) -> Any:
        """Read the whole expression; tokens left over raise."""
        value = self.either()
        if self.index != len(self.tokens):
            raise ValueError(f"unread tokens: {self.tokens[self.index :]}")
        return value

    def either(self) -> Any:
        """Read an || chain, which returns the first truthy operand or the last."""
        value = self.both()
        while self.peek()[1] == "||":
            self.take()
            other = self.both()
            value = value if truthy(value) else other
        return value

    def both(self) -> Any:
        """Read an && chain, which returns the first falsy operand or the last."""
        value = self.compare()
        while self.peek()[1] == "&&":
            self.take()
            other = self.compare()
            value = other if truthy(value) else value
        return value

    def compare(self) -> Any:
        """Read one == or != comparison, or a lone operand."""
        value = self.unary()
        if self.peek()[1] in ("==", "!="):
            operator = self.take()[1]
            other = self.unary()
            equal = _equal(value, other)
            return equal if operator == "==" else not equal
        return value

    def unary(self) -> Any:
        """Read a ! negation, or a primary value."""
        if self.peek()[1] == "!":
            self.take()
            return not truthy(self.unary())
        return self.primary()

    def primary(self) -> Any:
        """Read a literal, a parenthesized expression, a call or a context path."""
        kind, text = self.take()
        if kind == "string":
            return text[1:-1].replace("''", "'")
        if kind == "number":
            return float(text) if "." in text else int(text)
        if text == "(":
            value = self.either()
            self.take(")")
            return value
        if kind != "name":
            raise ValueError(f"unexpected {text!r}")
        if text in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[text]
        if self.peek()[1] == "(":
            return self.call(text)
        value: Any = self.context.get(text)
        while self.peek()[1] == ".":
            self.take()
            key = self.take()[1]
            value = value.get(key) if isinstance(value, Mapping) else None
        return value

    def call(self, function: str) -> Any:
        """Read the arguments of fromJSON, startsWith or format and apply it."""
        self.take("(")
        arguments = []
        while self.peek()[1] != ")":
            arguments.append(self.either())
            if self.peek()[1] == ",":
                self.take()
        self.take(")")
        if function == "fromJSON":
            return json.loads(arguments[0])
        if function == "startsWith":
            return str(arguments[0]).lower().startswith(str(arguments[1]).lower())
        if function == "format":
            return re.sub(
                r"\{(\d+)\}",
                lambda match: render_value(arguments[1 + int(match.group(1))]),
                arguments[0],
            )
        raise ValueError(f"unknown function {function}")


def evaluate(text: str, context: Mapping[str, Any]) -> Any:
    """Evaluate a value that is either one ${{ }} expression or plain text."""
    if not isinstance(text, str):
        return text
    whole = re.fullmatch(r"\s*\$\{\{(.*)\}\}\s*", text, re.DOTALL)
    if whole is not None and "${{" not in whole.group(1):
        return _Parser(whole.group(1), context).parse()
    return render(text, context)


def render_value(value: Any) -> str:
    """The text GitHub substitutes for a value: null is empty, booleans lowercase."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def render(template: str, context: Mapping[str, Any]) -> str:
    """Substitute every ${{ }} in template, as GitHub does in a string."""
    return _TEMPLATE.sub(
        lambda match: render_value(_Parser(match.group(1), context).parse()),
        template,
    )


def github_context(
    event: str,
    ref: str,
    *,
    workflow_name: str = "Tests",
    sha: str = "a" * 40,
    pull_request: int | None = None,
) -> dict[str, Any]:
    """A github context for one event of the kind the workflows run on."""
    ref_type = "tag" if ref.startswith("refs/tags/") else "branch"
    payload: dict[str, Any] = {}
    if pull_request is not None:
        payload["pull_request"] = {"number": pull_request, "base": {"sha": "b" * 40}}
    return {
        "github": {
            "event_name": event,
            "ref": ref,
            "ref_type": ref_type,
            "ref_name": ref.rsplit("/", 1)[-1],
            "sha": sha,
            "workflow": workflow_name,
            "event": payload,
        }
    }
