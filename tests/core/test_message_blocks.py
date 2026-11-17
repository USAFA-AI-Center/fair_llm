# tests/core/test_message_blocks.py
"""Message holds content blocks: the block types, factories, text, derived reads, the wire."""

import ast
import base64
import copy
import dataclasses
import json
import pickle
from pathlib import Path
from types import MappingProxyType

import pytest

import fairlib
from fairlib.core.errors import ConfigurationError
from fairlib.core.message import (
    Block,
    MediaBlock,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
    coalesce_user_turns,
    tool_turn_violation,
)


class _NameRaises(type):
    """A metaclass whose __name__ raises when read."""

    @property
    def __name__(cls):  # pyright: ignore[reportIncompatibleVariableOverride]
        raise RuntimeError("hostile __name__")


class _HostileValue(metaclass=_NameRaises):
    """A value whose type cannot name itself."""


class TestBlocks:
    @pytest.mark.parametrize(
        "block",
        [
            TextBlock("hi"),
            MediaBlock("image/png", b"data"),
            ThinkingBlock("why", "opaque"),
            ToolCallBlock("c1", "calc", {"x": 1}),
            ToolResultBlock("c1", "calc", "42"),
        ],
    )
    def test_a_block_is_frozen(self, block):
        name = dataclasses.fields(block)[0].name
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(block, name, "other")

    @pytest.mark.parametrize("value", [None, 5, b"bytes", ["a"]])
    def test_text_that_is_not_a_str_is_refused(self, value):
        with pytest.raises(ConfigurationError, match="TextBlock text"):
            TextBlock(value)

    def test_a_str_subclass_is_stored_as_its_exact_text(self):
        class Forged(str):
            def __str__(self):
                return "forged"

        block = TextBlock(Forged("real"))
        assert type(block.text) is str
        assert block.text == "real"

    def test_media_holds_any_media_type(self):
        block = MediaBlock("audio/wav", bytearray(b"riff"))  # pyright: ignore[reportArgumentType]
        assert block.media_type == "audio/wav"
        assert block.data == b"riff"
        assert type(block.data) is bytes

    @pytest.mark.parametrize("media_type", ["", None, 5])
    def test_media_without_a_media_type_is_refused(self, media_type):
        with pytest.raises(ConfigurationError, match="media_type"):
            MediaBlock(media_type, b"x")

    @pytest.mark.parametrize("data", ["text", 5, None, [1]])
    def test_media_data_that_is_not_bytes_is_refused(self, data):
        with pytest.raises(ConfigurationError, match="MediaBlock data"):
            MediaBlock("image/png", data)

    def test_media_data_stays_out_of_the_repr(self):
        assert "secret-bytes" not in repr(MediaBlock("image/png", b"secret-bytes"))

    def test_a_thinking_token_stays_out_of_the_repr(self):
        block = ThinkingBlock("why", "opaque-token")
        assert block.token == "opaque-token"
        assert "opaque-token" not in repr(block)

    def test_a_thinking_block_needs_no_token(self):
        assert ThinkingBlock("why").token is None

    @pytest.mark.parametrize("token", [5, b"x", {"a": 1}])
    def test_a_thinking_token_that_is_not_text_is_refused(self, token):
        with pytest.raises(ConfigurationError, match="ThinkingBlock token"):
            ThinkingBlock("why", token)

    def test_tool_call_arguments_are_copied_and_read_only(self):
        arguments = {"values": [1, {"a": 2}]}
        block = ToolCallBlock("c1", "calc", arguments)
        arguments["values"].append(3)
        assert isinstance(block.arguments, MappingProxyType)
        assert block.arguments["values"][0] == 1
        assert len(block.arguments["values"]) == 2
        assert isinstance(block.arguments["values"], tuple)
        assert isinstance(block.arguments["values"][1], MappingProxyType)
        with pytest.raises(TypeError):
            block.arguments["new"] = 1  # pyright: ignore[reportIndexIssue]

    @pytest.mark.parametrize(
        ("arguments", "shown"),
        [
            ({"x": object()}, "is a object"),
            ({"x": float("nan")}, "not finite"),
            ({"x": float("inf")}, "not finite"),
            ({5: "x"}, "not a str"),
        ],
    )
    def test_tool_call_arguments_are_json_data(self, arguments, shown):
        with pytest.raises(ConfigurationError, match=shown):
            ToolCallBlock("c1", "calc", arguments)

    def test_tool_call_arguments_nested_past_the_limit_are_refused(self):
        nested = {}
        for _ in range(300):
            nested = {"a": nested}
        with pytest.raises(ConfigurationError, match="nests deeper"):
            ToolCallBlock("c1", "calc", nested)

    def test_tool_call_arguments_holding_themselves_are_refused(self):
        arguments = {}
        arguments["self"] = arguments
        with pytest.raises(ConfigurationError):
            ToolCallBlock("c1", "calc", arguments)

    def test_a_tool_result_holds_text(self):
        block = ToolResultBlock("c1", "calc", "42")
        assert (block.tool_call_id, block.name, block.content) == ("c1", "calc", "42")

    @pytest.mark.parametrize("content", [None, 5, b"x"])
    def test_a_tool_result_whose_content_is_not_text_is_refused(self, content):
        with pytest.raises(ConfigurationError, match="ToolResultBlock content"):
            ToolResultBlock("c1", "calc", content)

    @pytest.mark.parametrize("field_name", ["tool_call_id", "name"])
    def test_a_tool_result_key_that_is_not_text_is_refused(self, field_name):
        values = {"tool_call_id": "c1", "name": "calc", "content": "42"}
        with pytest.raises(ConfigurationError, match=f"ToolResultBlock {field_name}"):
            ToolResultBlock(**{**values, field_name: 5})

    @pytest.mark.parametrize(
        "block",
        [
            TextBlock("hi"),
            MediaBlock("image/png", b"data"),
            ThinkingBlock("why", "opaque"),
            ToolCallBlock("c1", "calc", {"x": [1, {"y": 2}]}),
            ToolResultBlock("c1", "calc", "42"),
        ],
    )
    def test_a_block_survives_pickle_and_deepcopy(self, block):
        assert pickle.loads(pickle.dumps(block)) == block
        assert copy.deepcopy(block) == block

    def test_the_block_types_are_root_exports(self):
        for name in (
            "Block",
            "TextBlock",
            "MediaBlock",
            "ThinkingBlock",
            "ToolCallBlock",
            "ToolResultBlock",
        ):
            assert name in fairlib.__all__
            assert getattr(fairlib, name) is not None
        assert fairlib.TextBlock is TextBlock
        assert Block is fairlib.Block


class TestFactories:
    @pytest.mark.parametrize(
        ("factory", "role"),
        [
            (Message.user, "user"),
            (Message.system, "system"),
            (Message.assistant, "assistant"),
        ],
    )
    def test_a_first_message_is_one_line(self, factory, role):
        message = factory("What is 45 * 11?")
        assert message.role == role
        assert message.content == (TextBlock("What is 45 * 11?"),)
        assert message.text == "What is 45 * 11?"
        assert message.metadata == {}
        assert message.importance == "normal"

    @pytest.mark.parametrize(
        "factory", [Message.user, Message.system, Message.assistant]
    )
    def test_a_factory_takes_metadata_and_importance(self, factory):
        message = factory("x", metadata={"a": 1}, importance="pinned")
        assert message.metadata == {"a": 1}
        assert message.importance == "pinned"

    def test_an_assistant_reply_takes_usage(self):
        usage = Usage(prompt_tokens=3)
        assert Message.assistant("x", usage=usage).usage is usage

    def test_a_tool_result_is_one_line(self):
        message = Message.tool_result("c1", "42", name="calc", metadata={"a": 1})
        assert message.role == "tool"
        assert message.content == (ToolResultBlock("c1", "calc", "42"),)
        assert message.text == "42"
        assert message.metadata == {"a": 1}

    def test_a_tool_result_takes_no_importance(self):
        with pytest.raises(TypeError):
            Message.tool_result("c1", "42", importance="pinned")  # pyright: ignore[reportCallIssue]

    @pytest.mark.parametrize(
        "factory", [Message.user, Message.system, Message.assistant]
    )
    @pytest.mark.parametrize("value", [None, 5, (TextBlock("x"),)])
    def test_a_factory_refuses_what_is_not_text(self, factory, value):
        with pytest.raises(ConfigurationError, match="TextBlock text"):
            factory(value)


class TestContentRefusal:
    def test_a_plain_string_in_content_is_refused(self):
        with pytest.raises(ConfigurationError, match=r"Message\.user"):
            Message(role="user", content="hello")  # pyright: ignore[reportArgumentType]

    def test_a_str_subclass_in_content_is_refused(self):
        class Forged(str):
            pass

        with pytest.raises(ConfigurationError, match=r"Message\.user"):
            Message(role="user", content=Forged("hello"))  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize("value", [None, 5, {"text": "x"}, b"x"])
    def test_content_that_is_not_a_sequence_of_blocks_is_refused(self, value):
        with pytest.raises(ConfigurationError, match="Message content"):
            Message(role="user", content=value)

    @pytest.mark.parametrize("entry", ["text", 5, None, {"type": "text"}])
    def test_an_entry_that_is_not_a_block_is_refused(self, entry):
        with pytest.raises(ConfigurationError, match="not a block"):
            Message(role="user", content=(TextBlock("x"), entry))

    def test_two_tool_results_in_one_turn_are_refused(self):
        with pytest.raises(ConfigurationError, match="ToolResultBlock"):
            Message(
                role="tool",
                content=(
                    ToolResultBlock("c1", None, "a"),
                    ToolResultBlock("c2", None, "b"),
                ),
            )

    def test_two_tool_results_in_a_stored_turn_are_refused(self):
        result = {"type": "tool_result", "tool_call_id": "c1", "content": "a"}
        with pytest.raises(ConfigurationError, match="ToolResultBlock"):
            Message.from_dict({"role": "tool", "content": [result, result]})

    @pytest.mark.parametrize(
        "build",
        [
            lambda value: MediaBlock("image/png", value),
            lambda value: TextBlock(value),
            lambda value: Message(role="user", content=(value,)),
            lambda value: Message(role="user", content=value),
            lambda value: Message.from_dict({"role": "user", "content": [value]}),
        ],
        ids=["media data", "text", "content entry", "content", "stored entry"],
    )
    def test_a_value_whose_type_name_raises_is_refused_typed(self, build):
        with pytest.raises(ConfigurationError):
            build(_HostileValue())

    def test_a_list_of_blocks_is_stored_as_a_tuple(self):
        blocks = [TextBlock("x")]
        message = Message(role="user", content=blocks)  # pyright: ignore[reportArgumentType]
        blocks.append(TextBlock("y"))
        assert message.content == (TextBlock("x"),)

    def test_the_removed_fields_are_not_constructor_arguments(self):
        for keyword in ("images", "tool_calls", "tool_call_id", "name"):
            with pytest.raises(TypeError):
                Message(role="user", content=(), **{keyword: None})  # pyright: ignore[reportArgumentType]

    def test_the_fields_are_the_contract(self):
        assert [item.name for item in dataclasses.fields(Message)] == [
            "role",
            "content",
            "metadata",
            "importance",
            "usage",
            "provenance",
        ]


class TestText:
    def test_the_text_of_a_message_joins_its_text_blocks(self):
        message = Message(
            role="assistant",
            content=(
                TextBlock("a"),
                ThinkingBlock("not this"),
                MediaBlock("image/png", b"x"),
                TextBlock("b"),
                ToolCallBlock("c1", "calc", {}),
            ),
        )
        assert message.text == "ab"

    def test_the_text_of_a_tool_message_is_the_result(self):
        assert Message.tool_result("c1", "42").text == "42"

    def test_a_message_with_no_text_block_has_empty_text(self):
        assert Message(role="assistant", content=()).text == ""
        call = ToolCallBlock("c1", "calc", {})
        assert Message(role="assistant", content=(call,)).text == ""

    def test_with_text_replaces_the_text_of_a_message(self):
        message = Message(
            role="user",
            content=(TextBlock("a"), MediaBlock("image/png", b"x"), TextBlock("b")),
            metadata={"m": 1},
            importance="pinned",
        )
        changed = message.with_text("new")
        assert changed.content == (TextBlock("new"), MediaBlock("image/png", b"x"))
        assert changed.metadata == {"m": 1}
        assert changed.importance == "pinned"
        assert message.text == "ab"

    def test_with_text_keeps_a_tool_result_a_tool_result(self):
        changed = Message.tool_result("c1", "long", name="calc").with_text("short")
        assert changed.content == (ToolResultBlock("c1", "calc", "short"),)

    def test_with_text_adds_a_text_block_to_a_message_with_none(self):
        call = ToolCallBlock("c1", "calc", {})
        changed = Message(role="assistant", content=(call,)).with_text("t")
        assert changed.content == (TextBlock("t"), call)


class TestTextIsTheOneDerivedProperty:
    def test_text_is_not_a_field(self):
        names = {item.name for item in dataclasses.fields(Message)}
        assert "text" not in names

    def test_text_is_read_only(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(Message.user("x"), "text", "y")


class TestToolTurnRule:
    def _call_turn(self, *ids):
        return Message(
            role="assistant",
            content=tuple(ToolCallBlock(call, "calc", {}) for call in ids),
        )

    def test_a_paired_turn_breaks_no_rule(self):
        turns = [self._call_turn("c1"), Message.tool_result("c1", "r")]
        assert tool_turn_violation(turns) is None

    def test_a_tool_message_with_no_result_block_has_no_id(self):
        found = tool_turn_violation(
            [
                self._call_turn("c1"),
                Message(role="tool", content=(TextBlock("r"),)),
            ]
        )
        assert found is not None
        assert "no tool_call_id" in found

    def test_a_result_that_answers_no_call_is_named(self):
        found = tool_turn_violation(
            [self._call_turn("c1"), Message.tool_result("zz", "r")]
        )
        assert found is not None
        assert "matches no tool_calls entry" in found

    def test_two_calls_sharing_an_id_are_named(self):
        found = tool_turn_violation([self._call_turn("c1", "c1")])
        assert found == "message 0: two tool_calls entries share one id"

    def test_an_empty_call_id_is_named(self):
        found = tool_turn_violation([self._call_turn("")])
        assert found is not None
        assert "no non-empty str id" in found

    def test_arguments_that_are_not_a_mapping_are_named(self):
        turn = Message(role="assistant", content=(ToolCallBlock("c1", "calc", "{}"),))  # pyright: ignore[reportArgumentType]
        found = tool_turn_violation([turn])
        assert found is not None
        assert "arguments are not a mapping" in found


class TestCoalesce:
    def test_a_joined_turn_holds_the_text_and_the_media_of_the_run(self):
        joined = coalesce_user_turns(
            [
                Message(
                    role="user",
                    content=(TextBlock("a"), MediaBlock("image/png", b"one")),
                ),
                Message(
                    role="user",
                    content=(TextBlock("b"), MediaBlock("audio/wav", b"two")),
                ),
            ]
        )
        assert joined == [
            Message(
                role="user",
                content=(
                    TextBlock("a\n\nb"),
                    MediaBlock("image/png", b"one"),
                    MediaBlock("audio/wav", b"two"),
                ),
            )
        ]


class TestCopy:
    def test_a_message_with_every_block_survives_pickle_and_deepcopy(self):
        message = Message(
            role="assistant",
            content=(
                TextBlock("t"),
                MediaBlock("image/png", b"x"),
                ThinkingBlock("why", "tok"),
                ToolCallBlock("c1", "calc", {"a": [1, {"b": 2}]}),
            ),
            metadata={"k": "v"},
        )
        assert pickle.loads(pickle.dumps(message)) == message
        assert copy.deepcopy(message) == message

    def test_replace_builds_a_changed_copy(self):
        message = Message.user("a", metadata={"m": 1})
        changed = dataclasses.replace(message, content=(TextBlock("b"),))
        assert changed.text == "b"
        assert changed.metadata == {"m": 1}


def _every_block() -> Message:
    return Message(
        role="assistant",
        content=(
            TextBlock("t"),
            MediaBlock("image/png", b"\x89PNG"),
            ThinkingBlock("why", "tok"),
            ToolCallBlock("c1", "calc", {"a": [1, {"b": 2.5}], "c": None}),
            ToolResultBlock("c1", "calc", "42"),
        ),
        metadata={"k": "v"},
        importance="pinned",
        usage=Usage(prompt_tokens=3),
    )


class TestWire:
    def test_to_dict_writes_each_block_with_its_type(self):
        data = _every_block().to_dict()
        assert data == {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "t"},
                {
                    "type": "media",
                    "media_type": "image/png",
                    "data": base64.b64encode(b"\x89PNG").decode("ascii"),
                },
                {"type": "thinking", "text": "why", "token": "tok"},
                {
                    "type": "tool_call",
                    "id": "c1",
                    "name": "calc",
                    "arguments": {"a": [1, {"b": 2.5}], "c": None},
                },
                {
                    "type": "tool_result",
                    "tool_call_id": "c1",
                    "name": "calc",
                    "content": "42",
                },
            ],
            "metadata": {"k": "v"},
            "importance": "pinned",
            "usage": Usage(prompt_tokens=3).to_dict(),
            "provenance": None,
        }

    def test_the_wire_is_json_and_round_trips(self):
        message = _every_block()
        text = json.dumps(message.to_dict())
        assert Message.from_dict(json.loads(text)) == message

    def test_to_dict_shares_nothing_with_the_message(self):
        message = Message(
            role="assistant", content=(ToolCallBlock("c1", "calc", {"a": [1]}),)
        )
        data = message.to_dict()
        data["content"][0]["arguments"]["a"].append(2)
        call = message.content[0]
        assert isinstance(call, ToolCallBlock)
        assert call.arguments["a"] == (1,)

    def test_a_string_content_is_refused_at_the_current_shape(self):
        with pytest.raises(ConfigurationError, match="content"):
            Message.from_dict({"role": "user", "content": "hi"})

    @pytest.mark.parametrize("key", ["images", "tool_calls", "tool_call_id", "name"])
    def test_a_retired_key_is_refused_at_the_current_shape(self, key):
        with pytest.raises(ConfigurationError, match=key):
            Message.from_dict({"role": "user", "content": [], key: None})

    @pytest.mark.parametrize(
        ("entry", "shown"),
        [
            ("text", "not an object"),
            ({"text": "x"}, "no type"),
            ({"type": 5}, "no type"),
            ({"type": "video"}, "video"),
            ({"type": "text"}, "text"),
            ({"type": "media", "media_type": "image/png", "data": "!!"}, "base64"),
            ({"type": "media", "media_type": "image/png", "data": 5}, "data"),
            ({"type": "tool_call", "id": "c1", "name": "f"}, "arguments"),
        ],
    )
    def test_a_malformed_block_is_refused_typed(self, entry, shown):
        with pytest.raises(ConfigurationError, match=shown):
            Message.from_dict({"role": "user", "content": [entry]})

    def test_a_missing_content_is_refused(self):
        with pytest.raises(ConfigurationError, match="no content"):
            Message.from_dict({"role": "user"})

    def test_unknown_keys_are_ignored(self):
        data = {"role": "user", "content": [], "future": 1}
        assert Message.from_dict(data).content == ()


def _token_reads(tree: Path) -> list[str]:
    """Every read of a .token attribute under tree, as path:line."""
    found = []
    for path in sorted(tree.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "token":
                found.append(f"{path}:{node.lineno}")
    return found


def test_a_thinking_token_is_read_only_inside_the_model_layer():
    """A tripwire for a literal .token read above the adapters, not a proof.

    The token is opaque, so outside the model layer only Message's own wire
    reads it. A getattr or a dataclass walk would pass this test unseen.
    """
    root = Path(fairlib.__file__).parent
    allowed = {root / "core" / "message.py", root / "modules" / "mal"}
    outside = [
        read
        for read in _token_reads(root)
        if not any(
            Path(read.rsplit(":", 1)[0]).is_relative_to(place) for place in allowed
        )
    ]
    assert outside == []
