"""Tests for AbstractChatModel.ainvoke_structured default implementation."""

from typing import Any, AsyncIterator, Dict, Iterator, List

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import AdapterError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message


class _Profile(BaseModel):
    name: str
    age: int
    interests: List[str] = Field(default_factory=list)


class _ScriptedLLM(AbstractChatModel):
    def __init__(self, responses: List[str]):
        self._q = list(responses)
        self.call_count = 0

    def invoke(self, messages, **kwargs):
        self.call_count += 1
        return Message(role="assistant", content=self._q.pop(0))

    async def ainvoke(self, messages, **kwargs):
        self.call_count += 1
        return Message(role="assistant", content=self._q.pop(0))

    def stream(self, messages, **kwargs): yield Message(role="assistant", content="")
    async def astream(self, messages, **kwargs):
        yield Message(role="assistant", content="")
    def get_model_capabilities(self) -> Dict[str, Any]: return {}


class TestHappyPath:
    @pytest.mark.asyncio
    async def test_valid_first_try(self):
        llm = _ScriptedLLM(
            ['{"name": "Alice", "age": 30, "interests": ["chess"]}']
        )
        prof = await llm.ainvoke_structured(
            [Message(role="user", content="extract")], _Profile
        )
        assert isinstance(prof, _Profile)
        assert prof.name == "Alice"
        assert prof.interests == ["chess"]
        assert llm.call_count == 1

    @pytest.mark.asyncio
    async def test_latex_escape_repair(self):
        # safe_json_loads in the base impl should repair \( \) LaTeX escapes.
        raw = '{"name": "Carol", "age": 40, "interests": ["\\\\(x^2\\\\)"]}'
        llm = _ScriptedLLM([raw])
        prof = await llm.ainvoke_structured(
            [Message(role="user", content="extract")], _Profile
        )
        assert prof.name == "Carol"
        assert prof.interests  # the LaTeX string made it through validation


class TestRetryPath:
    @pytest.mark.asyncio
    async def test_recovers_after_invalid_first_response(self):
        llm = _ScriptedLLM(
            [
                "This is not JSON at all.",
                '{"name": "Bob", "age": 25}',
            ]
        )
        prof = await llm.ainvoke_structured(
            [Message(role="user", content="extract")],
            _Profile,
            max_retries=1,
        )
        assert prof.name == "Bob"
        assert llm.call_count == 2

    @pytest.mark.asyncio
    async def test_recovers_after_schema_validation_failure(self):
        # First response parses as JSON but misses required 'age'.
        llm = _ScriptedLLM(
            [
                '{"name": "Alice"}',
                '{"name": "Alice", "age": 30}',
            ]
        )
        prof = await llm.ainvoke_structured(
            [Message(role="user", content="extract")],
            _Profile,
            max_retries=1,
        )
        assert prof.age == 30


class TestExhaustion:
    @pytest.mark.asyncio
    async def test_raises_adapter_error_after_max_retries(self):
        llm = _ScriptedLLM(["nope", "still nope"])
        with pytest.raises(AdapterError) as ei:
            await llm.ainvoke_structured(
                [Message(role="user", content="extract")],
                _Profile,
                max_retries=1,
            )
        assert ei.value.raw_output == "still nope"
        assert ei.value.provider == "_ScriptedLLM"
        # Called max_retries + 1 times.
        assert llm.call_count == 2

    @pytest.mark.asyncio
    async def test_raises_adapter_error_on_persistent_schema_mismatch(self):
        llm = _ScriptedLLM(
            [
                '{"wrong": "shape"}',
                '{"still": "wrong"}',
            ]
        )
        with pytest.raises(AdapterError):
            await llm.ainvoke_structured(
                [Message(role="user", content="extract")],
                _Profile,
                max_retries=1,
            )


class TestSyncWrapper:
    def test_invoke_structured_runs_async_path(self):
        llm = _ScriptedLLM(['{"name": "Dave", "age": 33}'])
        prof = llm.invoke_structured(
            [Message(role="user", content="extract")], _Profile
        )
        assert prof.name == "Dave"
