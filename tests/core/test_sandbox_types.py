# tests/core/test_sandbox_types.py
"""fairlib.core.sandbox: the public types of the bounded subprocess seam."""

import dataclasses
import functools
import itertools
import math
import operator
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import MagicMock

import pytest

import fairlib.core.config as config_mod
from fairlib.core.config import configure_settings
from fairlib.core.errors import ConfigurationError
from fairlib.core.sandbox import (
    Bound,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    RaisedInChild,
    bounded_entry_point,
    is_bounded_entry_point,
    isolation_satisfies,
    task_bound_refusal,
)

_BASE_SETTINGS = """\
api_keys:
  openai_api_key: test-key
models:
  default:
    provider: openai
    model_name: gpt-4o
default_model: default
"""

_CEILING = (
    _BASE_SETTINGS
    + """\
limits:
  compute:
    cpu_seconds: 8
    memory_bytes: 4294967296
    wall_seconds: 10.5
    output_bytes: 65536
"""
)

_MEMORY_WITHOUT_WALL = (
    _BASE_SETTINGS
    + """\
limits:
  compute:
    memory_bytes: 4294967296
"""
)


@pytest.fixture
def restore_settings() -> Iterator[None]:
    original = config_mod.settings.model_copy(deep=True)
    yield
    for field_name in type(original).model_fields:
        setattr(config_mod.settings, field_name, getattr(original, field_name))


def _configure(tmp_path: Path, text: str) -> None:
    path = tmp_path / "settings.yml"
    path.write_text(text, encoding="utf-8")
    configure_settings(path)


class TestEnums:
    def test_bound_members_and_wire_values(self) -> None:
        assert {member.name: member.value for member in Bound} == {
            "CPU": "cpu",
            "MEMORY": "memory",
            "WALL": "wall",
            "OUTPUT": "output",
            "FILE_SIZE": "file_size",
        }

    def test_isolation_level_members_and_wire_values(self) -> None:
        assert {member.name: member.value for member in IsolationLevel} == {
            "BOUNDED": "bounded",
            "ISOLATED": "isolated",
        }

    def test_isolation_levels_are_unordered(self) -> None:
        with pytest.raises(TypeError):
            operator.lt(IsolationLevel.BOUNDED, IsolationLevel.ISOLATED)  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize(
        ("achieved", "required", "expected"),
        [
            (IsolationLevel.BOUNDED, IsolationLevel.BOUNDED, True),
            (IsolationLevel.ISOLATED, IsolationLevel.ISOLATED, True),
            (IsolationLevel.ISOLATED, IsolationLevel.BOUNDED, True),
            (IsolationLevel.BOUNDED, IsolationLevel.ISOLATED, False),
        ],
    )
    def test_isolation_satisfies(
        self, achieved: IsolationLevel, required: IsolationLevel, expected: bool
    ) -> None:
        assert isolation_satisfies(achieved, required) is expected

    @pytest.mark.parametrize("bad", ["isolated", None, 1, ["isolated"]])
    def test_isolation_satisfies_refuses_a_value_that_is_no_level(
        self, bad: Any
    ) -> None:
        with pytest.raises(ConfigurationError):
            isolation_satisfies(bad, IsolationLevel.BOUNDED)
        with pytest.raises(ConfigurationError):
            isolation_satisfies(IsolationLevel.ISOLATED, bad)


class TestComputeBoundsConstruction:
    def test_defaults_are_unlimited(self) -> None:
        bounds = ComputeBounds()
        assert bounds.cpu_seconds == 0
        assert bounds.memory_bytes == 0
        assert bounds.wall_seconds == 0
        assert bounds.output_bytes == 0
        assert bounds.file_bytes == 0
        assert bounds.max_tasks == 0
        assert bounds.is_unbounded() is True

    def test_is_frozen(self) -> None:
        bounds = ComputeBounds(wall_seconds=1.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            bounds.wall_seconds = 99.0  # pyright: ignore[reportAttributeAccessIssue]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"cpu_seconds": 1.0},
            {"memory_bytes": 1},
            {"wall_seconds": 0.5},
            {"output_bytes": 1},
            {"file_bytes": 1},
            {"max_tasks": 3},
        ],
    )
    def test_any_set_field_is_a_bound(self, kwargs: dict[str, Any]) -> None:
        assert ComputeBounds(**kwargs).is_unbounded() is False

    def test_a_partial_per_call_value_constructs(self) -> None:
        """A memory bound with no wall clock can inherit one from settings."""
        bounds = ComputeBounds(memory_bytes=1024)
        assert bounds.memory_bytes == 1024
        assert bounds.wall_seconds == 0

    def test_whole_seconds_are_kept_as_exact_floats(self) -> None:
        bounds = ComputeBounds(cpu_seconds=8, wall_seconds=10)
        assert type(bounds.cpu_seconds) is float
        assert type(bounds.wall_seconds) is float
        assert bounds == ComputeBounds(cpu_seconds=8.0, wall_seconds=10.0)

    @pytest.mark.parametrize(
        "field",
        [
            "cpu_seconds",
            "memory_bytes",
            "wall_seconds",
            "output_bytes",
            "file_bytes",
            "max_tasks",
        ],
    )
    def test_negative_is_refused(self, field: str) -> None:
        with pytest.raises(ConfigurationError, match=field):
            ComputeBounds(**{field: -1})

    @pytest.mark.parametrize("field", ["cpu_seconds", "wall_seconds"])
    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    def test_nan_and_infinity_are_refused(self, field: str, value: float) -> None:
        with pytest.raises(ConfigurationError, match=field):
            ComputeBounds(**{field: value})  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize(
        "field",
        [
            "cpu_seconds",
            "memory_bytes",
            "wall_seconds",
            "output_bytes",
            "file_bytes",
            "max_tasks",
        ],
    )
    @pytest.mark.parametrize("value", [True, False, "5", None, [5], 5j])
    def test_a_value_that_is_no_number_is_refused(self, field: str, value: Any) -> None:
        with pytest.raises(ConfigurationError, match=field):
            ComputeBounds(**{field: value})

    @pytest.mark.parametrize(
        "field", ["memory_bytes", "output_bytes", "file_bytes", "max_tasks"]
    )
    @pytest.mark.parametrize("value", [1.5, 1024.0, math.inf, 2**80])
    def test_a_byte_count_is_a_machine_word_int(self, field: str, value: Any) -> None:
        with pytest.raises(ConfigurationError, match=field):
            ComputeBounds(**{field: value})

    def test_an_int_too_wide_for_a_float_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="wall_seconds"):
            ComputeBounds(wall_seconds=10**400)

    def test_a_value_past_its_ceiling_is_refused_when_built_in_code(self) -> None:
        """Counts stop at 2**63 - 1 and seconds at 2**31 - 1, as in settings."""
        for field in ("memory_bytes", "output_bytes", "file_bytes", "max_tasks"):
            with pytest.raises(ConfigurationError, match=f"{field}.*at most"):
                ComputeBounds(**{field: 2**63})
            assert getattr(ComputeBounds(**{field: 2**63 - 1}), field) == 2**63 - 1
        for field, past in (("cpu_seconds", 1e19), ("wall_seconds", 1e10)):
            with pytest.raises(ConfigurationError, match=f"{field}.*at most"):
                ComputeBounds(**{field: past})  # pyright: ignore[reportArgumentType]
            with pytest.raises(ConfigurationError, match=field):
                ComputeBounds(**{field: 2**31})
            assert getattr(ComputeBounds(**{field: 2**31 - 1}), field) == 2**31 - 1


_TABLE = [
    # (mine, ceiling, expected): 0 stands for no bound on either side.
    (0, 0, 0),
    (0, 5, 5),
    (5, 0, 5),
    (3, 5, 3),
    (5, 3, 3),
    (5, 5, 5),
]


class TestClampedTo:
    @pytest.mark.parametrize(("mine", "ceiling", "expected"), _TABLE)
    @pytest.mark.parametrize(
        "field",
        [
            "cpu_seconds",
            "memory_bytes",
            "wall_seconds",
            "output_bytes",
            "file_bytes",
            "max_tasks",
        ],
    )
    def test_field_wise_minimum_with_zero_as_no_bound(
        self, field: str, mine: int, ceiling: int, expected: int
    ) -> None:
        clamped = ComputeBounds(**{field: mine}).clamped_to(
            ComputeBounds(**{field: ceiling})
        )
        assert getattr(clamped, field) == expected

    def test_each_field_clamps_on_its_own(self) -> None:
        mine = ComputeBounds(cpu_seconds=2, memory_bytes=0, wall_seconds=60)
        ceiling = ComputeBounds(
            cpu_seconds=8, memory_bytes=1024, wall_seconds=10, output_bytes=0
        )
        assert mine.clamped_to(ceiling) == ComputeBounds(
            cpu_seconds=2, memory_bytes=1024, wall_seconds=10, output_bytes=0
        )

    def test_a_clamp_never_widens(self) -> None:
        ceiling = ComputeBounds(cpu_seconds=8, wall_seconds=10)
        assert ComputeBounds().clamped_to(ceiling) == ceiling
        assert (
            ComputeBounds(cpu_seconds=100, wall_seconds=100).clamped_to(ceiling)
            == ceiling
        )

    def test_commutative_and_associative(self) -> None:
        values = [
            ComputeBounds(),
            ComputeBounds(cpu_seconds=3, wall_seconds=9),
            ComputeBounds(cpu_seconds=5, memory_bytes=100),
            ComputeBounds(memory_bytes=50, wall_seconds=2, output_bytes=7),
        ]
        for a, b in itertools.product(values, repeat=2):
            assert a.clamped_to(b) == b.clamped_to(a)
        for a, b, c in itertools.product(values, repeat=3):
            assert a.clamped_to(b).clamped_to(c) == a.clamped_to(b.clamped_to(c))

    def test_the_result_is_a_new_value(self) -> None:
        mine = ComputeBounds(wall_seconds=60)
        mine.clamped_to(ComputeBounds(wall_seconds=10))
        assert mine.wall_seconds == 60

    @pytest.mark.parametrize("bad", [None, {"wall_seconds": 1}, 5])
    def test_a_ceiling_that_is_no_bounds_value_is_refused(self, bad: Any) -> None:
        with pytest.raises(ConfigurationError):
            ComputeBounds().clamped_to(bad)


class TestRequireEnforceable:
    def test_memory_without_wall_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="wall_seconds"):
            ComputeBounds(memory_bytes=1024).require_enforceable()

    def test_memory_with_wall_is_legal(self) -> None:
        ComputeBounds(memory_bytes=1024, wall_seconds=5).require_enforceable()

    def test_cpu_only_is_legal(self) -> None:
        ComputeBounds(cpu_seconds=5).require_enforceable()

    def test_memory_with_only_a_cpu_bound_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="wall_seconds"):
            ComputeBounds(memory_bytes=1024, cpu_seconds=5).require_enforceable()

    def test_unbounded_is_legal(self) -> None:
        ComputeBounds().require_enforceable()


class TestSettings:
    def test_from_settings_reads_the_shipped_defaults(self) -> None:
        assert ComputeBounds.from_settings() == ComputeBounds()

    def test_from_settings_tracks_configure_settings(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _CEILING)
        assert ComputeBounds.from_settings() == ComputeBounds(
            cpu_seconds=8,
            memory_bytes=4294967296,
            wall_seconds=10.5,
            output_bytes=65536,
        )

    def test_from_settings_refuses_memory_without_wall(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _MEMORY_WITHOUT_WALL)
        with pytest.raises(ConfigurationError, match="wall_seconds"):
            ComputeBounds.from_settings()

    def test_effective_none_reads_settings(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        assert ComputeBounds.effective(None) == ComputeBounds()
        _configure(tmp_path, _CEILING)
        assert ComputeBounds.effective(None) == ComputeBounds.from_settings()
        assert ComputeBounds.effective(None).wall_seconds == 10.5

    def test_an_all_zero_value_does_not_widen_past_the_ceiling(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _CEILING)
        ceiling = ComputeBounds.from_settings()
        assert ComputeBounds.effective(ComputeBounds()) == ceiling

    def test_effective_clamps_a_per_call_value_to_the_ceiling(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _CEILING)
        requested = ComputeBounds(cpu_seconds=2, wall_seconds=600)
        assert ComputeBounds.effective(requested) == ComputeBounds(
            cpu_seconds=2,
            memory_bytes=4294967296,
            wall_seconds=10.5,
            output_bytes=65536,
        )

    def test_effective_with_no_ceiling_is_the_requested_value(self) -> None:
        requested = ComputeBounds(cpu_seconds=2, wall_seconds=6)
        assert ComputeBounds.effective(requested) == requested

    def test_a_partial_value_inherits_the_wall_clock_from_settings(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(
            tmp_path, _BASE_SETTINGS + "limits:\n  compute:\n    wall_seconds: 30\n"
        )
        effective = ComputeBounds.effective(ComputeBounds(memory_bytes=2048))
        assert effective == ComputeBounds(memory_bytes=2048, wall_seconds=30)

    def test_effective_refuses_memory_without_a_wall_clock_anywhere(self) -> None:
        with pytest.raises(ConfigurationError, match="wall_seconds"):
            ComputeBounds.effective(ComputeBounds(memory_bytes=2048))

    @pytest.mark.parametrize("bad", [0, False, "", {}, ()])
    def test_effective_refuses_a_falsy_value_that_is_no_bounds(self, bad: Any) -> None:
        """Only None means no opinion; nothing else falls through to settings."""
        with pytest.raises(ConfigurationError):
            ComputeBounds.effective(bad)


def _result(**overrides: Any) -> BoundedResult:
    fields: dict[str, Any] = {
        "value": None,
        "raised": None,
        "stderr": "",
        "truncated": frozenset(),
        "isolation": IsolationLevel.BOUNDED,
        "exit_status": 0,
        "duration_seconds": 0.25,
    }
    fields.update(overrides)
    return BoundedResult(**fields)


class TestBoundedResult:
    def test_a_run_has_one_output_stream(self) -> None:
        names = {f.name for f in dataclasses.fields(BoundedResult)}
        assert "stderr" in names
        assert "stdout" not in names

    def test_a_completed_run_carries_its_value(self) -> None:
        result = _result(value={"answer": [1, 2.5, "x", None, True]})
        assert result.completed is True
        assert result.value == {"answer": [1, 2.5, "x", None, True]}
        assert result.raised is None

    def test_a_completed_run_may_return_none(self) -> None:
        result = _result(value=None)
        assert result.completed is True
        assert result.value is None

    @pytest.mark.parametrize("value", [0, "", [], {}, False])
    def test_an_empty_value_is_still_a_completed_run(self, value: Any) -> None:
        assert _result(value=value).completed is True

    def test_a_raise_in_the_child_carries_the_exception_and_no_value(self) -> None:
        raised = RaisedInChild(type_name="ZeroDivisionError", text="division by zero")
        result = _result(raised=raised)
        assert result.completed is False
        assert result.raised is raised
        assert result.value is None

    @pytest.mark.parametrize("value", [0, "", [], {}, False, "text", 1])
    def test_a_value_and_a_raise_together_are_refused(self, value: Any) -> None:
        raised = RaisedInChild(type_name="E", text="t")
        with pytest.raises(ConfigurationError):
            _result(value=value, raised=raised)

    def test_raised_must_be_the_typed_record(self) -> None:
        with pytest.raises(ConfigurationError):
            _result(raised="ZeroDivisionError: division by zero")

    def test_is_frozen(self) -> None:
        result = _result(value=1)
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.value = 2  # pyright: ignore[reportAttributeAccessIssue]

    def test_carries_its_stream_truncation_level_status_and_duration(self) -> None:
        result = _result(
            value=1,
            stderr="err",
            truncated=frozenset({"stderr"}),
            exit_status=None,
        )
        assert result.stderr == "err"
        assert result.truncated == frozenset({"stderr"})
        assert result.isolation is IsolationLevel.BOUNDED
        assert result.exit_status is None
        assert result.duration_seconds == 0.25

    def test_raised_in_child_is_frozen(self) -> None:
        raised = RaisedInChild(type_name="E", text="t")
        with pytest.raises(dataclasses.FrozenInstanceError):
            raised.text = "other"  # pyright: ignore[reportAttributeAccessIssue]

    def test_raised_in_child_takes_a_str_pair(self) -> None:
        raised = RaisedInChild(type_name="ZeroDivisionError", text="")
        assert raised.type_name == "ZeroDivisionError"
        assert raised.text == ""

    @pytest.mark.parametrize(
        "fields",
        [
            {"type_name": "E", "text": b"t"},
            {"type_name": 1, "text": "t"},
            {"type_name": None, "text": "t"},
            {"type_name": "E", "text": ["t"]},
        ],
    )
    def test_raised_in_child_refuses_a_field_that_is_not_text(
        self, fields: dict[str, Any]
    ) -> None:
        with pytest.raises(ConfigurationError, match="RaisedInChild"):
            RaisedInChild(**fields)


class _CallableObject:
    def __init__(self) -> None:
        self._inner = lambda: 1

    def __call__(self) -> int:
        return self._inner()


class TestEntryPointRegistry:
    def test_a_plain_function_is_registered_and_returned_unchanged(self) -> None:
        def target(x: int) -> int:
            return x + 1

        assert is_bounded_entry_point(target) is False
        returned = bounded_entry_point(target)
        assert returned is target
        assert is_bounded_entry_point(target) is True
        assert target(1) == 2

    def test_registering_adds_no_attribute(self) -> None:
        def target() -> None:
            return None

        before = dict(vars(target))
        bounded_entry_point(target)
        assert vars(target) == before

    def test_a_wraps_wrapper_of_a_registered_function_is_not_registered(self) -> None:
        @bounded_entry_point
        def target() -> int:
            return 1

        @functools.wraps(target)
        def wrapper() -> int:
            return target()

        assert wrapper.__wrapped__ is target
        assert is_bounded_entry_point(wrapper) is False

    def test_a_same_named_function_is_not_registered(self) -> None:
        def make() -> Any:
            def target() -> int:
                return 1

            return target

        first, second = make(), make()
        bounded_entry_point(first)
        assert is_bounded_entry_point(second) is False

    @pytest.mark.parametrize(
        "candidate",
        [
            _CallableObject(),
            MagicMock(),
            functools.partial(int, "1"),
            len,
            int,
            "pkg.module:function",
            None,
        ],
    )
    def test_anything_but_a_plain_function_is_refused(self, candidate: Any) -> None:
        with pytest.raises(ConfigurationError):
            bounded_entry_point(candidate)
        assert is_bounded_entry_point(candidate) is False

    def test_a_bound_method_is_refused(self) -> None:
        with pytest.raises(ConfigurationError):
            bounded_entry_point(_CallableObject().__call__)

    def test_an_unhashable_candidate_reads_as_not_registered(self) -> None:
        assert is_bounded_entry_point([]) is False
        assert is_bounded_entry_point({}) is False


class TestPublicApi:
    @pytest.mark.parametrize(
        "name",
        [
            "JsonValue",
            "Bound",
            "IsolationLevel",
            "isolation_satisfies",
            "ComputeBounds",
            "RaisedInChild",
            "BoundedResult",
            "bounded_entry_point",
        ],
    )
    def test_exported_from_the_package(self, name: str) -> None:
        import fairlib
        import fairlib.core.sandbox as sandbox_mod

        assert name in fairlib.__all__
        assert getattr(fairlib, name) is getattr(sandbox_mod, name)

    def test_the_settings_model_is_not_exported(self) -> None:
        import fairlib

        assert "ComputeLimits" not in fairlib.__all__


_TOOLS_MAP = (
    _BASE_SETTINGS
    + """\
limits:
  compute:
    cpu_seconds: 8
    wall_seconds: 10
    tools:
      named_tool:
        cpu_seconds: 20
        wall_seconds: 3
      inheriting_tool: {}
"""
)


class TestNamedInSettings:
    def test_an_unnamed_tool_reads_none(self) -> None:
        assert ComputeBounds.named_in_settings("nobody") is None

    def test_a_named_tool_reads_its_entry(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _TOOLS_MAP)
        assert ComputeBounds.named_in_settings("named_tool") == ComputeBounds(
            cpu_seconds=20, wall_seconds=3
        )
        assert ComputeBounds.named_in_settings("inheriting_tool") == ComputeBounds()

    def test_a_patched_plain_mapping_entry_reads_the_same(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            config_mod.settings.limits.compute, "tools", {"t": {"wall_seconds": 2}}
        )
        assert ComputeBounds.named_in_settings("t") == ComputeBounds(wall_seconds=2)

    def test_a_name_that_is_not_a_str_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="tool name"):
            ComputeBounds.named_in_settings(7)  # pyright: ignore[reportArgumentType]


def _dispatch(bounds: ComputeBounds) -> Any:
    from fairlib.core.sandbox import BoundedDispatch

    return BoundedDispatch(bounds=bounds, required=IsolationLevel.BOUNDED)


class TestForTool:
    def test_undeclared_and_unnamed_is_in_process(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _CEILING)
        assert ComputeBounds.for_tool("plain", None) is None

    def test_declared_with_nothing_configured_is_in_process(self) -> None:
        assert ComputeBounds.for_tool("plain", IsolationLevel.BOUNDED) is None

    def test_declared_and_configured_runs_under_the_ceiling(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _CEILING)
        assert ComputeBounds.for_tool("plain", IsolationLevel.BOUNDED) == (
            _dispatch(ComputeBounds.from_settings())
        )

    def test_a_named_tool_runs_bounded_without_declaring(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _TOOLS_MAP)
        assert ComputeBounds.for_tool("named_tool", None) == _dispatch(
            ComputeBounds(cpu_seconds=8, wall_seconds=3)
        )

    def test_a_named_entry_tightens_and_never_widens(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _TOOLS_MAP)
        dispatch = ComputeBounds.for_tool("named_tool", IsolationLevel.BOUNDED)
        assert dispatch is not None
        assert (
            dispatch.bounds.cpu_seconds == 8
        )  # the entry asked for 20; the ceiling is 8
        assert dispatch.bounds.wall_seconds == 3  # the entry tightened 10 to 3

    def test_an_inheriting_entry_takes_the_ceiling(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _TOOLS_MAP)
        assert ComputeBounds.for_tool("inheriting_tool", None) == _dispatch(
            ComputeBounds(cpu_seconds=8, wall_seconds=10)
        )

    def test_the_named_argument_wins_over_the_settings_map(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _TOOLS_MAP)
        bounds = ComputeBounds.for_tool(
            "named_tool", None, named={"named_tool": ComputeBounds(wall_seconds=1)}
        )
        assert bounds == _dispatch(ComputeBounds(cpu_seconds=8, wall_seconds=1))

    def test_the_ceiling_argument_tightens_the_settings(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(tmp_path, _CEILING)
        bounds = ComputeBounds.for_tool(
            "plain", IsolationLevel.BOUNDED, ceiling=ComputeBounds(wall_seconds=2)
        )
        assert bounds == _dispatch(
            ComputeBounds(
                cpu_seconds=8,
                memory_bytes=4294967296,
                wall_seconds=2,
                output_bytes=65536,
            )
        )

    def test_a_ceiling_argument_alone_bounds_a_declared_tool(self) -> None:
        bounds = ComputeBounds.for_tool(
            "plain", IsolationLevel.BOUNDED, ceiling=ComputeBounds(wall_seconds=5)
        )
        assert bounds == _dispatch(ComputeBounds(wall_seconds=5))

    def test_a_named_argument_alone_bounds_an_undeclared_tool(self) -> None:
        bounds = ComputeBounds.for_tool(
            "plain", None, named={"plain": ComputeBounds(cpu_seconds=4)}
        )
        assert bounds == _dispatch(ComputeBounds(cpu_seconds=4))

    def test_memory_without_a_wall_is_refused_on_the_effective_bounds(self) -> None:
        with pytest.raises(ConfigurationError, match="wall"):
            ComputeBounds.for_tool(
                "plain", None, named={"plain": ComputeBounds(memory_bytes=1 << 30)}
            )

    def test_isolated_is_answered_even_when_nothing_is_bounded(self) -> None:
        dispatch = ComputeBounds.for_tool("plain", IsolationLevel.ISOLATED)
        assert dispatch is not None
        assert dispatch.required is IsolationLevel.ISOLATED
        assert dispatch.bounds.is_unbounded()

    @pytest.mark.parametrize("bad", ["bounded", 1, True])
    def test_a_declaration_that_is_not_a_level_is_refused(self, bad: object) -> None:
        with pytest.raises(ConfigurationError, match="isolation"):
            ComputeBounds.for_tool("plain", bad)  # pyright: ignore[reportArgumentType]

    def test_a_ceiling_that_is_not_bounds_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="ceiling"):
            ComputeBounds.for_tool("plain", None, ceiling={"wall_seconds": 1})  # pyright: ignore[reportArgumentType]

    def test_a_named_value_that_is_not_bounds_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="named for tool"):
            ComputeBounds.for_tool("plain", None, named={"plain": {"wall_seconds": 1}})  # pyright: ignore[reportArgumentType]


class TestNamedEntryShape:
    def test_an_entry_that_is_neither_a_mapping_nor_a_model_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config_mod.settings.limits.compute, "tools", {"t": 5})
        with pytest.raises(ConfigurationError, match="limits.compute.tools.t"):
            ComputeBounds.named_in_settings("t")


class TestNamesMissingModule:
    def test_reads_the_real_type_and_the_name(self) -> None:
        from fairlib.core.sandbox import names_missing_module

        exc = ModuleNotFoundError("No module named 'pkg'", name="pkg")
        assert names_missing_module(exc, "pkg") is True
        assert names_missing_module(exc, "pkg.sub") is True
        assert names_missing_module(exc, "pkgx") is False
        assert names_missing_module(ImportError("x", name="pkg"), "pkg") is False
        assert names_missing_module(ModuleNotFoundError("x"), "pkg") is False


class TestNamedEntryValues:
    @pytest.mark.parametrize("value", ["ten", float("nan"), float("inf"), True])
    def test_a_value_that_is_not_a_finite_number_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, value: object
    ) -> None:
        monkeypatch.setattr(
            config_mod.settings.limits.compute, "tools", {"t": {"wall_seconds": value}}
        )
        with pytest.raises(ConfigurationError, match="not a finite number"):
            ComputeBounds.named_in_settings("t")


_BOUND_FIELD_NAMES = [field.name for field in dataclasses.fields(ComputeBounds)]


def _one_field(name: str, value: int) -> ComputeBounds:
    return ComputeBounds(**{name: value})


class TestBoundedDispatch:
    def test_is_a_frozen_keyword_only_value(self) -> None:
        from fairlib.core.sandbox import BoundedDispatch

        dispatch = BoundedDispatch(
            bounds=ComputeBounds(wall_seconds=2), required=IsolationLevel.BOUNDED
        )
        assert dispatch.bounds == ComputeBounds(wall_seconds=2)
        assert dispatch.required is IsolationLevel.BOUNDED
        with pytest.raises(dataclasses.FrozenInstanceError):
            dispatch.required = IsolationLevel.ISOLATED  # pyright: ignore[reportAttributeAccessIssue]
        with pytest.raises(TypeError):
            BoundedDispatch(ComputeBounds(), IsolationLevel.BOUNDED)  # pyright: ignore[reportCallIssue]

    def test_equal_dispatches_compare_and_hash_alike(self) -> None:
        from fairlib.core.sandbox import BoundedDispatch

        first = BoundedDispatch(
            bounds=ComputeBounds(), required=IsolationLevel.ISOLATED
        )
        second = BoundedDispatch(
            bounds=ComputeBounds(), required=IsolationLevel.ISOLATED
        )
        assert first == second and hash(first) == hash(second)
        assert first != BoundedDispatch(
            bounds=ComputeBounds(), required=IsolationLevel.BOUNDED
        )

    @pytest.mark.parametrize("bad", [None, {"wall_seconds": 1}, 5])
    def test_bounds_that_are_not_compute_bounds_are_refused(self, bad: object) -> None:
        from fairlib.core.sandbox import BoundedDispatch

        with pytest.raises(ConfigurationError, match="bounds"):
            BoundedDispatch(bounds=bad, required=IsolationLevel.BOUNDED)  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize("bad", [None, "bounded", 1])
    def test_a_required_level_that_is_not_a_level_is_refused(self, bad: object) -> None:
        from fairlib.core.sandbox import BoundedDispatch

        with pytest.raises(ConfigurationError, match="required"):
            BoundedDispatch(bounds=ComputeBounds(), required=bad)  # pyright: ignore[reportArgumentType]

    def test_exported_from_the_package(self) -> None:
        import fairlib
        import fairlib.core.sandbox as sandbox_mod
        from fairlib import BoundedDispatch as Exported

        assert Exported is sandbox_mod.BoundedDispatch
        assert "BoundedDispatch" in fairlib.__all__
        assert "BoundedDispatch" in sandbox_mod.__all__


class TestForToolAnswersADispatch:
    def test_an_isolated_declaration_is_a_dispatch_with_nothing_configured(
        self,
    ) -> None:
        from fairlib.core.sandbox import BoundedDispatch

        assert ComputeBounds.for_tool(
            "plain", IsolationLevel.ISOLATED
        ) == BoundedDispatch(bounds=ComputeBounds(), required=IsolationLevel.ISOLATED)

    def test_an_isolated_declaration_runs_under_the_configured_ceiling(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        from fairlib.core.sandbox import BoundedDispatch

        _configure(tmp_path, _CEILING)
        assert ComputeBounds.for_tool(
            "plain", IsolationLevel.ISOLATED
        ) == BoundedDispatch(
            bounds=ComputeBounds.from_settings(), required=IsolationLevel.ISOLATED
        )

    def test_a_named_isolated_tool_keeps_its_declared_level(self) -> None:
        dispatch = ComputeBounds.for_tool(
            "plain",
            IsolationLevel.ISOLATED,
            named={"plain": ComputeBounds(cpu_seconds=4)},
        )
        assert dispatch is not None
        assert dispatch.required is IsolationLevel.ISOLATED
        assert dispatch.bounds == ComputeBounds(cpu_seconds=4)

    def test_a_bounded_declaration_requires_bounded(self) -> None:
        dispatch = ComputeBounds.for_tool(
            "plain", IsolationLevel.BOUNDED, ceiling=ComputeBounds(wall_seconds=5)
        )
        assert dispatch is not None
        assert dispatch.required is IsolationLevel.BOUNDED
        assert dispatch.bounds == ComputeBounds(wall_seconds=5)

    def test_a_named_undeclared_tool_requires_bounded(self) -> None:
        dispatch = ComputeBounds.for_tool(
            "plain", None, named={"plain": ComputeBounds(wall_seconds=3)}
        )
        assert dispatch is not None
        assert dispatch.required is IsolationLevel.BOUNDED


class TestTheHelpersFollowTheFields:
    def test_every_field_has_a_kind_and_every_kind_a_field(self) -> None:
        import fairlib.core.sandbox as sandbox_mod

        assert set(sandbox_mod._BOUND_FIELD_KINDS) == set(_BOUND_FIELD_NAMES)

    @pytest.mark.parametrize("name", _BOUND_FIELD_NAMES)
    def test_one_field_set_is_bounded(self, name: str) -> None:
        assert _one_field(name, 3).is_unbounded() is False
        assert ComputeBounds().is_unbounded() is True

    @pytest.mark.parametrize("name", _BOUND_FIELD_NAMES)
    def test_the_clamp_tightens_each_field(self, name: str) -> None:
        assert _one_field(name, 5).clamped_to(_one_field(name, 3)) == _one_field(
            name, 3
        )
        assert ComputeBounds().clamped_to(_one_field(name, 3)) == _one_field(name, 3)
        assert _one_field(name, 3).clamped_to(ComputeBounds()) == _one_field(name, 3)

    @pytest.mark.parametrize("name", _BOUND_FIELD_NAMES)
    def test_a_negative_value_is_refused_on_each_field(self, name: str) -> None:
        with pytest.raises(ConfigurationError, match=name):
            _one_field(name, -1)

    @pytest.mark.parametrize("name", _BOUND_FIELD_NAMES)
    def test_a_named_entry_reads_each_field(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            config_mod.settings.limits.compute, "tools", {"t": {name: 3}}
        )
        assert ComputeBounds.named_in_settings("t") == _one_field(name, 3)

    @pytest.mark.parametrize("name", _BOUND_FIELD_NAMES)
    def test_the_settings_are_read_for_each_field(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        compute = config_mod.settings.limits.compute
        monkeypatch.setattr(compute, "wall_seconds", 7)
        monkeypatch.setattr(compute, name, 3)
        expected = ComputeBounds(**{"wall_seconds": 7, name: 3})
        assert ComputeBounds.from_settings() == expected


class TestDeniedGrant:
    def test_it_holds_a_grant_kind_and_a_resource_and_is_frozen(self) -> None:
        from fairlib.core.errors import GrantKind
        from fairlib.core.sandbox import DeniedGrant

        denied = DeniedGrant(grant_kind=GrantKind.PATH, resource="/srv/secret")
        assert denied.grant_kind is GrantKind.PATH
        assert denied.resource == "/srv/secret"
        with pytest.raises(dataclasses.FrozenInstanceError):
            denied.resource = "/elsewhere"  # pyright: ignore[reportAttributeAccessIssue]

    @pytest.mark.parametrize(
        ("grant_kind", "resource"),
        [("path", "/srv"), (None, "/srv"), ("GrantKind.PATH", "/srv")],
    )
    def test_a_grant_kind_that_is_not_the_enum_is_refused(
        self, grant_kind: object, resource: str
    ) -> None:
        from fairlib.core.sandbox import DeniedGrant

        with pytest.raises(ConfigurationError, match="grant_kind"):
            DeniedGrant(grant_kind=grant_kind, resource=resource)  # pyright: ignore[reportArgumentType]

    @pytest.mark.parametrize("resource", [None, 3, b"/srv"])
    def test_a_resource_that_is_not_text_is_refused(self, resource: object) -> None:
        from fairlib.core.errors import GrantKind
        from fairlib.core.sandbox import DeniedGrant

        with pytest.raises(ConfigurationError, match="resource"):
            DeniedGrant(grant_kind=GrantKind.PATH, resource=resource)  # pyright: ignore[reportArgumentType]

    def test_a_raise_carries_a_denial_only_with_the_capability_denied_kind(
        self,
    ) -> None:
        from fairlib.core.errors import GrantKind
        from fairlib.core.sandbox import DeniedGrant

        denied = DeniedGrant(grant_kind=GrantKind.PATH, resource="/srv")
        raised = RaisedInChild(
            "CapabilityDeniedError", "t", "capability_denied", denied=denied
        )
        assert raised.denied is denied
        assert RaisedInChild("E", "t").denied is None
        for kind in (None, "validation", "unknown"):
            with pytest.raises(ConfigurationError, match="capability_denied"):
                RaisedInChild("E", "t", kind, denied=denied)

    def test_the_denied_grant_is_passed_by_keyword_only(self) -> None:
        from fairlib.core.errors import GrantKind
        from fairlib.core.sandbox import DeniedGrant

        denied = DeniedGrant(grant_kind=GrantKind.PATH, resource="/srv")
        with pytest.raises(TypeError):
            RaisedInChild("E", "t", "capability_denied", denied)  # pyright: ignore[reportCallIssue]

    def test_a_denial_that_is_not_a_denied_grant_is_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="DeniedGrant"):
            RaisedInChild(
                "E",
                "t",
                "capability_denied",
                denied={"grant_kind": "path", "resource": "/srv"},  # pyright: ignore[reportArgumentType]
            )

    def test_it_is_exported_from_the_package(self) -> None:
        import fairlib
        import fairlib.core.sandbox as sandbox_mod

        assert "DeniedGrant" in fairlib.__all__
        assert fairlib.DeniedGrant is sandbox_mod.DeniedGrant


class TestFileBytes:
    """The per-file size bound: a byte count, 0 unlimited, read from limits.compute."""

    def test_it_is_a_byte_count_stored_as_an_exact_int(self) -> None:
        bounds = ComputeBounds(file_bytes=4096)
        assert bounds.file_bytes == 4096
        assert type(bounds.file_bytes) is int
        assert bounds.is_unbounded() is False

    def test_it_needs_no_wall_clock_to_be_enforced(self) -> None:
        ComputeBounds(file_bytes=4096).require_enforceable()

    def test_it_is_read_from_limits_compute(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(
            tmp_path, _BASE_SETTINGS + "limits:\n  compute:\n    file_bytes: 1048576\n"
        )
        assert ComputeBounds.from_settings() == ComputeBounds(file_bytes=1048576)

    def test_a_per_tool_entry_carries_it_beneath_the_ceiling(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(
            tmp_path,
            _BASE_SETTINGS
            + "limits:\n  compute:\n    file_bytes: 8192\n"
            + "    tools:\n      writer: {file_bytes: 100000}\n",
        )
        assert ComputeBounds.named_in_settings("writer") == ComputeBounds(
            file_bytes=100000
        )
        dispatch = ComputeBounds.for_tool("writer", None)
        assert dispatch is not None
        assert dispatch.bounds == ComputeBounds(file_bytes=8192)
        assert dispatch.required is IsolationLevel.BOUNDED

    def test_the_bound_it_trips_is_file_size(self) -> None:
        assert Bound("file_size") is Bound.FILE_SIZE


class TestMaxTasks:
    """The task bound: a count of processes and threads, 0 unlimited, from limits.compute."""

    def test_it_is_a_count_stored_as_an_exact_int(self) -> None:
        bounds = ComputeBounds(max_tasks=64)
        assert bounds.max_tasks == 64
        assert type(bounds.max_tasks) is int
        assert bounds.is_unbounded() is False

    @pytest.mark.parametrize("value", [-1, 1.5, True, "8", None])
    def test_a_value_that_is_no_whole_count_is_refused(self, value: Any) -> None:
        with pytest.raises(ConfigurationError, match="max_tasks.*whole number"):
            ComputeBounds(max_tasks=value)

    def test_it_needs_no_wall_clock_to_be_enforced(self) -> None:
        ComputeBounds(max_tasks=8).require_enforceable()

    def test_it_is_read_from_limits_compute(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(
            tmp_path, _BASE_SETTINGS + "limits:\n  compute:\n    max_tasks: 64\n"
        )
        assert ComputeBounds.from_settings() == ComputeBounds(max_tasks=64)

    def test_a_per_tool_entry_carries_it_beneath_the_ceiling(
        self, tmp_path: Path, restore_settings: None
    ) -> None:
        _configure(
            tmp_path,
            _BASE_SETTINGS
            + "limits:\n  compute:\n    max_tasks: 16\n"
            + "    tools:\n      forker: {max_tasks: 100}\n",
        )
        assert ComputeBounds.named_in_settings("forker") == ComputeBounds(max_tasks=100)
        dispatch = ComputeBounds.for_tool("forker", None)
        assert dispatch is not None
        assert dispatch.bounds == ComputeBounds(max_tasks=16)

    def test_it_trips_no_bound_member_of_its_own(self) -> None:
        # A fork past the cap fails inside the child; nothing stops the run.
        assert "tasks" not in {member.value for member in Bound}


class TestArtifacts:
    def test_a_result_carries_no_artifacts_by_default(self) -> None:
        result = _result()
        assert dict(result.artifacts) == {}

    def test_the_artifacts_are_a_read_only_copy(self) -> None:
        given = {"plot.png": b"\x89PNG"}
        result = _result(artifacts=given)
        given["other.txt"] = b"late"
        assert dict(result.artifacts) == {"plot.png": b"\x89PNG"}
        with pytest.raises(TypeError):
            result.artifacts["x"] = b"y"  # pyright: ignore[reportIndexIssue]

    def test_a_raised_result_may_carry_artifacts(self) -> None:
        raised = RaisedInChild(type_name="ValueError", text="boom")
        result = _result(raised=raised, artifacts={"partial.txt": b"so far"})
        assert result.completed is False
        assert result.artifacts["partial.txt"] == b"so far"

    @pytest.mark.parametrize(
        "name", ["", ".", "..", "sub/plot.png", "/etc/passwd", "a\x00b", 3, None]
    )
    def test_a_name_that_is_not_a_plain_file_name_is_refused(self, name: Any) -> None:
        with pytest.raises(ConfigurationError, match="plain file name"):
            _result(artifacts={name: b"x"})

    @pytest.mark.parametrize("content", ["text", bytearray(b"x"), None, 1])
    def test_content_that_is_not_bytes_is_refused(self, content: Any) -> None:
        with pytest.raises(ConfigurationError, match="must be bytes"):
            _result(artifacts={"plot.png": content})

    def test_artifacts_that_are_not_a_mapping_are_refused(self) -> None:
        with pytest.raises(ConfigurationError, match="mapping"):
            _result(artifacts=[("plot.png", b"x")])


class TestTheTaskBoundFloor:
    @pytest.mark.parametrize("value", [1, 2])
    def test_the_floor_and_its_words_are_one_name_both_refusals_read(self, value: int):
        import pydantic

        from fairlib.core.config_schemas import ComputeLimits

        words = task_bound_refusal(value)
        assert words is not None
        assert words.startswith("max_tasks must be 0 (unlimited) or at least 3:")
        with pytest.raises(ConfigurationError) as refused:
            ComputeBounds(max_tasks=value)
        assert str(refused.value) == f"ComputeBounds.{words}"
        with pytest.raises(pydantic.ValidationError) as schema:
            ComputeLimits(max_tasks=value)
        assert words in str(schema.value)

    @pytest.mark.parametrize("value", [0, 3, 64])
    def test_no_refusal_for_a_bound_a_run_can_start_under(self, value: int):
        assert task_bound_refusal(value) is None

    @pytest.mark.parametrize("value", [1, 2])
    def test_a_bound_no_run_can_start_under_is_refused(self, value: int):
        with pytest.raises(ConfigurationError, match="max_tasks.*at least 3"):
            ComputeBounds(max_tasks=value)

    @pytest.mark.parametrize("value", [0, 3, 64])
    def test_zero_and_three_or_more_are_accepted(self, value: int):
        assert ComputeBounds(max_tasks=value).max_tasks == value


class _HostileRepr:
    def __repr__(self) -> str:
        raise RuntimeError("repr refused")

    def __hash__(self) -> int:
        return 1


class TestTheArtifactKeysInAnError:
    def test_a_key_that_is_not_text_is_named_by_its_type_not_its_repr(self) -> None:
        with pytest.raises(ConfigurationError, match="_HostileRepr"):
            _result(artifacts={_HostileRepr(): b"x"})

    def test_a_long_bad_name_is_cut(self) -> None:
        name = "a/" + "b" * 5000
        with pytest.raises(ConfigurationError) as caught:
            _result(artifacts={name: b"x"})
        assert len(str(caught.value)) < 300


class TestTheFieldTablesAreReadOnly:
    def test_the_kind_tables_cannot_be_changed(self) -> None:
        from fairlib.core import sandbox

        for table in (sandbox._BOUND_FIELD_KINDS, sandbox._KIND_TEXT):
            with pytest.raises(TypeError):
                table["extra"] = "bytes"  # pyright: ignore[reportIndexIssue]


class TestANamedEntryThatIsNotANumber:
    def test_the_refusal_speaks_of_counts_not_byte_counts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            config_mod.settings.limits.compute, "tools", {"t": {"max_tasks": "many"}}
        )
        with pytest.raises(ConfigurationError) as caught:
            ComputeBounds.named_in_settings("t")
        text = str(caught.value)
        assert "counts take a whole number" in text
        assert "byte counts" not in text


def test_path_grants_refuse_a_relative_or_nul_path_and_resolve_links(
    tmp_path: Path,
) -> None:
    from fairlib.core.sandbox import PathGrants

    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    grants = PathGrants(
        read=(str(tmp_path / "link"), str(real), str(tmp_path)),
        write=(str(tmp_path / "link"),),
    )
    assert grants.read == tuple(sorted({str(real.resolve()), str(tmp_path.resolve())}))
    assert grants.write == (str(real.resolve()),)
    for bad in ("relative/dir", "~/notes", f"{tmp_path}/a\0b", ""):
        with pytest.raises(ConfigurationError):
            PathGrants(read=(bad,))
    for wrong in ([str(tmp_path)], (Path(tmp_path),)):
        with pytest.raises(ConfigurationError):
            PathGrants(write=wrong)  # pyright: ignore[reportArgumentType]


def _exec_result(**overrides: Any) -> Any:
    from fairlib.core.sandbox import ExecResult, IsolationLevel

    fields: dict[str, Any] = {
        "exit_code": 0,
        "stdout": b"",
        "stderr": b"",
        "timed_out": False,
        "level": IsolationLevel.BOUNDED,
        "truncated": frozenset(),
        "duration_seconds": 0.5,
    }
    fields.update(overrides)
    return ExecResult(**fields)


class TestTheExecValues:
    def test_isolation_holds_levels_and_where_fairlib_is(self) -> None:
        from fairlib.core.sandbox import Isolation, IsolationLevel

        levels = frozenset({IsolationLevel.BOUNDED})
        isolation = Isolation(levels=levels, fairlib_inside=True)
        assert isolation.levels == levels
        assert isolation.fairlib_inside is True
        assert Isolation(levels=frozenset(), fairlib_inside=False).levels == frozenset()
        with pytest.raises(dataclasses.FrozenInstanceError):
            isolation.fairlib_inside = False  # pyright: ignore[reportAttributeAccessIssue]

    @pytest.mark.parametrize(
        "levels", [{"bounded"}, frozenset({"bounded"}), ("bounded",), None]
    )
    def test_isolation_levels_are_a_frozenset_of_levels(self, levels: Any) -> None:
        from fairlib.core.sandbox import Isolation

        with pytest.raises(ConfigurationError, match="levels"):
            Isolation(levels=levels, fairlib_inside=True)

    @pytest.mark.parametrize("inside", [1, None, "yes"])
    def test_fairlib_inside_is_a_bool(self, inside: Any) -> None:
        from fairlib.core.sandbox import Isolation

        with pytest.raises(ConfigurationError, match="fairlib_inside"):
            Isolation(levels=frozenset(), fairlib_inside=inside)

    def test_a_confinement_with_nothing_named_reaches_nothing(self) -> None:
        from fairlib.core.sandbox import ExecConfinement, PathGrants

        value = ExecConfinement()
        assert value.programs == ()
        assert value.code_modules == ()
        assert value.stdout_cap is None
        assert value.paths == PathGrants()
        with pytest.raises(dataclasses.FrozenInstanceError):
            value.programs = ("sh",)  # pyright: ignore[reportAttributeAccessIssue]

    @pytest.mark.parametrize("field_name", ["programs", "code_modules"])
    @pytest.mark.parametrize("names", [["sh"], "sh", ("",), (3,), None])
    def test_its_names_are_a_tuple_of_text(self, field_name: str, names: Any) -> None:
        from fairlib.core.sandbox import ExecConfinement

        with pytest.raises(ConfigurationError, match=field_name):
            ExecConfinement(**{field_name: names})

    @pytest.mark.parametrize("cap", [-1, True, 1.5, "1", 1 << 64])
    def test_stdout_cap_is_none_or_a_count(self, cap: Any) -> None:
        from fairlib.core.sandbox import ExecConfinement

        with pytest.raises(ConfigurationError, match="stdout_cap"):
            ExecConfinement(stdout_cap=cap)

    def test_a_stdout_cap_of_zero_is_a_value(self) -> None:
        from fairlib.core.sandbox import ExecConfinement

        assert ExecConfinement(stdout_cap=0).stdout_cap == 0

    def test_paths_are_path_grants(self) -> None:
        from fairlib.core.sandbox import ExecConfinement

        with pytest.raises(ConfigurationError, match="paths"):
            ExecConfinement(paths={"read": ()})  # pyright: ignore[reportArgumentType]

    def test_a_result_holds_what_was_given(self) -> None:
        result = _exec_result(
            exit_code=-15,
            stdout=b"out",
            stderr=b"err",
            truncated=frozenset({"stdout"}),
            duration_seconds=1,
        )
        assert result.stdout == b"out"
        assert result.truncated == frozenset({"stdout"})
        assert result.duration_seconds == 1.0
        assert type(result.duration_seconds) is float
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.stdout = b""

    def test_a_wall_clock_has_no_exit_code_and_nothing_else_lacks_one(self) -> None:
        assert _exec_result(exit_code=None, timed_out=True).timed_out is True
        with pytest.raises(ConfigurationError, match="timed_out"):
            _exec_result(exit_code=0, timed_out=True)
        with pytest.raises(ConfigurationError, match="timed_out"):
            _exec_result(exit_code=None, timed_out=False)

    @pytest.mark.parametrize(
        "overrides, named",
        [
            ({"exit_code": True}, "exit_code"),
            ({"exit_code": "0"}, "exit_code"),
            ({"stdout": "text"}, "stdout"),
            ({"stderr": bytearray(b"x")}, "stderr"),
            ({"timed_out": 0}, "timed_out"),
            ({"level": "bounded"}, "level"),
            ({"truncated": {"stdout"}}, "truncated"),
            ({"truncated": frozenset({"other"})}, "truncated"),
            ({"duration_seconds": -1.0}, "duration_seconds"),
            ({"duration_seconds": float("nan")}, "duration_seconds"),
            ({"duration_seconds": "1"}, "duration_seconds"),
        ],
    )
    def test_each_field_is_refused_when_it_is_not_its_type(
        self, overrides: dict[str, Any], named: str
    ) -> None:
        with pytest.raises(ConfigurationError, match=named):
            _exec_result(**overrides)

    def test_the_level_states_the_two_clauses_of_a_process_left_behind(self) -> None:
        from fairlib.core.sandbox import IsolationLevel

        text = " ".join((IsolationLevel.__doc__ or "").split())
        assert "leaves no process alive once its run has returned" in text
        assert "cannot raise its dumpable flag" in text
