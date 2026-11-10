# <NOT_REVIEWED>
# tests/core/test_config_settings.py
"""Consumer-owned settings path and configure_settings seam."""

from pathlib import Path
from typing import Iterator

import pytest

import fairlib
import fairlib.core.config as config_mod
from fairlib.core.config import configure_settings, load_settings, resolve_setting
from fairlib.core.errors import ConfigurationError

_MINIMAL_SETTINGS = """\
api_keys:
  openai_api_key: test-key
models:
  default:
    provider: openai
    model_name: gpt-4o
default_model: default
tool_dispatch:
  max_parallel_tools: 8
"""


@pytest.fixture
def restore_settings() -> Iterator[None]:
    """Restore the process-wide settings singleton after configure_settings tests."""
    original = config_mod.settings.model_copy(deep=True)
    yield
    for field_name in type(original).model_fields:
        setattr(config_mod.settings, field_name, getattr(original, field_name))


def test_load_settings_from_env_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_file = tmp_path / "consumer_settings.yml"
    settings_file.write_text(_MINIMAL_SETTINGS, encoding="utf-8")
    monkeypatch.setenv("FAIR_LLM_SETTINGS", str(settings_file))
    loaded = load_settings()
    assert loaded.api_keys.openai_api_key == "test-key"


def test_load_settings_explicit_path(tmp_path: Path) -> None:
    settings_file = tmp_path / "explicit.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS.replace("test-key", "explicit"),
        encoding="utf-8",
    )
    loaded = load_settings(path=settings_file)
    assert loaded.api_keys.openai_api_key == "explicit"


def test_load_settings_string_path(tmp_path: Path) -> None:
    settings_file = tmp_path / "string_path.yml"
    settings_file.write_text(_MINIMAL_SETTINGS, encoding="utf-8")
    loaded = load_settings(path=str(settings_file))
    assert loaded.api_keys.openai_api_key == "test-key"


def test_model_adapter_kwargs_load_from_yaml(tmp_path: Path) -> None:
    settings_file = tmp_path / "adapter_kwargs.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS.replace(
            "    model_name: gpt-4o\n",
            "    model_name: gpt-4o\n    kwargs:\n      timeout: 30\n",
        ),
        encoding="utf-8",
    )

    loaded = load_settings(settings_file)

    assert loaded.models["default"].kwargs == {"timeout": 30}


def test_configure_settings_updates_singleton(
    tmp_path: Path, restore_settings: None
) -> None:
    settings_file = tmp_path / "configured.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS.replace("max_parallel_tools: 8", "max_parallel_tools: 99"),
        encoding="utf-8",
    )
    configured = configure_settings(path=settings_file)
    assert configured.tool_dispatch.max_parallel_tools == 99
    assert resolve_setting(None, "tool_dispatch", "max_parallel_tools") == 99
    assert config_mod.settings.tool_dispatch.max_parallel_tools == 99
    assert fairlib.settings.tool_dispatch.max_parallel_tools == 99


def test_load_settings_missing_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yml"
    with pytest.raises(ConfigurationError, match="not found"):
        load_settings(path=missing)


def test_load_settings_empty_file_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty.yml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="empty"):
        load_settings(path=empty)


def test_load_settings_invalid_yaml_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yml"
    bad.write_text("api_keys: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid YAML"):
        load_settings(path=bad)


def test_load_settings_non_mapping_root_raises(tmp_path: Path) -> None:
    listed = tmp_path / "list.yml"
    listed.write_text("- not: a mapping\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="mapping"):
        load_settings(path=listed)


def test_load_settings_invalid_schema_raises(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.yml"
    invalid.write_text("api_keys: 5\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid settings"):
        load_settings(path=invalid)


def test_load_settings_os_error_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_file = tmp_path / "unreadable.yml"
    settings_file.write_text(_MINIMAL_SETTINGS, encoding="utf-8")

    def _raise_os_error(*_args: object, **_kwargs: object) -> None:
        raise OSError("permission denied")

    monkeypatch.setattr("builtins.open", _raise_os_error)
    with pytest.raises(ConfigurationError, match="Cannot read"):
        load_settings(path=settings_file)


def test_security_allowed_egress_from_yaml(tmp_path: Path) -> None:
    settings_file = tmp_path / "egress.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS
        + "\nsecurity:\n  allowed_egress:\n    - [api.openai.com, 443]\n",
        encoding="utf-8",
    )
    loaded = load_settings(path=settings_file)
    assert loaded.security.allowed_egress == [("api.openai.com", 443)]


def test_security_settings_rejects_unknown_keys(tmp_path: Path) -> None:
    settings_file = tmp_path / "unknown_sec.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS + "\nsecurity:\n  mystery_flag: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid settings"):
        load_settings(path=settings_file)


def test_limits_sections_default_when_absent(tmp_path: Path) -> None:
    """A consumer YAML without the opt-in sections validates with every cap at 0."""
    settings_file = tmp_path / "s.yml"
    settings_file.write_text(_MINIMAL_SETTINGS, encoding="utf-8")
    loaded = load_settings(settings_file)
    assert loaded.limits.observation.max_result_chars == 0
    assert loaded.limits.shell.default_timeout_seconds == 0
    assert loaded.logging.safe_logs is False
    assert loaded.text_hygiene.strip_invisible is False


_COMPUTE_FIELDS = (
    "cpu_seconds",
    "memory_bytes",
    "wall_seconds",
    "output_bytes",
    "file_bytes",
    "max_tasks",
    "reply_bytes",
    "request_bytes",
    "kill_grace_seconds",
)


def test_compute_limits_default_to_zero_when_absent(tmp_path: Path) -> None:
    """A consumer YAML without limits.compute validates with every value at 0."""
    from fairlib.core.config_schemas import ComputeLimits

    settings_file = tmp_path / "s.yml"
    settings_file.write_text(_MINIMAL_SETTINGS, encoding="utf-8")
    loaded = load_settings(settings_file)
    assert tuple(ComputeLimits.model_fields) == _COMPUTE_FIELDS + ("tools",)
    assert loaded.limits.compute.tools == {}
    assert type(loaded.limits.compute) is ComputeLimits
    for name in _COMPUTE_FIELDS:
        assert getattr(loaded.limits.compute, name) == 0, name


def test_the_shipped_settings_file_sets_every_compute_value_to_zero() -> None:
    import yaml

    shipped = Path(fairlib.__file__).with_name("config") / "settings.yml"
    block = yaml.safe_load(shipped.read_text(encoding="utf-8"))["limits"]["compute"]
    assert block == {**{name: 0 for name in _COMPUTE_FIELDS}, "tools": {}}
    groups = list(yaml.safe_load(shipped.read_text(encoding="utf-8"))["limits"])
    assert groups[groups.index("shell") + 1] == "compute"
    assert "graphing" not in groups
    assert "extraction" not in groups


def test_compute_limits_come_after_shell_on_the_limits_model() -> None:
    from fairlib.core.config_schemas import LimitsSettings

    groups = list(LimitsSettings.model_fields)
    assert groups[groups.index("shell") + 1] == "compute"
    assert "graphing" not in groups
    assert "extraction" not in groups


@pytest.mark.parametrize(
    ("group", "body"),
    [
        ("graphing", "    render_wait_seconds: 5\n"),
        ("extraction", "    max_llm_text_chars: 5\n    max_context_chars: 5\n"),
    ],
)
def test_a_retired_limits_group_loads_and_is_ignored(
    tmp_path: Path, group: str, body: str
) -> None:
    """A settings file that still carries a retired limits group loads; the key is dropped."""
    settings_file = tmp_path / f"old_{group}.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS + f"limits:\n  {group}:\n" + body,
        encoding="utf-8",
    )
    loaded = load_settings(settings_file)
    assert not hasattr(loaded.limits, group)
    assert group not in loaded.limits.model_dump()


def test_a_retired_search_engine_section_loads_and_is_ignored(tmp_path: Path) -> None:
    """A settings file that still carries the retired search_engine section loads; the key is dropped."""
    settings_file = tmp_path / "old_search_engine.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS
        + "search_engine:\n  google_cse_search_api: k\n"
        + "  google_cse_search_engine_id: cx\n  web_search_max_results: 10\n",
        encoding="utf-8",
    )
    loaded = load_settings(settings_file)
    assert not hasattr(loaded, "search_engine")
    assert "search_engine" not in loaded.model_dump()


def test_the_shipped_settings_file_has_no_search_engine_section() -> None:
    import yaml

    shipped = Path(fairlib.__file__).with_name("config") / "settings.yml"
    assert "search_engine" not in yaml.safe_load(shipped.read_text(encoding="utf-8"))


def test_compute_limits_load_from_yaml(tmp_path: Path) -> None:
    settings_file = tmp_path / "compute.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS
        + "\nlimits:\n  compute:\n    cpu_seconds: 8\n    memory_bytes: 4294967296\n"
        + "    wall_seconds: 10.5\n    output_bytes: 65536\n    reply_bytes: 1048576\n"
        + "    request_bytes: 262144\n    kill_grace_seconds: 0.5\n"
        + "    file_bytes: 10000000\n    max_tasks: 64\n",
        encoding="utf-8",
    )
    compute = load_settings(settings_file).limits.compute
    assert compute.cpu_seconds == 8.0
    assert compute.memory_bytes == 4294967296
    assert compute.wall_seconds == 10.5
    assert compute.output_bytes == 65536
    assert compute.reply_bytes == 1048576
    assert compute.request_bytes == 262144
    assert compute.kill_grace_seconds == 0.5
    assert compute.file_bytes == 10000000
    assert compute.max_tasks == 64


@pytest.mark.parametrize("name", _COMPUTE_FIELDS)
def test_a_negative_compute_limit_is_rejected(tmp_path: Path, name: str) -> None:
    settings_file = tmp_path / "bad.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS + f"\nlimits:\n  compute:\n    {name}: -1\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid settings"):
        load_settings(settings_file)


@pytest.mark.parametrize("name", ["cpu_seconds", "wall_seconds", "kill_grace_seconds"])
@pytest.mark.parametrize("value", [".inf", ".nan"])
def test_a_compute_limit_that_is_no_finite_number_is_rejected(
    tmp_path: Path, name: str, value: str
) -> None:
    settings_file = tmp_path / "bad.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS + f"\nlimits:\n  compute:\n    {name}: {value}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid settings"):
        load_settings(settings_file)


def test_an_unknown_compute_key_is_treated_like_a_sibling_group(tmp_path: Path) -> None:
    """The limits groups share one policy for unknown keys; compute follows it."""

    def outcome(group: str) -> str:
        settings_file = tmp_path / f"{group}.yml"
        settings_file.write_text(
            _MINIMAL_SETTINGS + f"\nlimits:\n  {group}:\n    mystery_cap: 1\n",
            encoding="utf-8",
        )
        try:
            load_settings(settings_file)
        except ConfigurationError:
            return "refused"
        return "loaded"

    assert outcome("compute") == outcome("shell")


def test_the_compute_docstrings_state_the_zero_rule_and_the_grace_polarity() -> None:
    from fairlib.core.config_schemas import ComputeLimits

    assert "0 = unlimited" in (ComputeLimits.__doc__ or "")
    source = Path(fairlib.__file__).with_name("core") / "config_schemas.py"
    text = source.read_text(encoding="utf-8")
    grace = text[text.index("kill_grace_seconds: float") :]
    grace = grace[: grace.index('"""', grace.index('"""') + 3)]
    assert "SIGKILL at once" in grace
    assert "strictest" in grace


_TOOLS_MAP = (
    _MINIMAL_SETTINGS
    + """\
limits:
  compute:
    wall_seconds: 30
    tools:
      advanced_calculus_tool:
        cpu_seconds: 8
        wall_seconds: 10
      other_tool: {}
"""
)


def test_compute_tools_map_loads_each_entry(tmp_path: Path) -> None:
    """A tool named under limits.compute.tools carries its own bounds; unset fields are 0."""
    from fairlib.core.config_schemas import ComputeToolLimits

    settings_file = tmp_path / "s.yml"
    settings_file.write_text(_TOOLS_MAP, encoding="utf-8")
    loaded = load_settings(settings_file)
    entry = loaded.limits.compute.tools["advanced_calculus_tool"]
    assert type(entry) is ComputeToolLimits
    assert (entry.cpu_seconds, entry.wall_seconds, entry.memory_bytes) == (8, 10, 0)
    other = loaded.limits.compute.tools["other_tool"]
    assert (
        other.cpu_seconds,
        other.memory_bytes,
        other.wall_seconds,
        other.output_bytes,
        other.file_bytes,
        other.max_tasks,
    ) == (0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize(
    "entry",
    [
        "        cpu_seconds: -1",
        "        memory_bytes: 1.5",
        "        kill_grace_seconds: 1",
        "        reply_bytes: 1",
    ],
)
def test_compute_tools_map_refuses_a_bad_entry(tmp_path: Path, entry: str) -> None:
    """A negative bound, a fractional byte count, or a field that is not a per-tool bound is refused."""
    text = (
        _MINIMAL_SETTINGS
        + "limits:\n  compute:\n    tools:\n      some_tool:\n"
        + entry
        + "\n"
    )
    settings_file = tmp_path / "s.yml"
    settings_file.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigurationError, match="limits.compute.tools.some_tool"):
        load_settings(settings_file)


def test_the_file_size_bound_is_a_whole_number_of_bytes(tmp_path: Path) -> None:
    """limits.compute.file_bytes and its per-tool twin take whole bytes only."""
    for text in (
        "\nlimits:\n  compute:\n    file_bytes: 1.5\n",
        "\nlimits:\n  compute:\n    tools:\n      t: {file_bytes: -1}\n",
    ):
        settings_file = tmp_path / "bad.yml"
        settings_file.write_text(_MINIMAL_SETTINGS + text, encoding="utf-8")
        with pytest.raises(ConfigurationError, match="Invalid settings"):
            load_settings(settings_file)


def test_the_task_bound_is_a_whole_number_of_tasks(tmp_path: Path) -> None:
    """limits.compute.max_tasks and its per-tool twin take a whole count only."""
    for text in (
        "\nlimits:\n  compute:\n    max_tasks: 2.5\n",
        "\nlimits:\n  compute:\n    tools:\n      t: {max_tasks: -1}\n",
    ):
        settings_file = tmp_path / "bad.yml"
        settings_file.write_text(_MINIMAL_SETTINGS + text, encoding="utf-8")
        with pytest.raises(ConfigurationError, match="Invalid settings"):
            load_settings(settings_file)


@pytest.mark.parametrize("model_name", ["ComputeLimits", "ComputeToolLimits"])
def test_a_task_bound_no_run_can_start_under_is_refused_by_the_schema(
    model_name: str,
) -> None:
    import pydantic

    from fairlib.core import config_schemas

    model = getattr(config_schemas, model_name)
    for value in (1, 2):
        with pytest.raises(pydantic.ValidationError, match="at least 3"):
            model(max_tasks=value)
    assert model(max_tasks=0).max_tasks == 0
    assert model(max_tasks=3).max_tasks == 3


@pytest.mark.parametrize("field", ["default_timeout_seconds", "max_timeout_seconds"])
def test_a_shell_timeout_a_float_cannot_hold_is_refused(field):
    from pydantic import ValidationError

    from fairlib.core.config_schemas import ShellLimits

    with pytest.raises(ValidationError):
        ShellLimits(**{field: 10**400})
    assert getattr(ShellLimits(**{field: 172800}), field) == 172800


def test_a_settings_overlay_applies_inside_and_restores_after(
    restore_settings,
) -> None:
    from fairlib.core.config import settings_overlay

    original = config_mod.settings.llm.timeout
    with settings_overlay({"llm.timeout": original + 7}):
        assert config_mod.settings.llm.timeout == original + 7
        assert fairlib.settings.llm.timeout == original + 7
    assert config_mod.settings.llm.timeout == original


def test_a_settings_overlay_restores_when_the_block_raises(restore_settings) -> None:
    from fairlib.core.config import settings_overlay

    original = config_mod.settings.llm.timeout

    class Boom(Exception):
        pass

    with pytest.raises(Boom):
        with settings_overlay({"llm.timeout": original + 7}):
            raise Boom("boom")
    assert config_mod.settings.llm.timeout == original


def test_an_empty_settings_overlay_changes_nothing(restore_settings) -> None:
    from fairlib.core.config import settings_overlay

    before = config_mod.settings.model_dump()
    with settings_overlay({}):
        assert config_mod.settings.model_dump() == before
    assert config_mod.settings.model_dump() == before


@pytest.mark.parametrize(
    "overlay, quoted",
    [
        ({"nope.timeout": 30}, "'nope.timeout'"),
        ({"llm": 30}, "'llm'"),
        ({"llm.not_a_field": 1}, "'llm.not_a_field'"),
        ({"llm.timeout": "not a number"}, "'llm.timeout'"),
        ({"llm.timeout": 1}, "'llm.timeout'"),
        ({"llm.timeout": 45, "llm.not_a_field": 1}, "'llm.not_a_field'"),
        ({"llm.timeout.deeper": 1}, "'llm.timeout.deeper'"),
        (
            {"limits.observation.max_result_char": 400},
            "'limits.observation.max_result_char' names no settings field: "
            "'limits.observation' has no field 'max_result_char'",
        ),
    ],
)
def test_a_refused_settings_overlay_is_a_configuration_error_and_changes_nothing(
    overlay, quoted, restore_settings
) -> None:
    from fairlib.core.config import settings_overlay

    before = config_mod.settings.model_dump()
    with pytest.raises(ConfigurationError) as refused:
        with settings_overlay(overlay):
            pass
    assert quoted in str(refused.value)
    assert config_mod.settings.model_dump() == before


def test_a_settings_overlay_stages_two_fields_of_one_section(restore_settings) -> None:
    from fairlib.core.config import settings_overlay

    dispatch = config_mod.settings.tool_dispatch
    parallel = dispatch.max_parallel_tools
    retries = dispatch.max_tool_retries
    overlay = {
        "tool_dispatch.max_parallel_tools": parallel + 3,
        "tool_dispatch.max_tool_retries": retries + 1,
    }
    with settings_overlay(overlay):
        assert config_mod.settings.tool_dispatch.max_parallel_tools == parallel + 3
        assert config_mod.settings.tool_dispatch.max_tool_retries == retries + 1
    assert config_mod.settings.tool_dispatch.max_parallel_tools == parallel
    assert config_mod.settings.tool_dispatch.max_tool_retries == retries


def test_a_second_settings_overlay_is_refused_while_one_is_active(
    restore_settings,
) -> None:
    from fairlib.core.config import settings_overlay

    original = config_mod.settings.llm.timeout
    with settings_overlay({"llm.timeout": original + 7}):
        with pytest.raises(ConfigurationError, match="already active"):
            with settings_overlay({"llm.timeout": original + 9}):
                pass
        assert config_mod.settings.llm.timeout == original + 7
    assert config_mod.settings.llm.timeout == original
    with settings_overlay({"llm.timeout": original + 3}):
        assert config_mod.settings.llm.timeout == original + 3
    assert config_mod.settings.llm.timeout == original


def test_overlapping_async_settings_overlays_never_leave_the_singleton_changed(
    restore_settings,
) -> None:
    import asyncio

    from fairlib.core.config import settings_overlay

    original = config_mod.settings.llm.timeout
    refused = []

    async def hold(value: float, entered: asyncio.Event, leave: asyncio.Event):
        try:
            with settings_overlay({"llm.timeout": value}):
                entered.set()
                await leave.wait()
        except ConfigurationError:
            refused.append(value)
            entered.set()

    async def main() -> None:
        a_in, a_out = asyncio.Event(), asyncio.Event()
        b_in, b_out = asyncio.Event(), asyncio.Event()
        a = asyncio.create_task(hold(original + 1, a_in, a_out))
        await a_in.wait()
        b = asyncio.create_task(hold(original + 2, b_in, b_out))
        await b_in.wait()
        a_out.set()
        await a
        b_out.set()
        await b

    asyncio.run(main())
    assert refused == [original + 2]
    assert config_mod.settings.llm.timeout == original


def test_the_prompt_features_are_off_by_default(tmp_path: Path) -> None:
    import yaml

    settings_file = tmp_path / "s.yml"
    settings_file.write_text(_MINIMAL_SETTINGS, encoding="utf-8")
    loaded = load_settings(settings_file)
    assert loaded.prompts.temporal_context is False
    assert loaded.prompts.temporal_context_time is None
    shipped = Path(fairlib.__file__).parent / "config" / "settings.yml"
    section = yaml.safe_load(shipped.read_text(encoding="utf-8"))["prompts"]
    assert section == {"temporal_context": False, "temporal_context_time": None}


def test_a_pinned_time_needs_a_utc_offset(tmp_path: Path) -> None:
    aware = tmp_path / "aware.yml"
    aware.write_text(
        _MINIMAL_SETTINGS
        + '\nprompts:\n  temporal_context_time: "2026-09-29T00:45:10-06:00"\n',
        encoding="utf-8",
    )
    pinned = load_settings(path=aware).prompts.temporal_context_time
    assert pinned is not None
    assert pinned.isoformat() == "2026-09-29T00:45:10-06:00"
    naive = tmp_path / "naive.yml"
    naive.write_text(
        _MINIMAL_SETTINGS
        + '\nprompts:\n  temporal_context_time: "2026-09-29T00:45:10"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid settings"):
        load_settings(path=naive)


def test_the_prompts_section_refuses_an_unknown_key(tmp_path: Path) -> None:
    settings_file = tmp_path / "unknown_prompts.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS + "\nprompts:\n  date_context: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid settings"):
        load_settings(path=settings_file)


def test_a_settings_file_naming_the_tool_input_mode_is_refused(tmp_path: Path) -> None:
    settings_file = tmp_path / "mode.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS + "planner:\n  tool_input_mode: strict\n", encoding="utf-8"
    )
    with pytest.raises(ConfigurationError, match="tool_input_mode"):
        load_settings(settings_file)


def test_a_disabled_sanitizer_and_the_event_text_cap_load_and_are_dropped(
    tmp_path: Path,
) -> None:
    settings_file = tmp_path / "old_sanitizer.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS
        + "sanitizer:\n  enabled: false\n"
        + "limits:\n  planner:\n    max_event_text_chars: 500\n",
        encoding="utf-8",
    )
    loaded = load_settings(settings_file)
    assert "sanitizer" not in loaded.model_dump()
    assert "max_event_text_chars" not in loaded.limits.planner.model_dump()


def test_an_enabled_sanitizer_in_a_settings_file_is_refused_naming_the_key(
    tmp_path: Path,
) -> None:
    settings_file = tmp_path / "sanitizer_on.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS + "sanitizer:\n  enabled: true\n", encoding="utf-8"
    )
    with pytest.raises(ConfigurationError, match="sanitizer.enabled"):
        load_settings(settings_file)


def test_a_disabled_mcp_section_loads_and_is_dropped(tmp_path: Path) -> None:
    settings_file = tmp_path / "old_mcp.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS + "mcp:\n  enabled: false\n  tool_prefix: mcp\n",
        encoding="utf-8",
    )
    loaded = load_settings(settings_file)
    assert "mcp" not in loaded.model_dump()


def test_an_enabled_mcp_section_in_a_settings_file_is_refused_naming_the_key(
    tmp_path: Path,
) -> None:
    settings_file = tmp_path / "mcp_on.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS
        + "mcp:\n  enabled: true\n  servers:\n    - name: files\n      command: npx\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="mcp.enabled") as caught:
        load_settings(settings_file)
    assert "MCPToolSource" in str(caught.value)


@pytest.mark.parametrize(
    ("section", "named"),
    [
        (
            "security:\n  enable_input_validation: true\n",
            "security.enable_input_validation",
        ),
        ("security:\n  max_input_length: 10000\n", "security.max_input_length"),
        (
            "rag_system:\n  embeddings:\n    embedding_model: m\n",
            "rag_system.embeddings",
        ),
        (
            "rag_system:\n  embeddings:\n    cross_encoder_model: m\n",
            "rag_system.embeddings",
        ),
        ("rag_system:\n  embeddings:\n    batch_size: 64\n", "rag_system.embeddings"),
        (
            "rag_system:\n  retrieval:\n    default_top_k: 15\n",
            "rag_system.retrieval",
        ),
        (
            "rag_system:\n  retrieval:\n    pool_multiplier: 3\n",
            "rag_system.retrieval",
        ),
        (
            "rag_system:\n  retrieval:\n    max_initial_retrieval_docs: 75\n",
            "rag_system.retrieval",
        ),
        (
            "rag_system:\n  retrieval:\n    rerank_enabled: true\n",
            "rag_system.retrieval",
        ),
        (
            "rag_system:\n  vector_store:\n    backend: faiss\n",
            "rag_system.vector_store",
        ),
        (
            "rag_system:\n  vector_store:\n    use_gpu: false\n",
            "rag_system.vector_store",
        ),
        (
            "rag_system:\n  vector_store:\n    index_type: FLAT\n",
            "rag_system.vector_store",
        ),
        ("llm:\n  max_attempts: 3\n", "llm.max_attempts"),
    ],
    ids=[
        "enable_input_validation",
        "max_input_length",
        "embedding_model",
        "cross_encoder_model",
        "batch_size",
        "default_top_k",
        "pool_multiplier",
        "max_initial_retrieval_docs",
        "rerank_enabled",
        "backend",
        "use_gpu",
        "index_type",
        "max_attempts",
    ],
)
def test_an_undeclared_security_rag_system_or_llm_key_is_refused_naming_it(
    tmp_path: Path, section: str, named: str
) -> None:
    settings_file = tmp_path / "unread_key.yml"
    settings_file.write_text(_MINIMAL_SETTINGS + section, encoding="utf-8")
    with pytest.raises(
        ConfigurationError, match="Extra inputs are not permitted"
    ) as caught:
        load_settings(settings_file)
    assert named in str(caught.value)


def test_the_llm_section_loads_its_timeout(tmp_path: Path) -> None:
    settings_file = tmp_path / "llm_timeout.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS + "llm:\n  timeout: 45\n", encoding="utf-8"
    )
    assert load_settings(settings_file).llm.timeout == 45


@pytest.mark.parametrize(
    "section",
    [
        "cache:\n  query_cache_enabled: true\n  max_cache_size: 1000\n"
        "  cache_ttl: 3600\n  redis_url: null\n",
        "cache: true\n",
    ],
    ids=["full_section", "bare_true"],
)
def test_a_stale_cache_section_loads_and_is_dropped(
    tmp_path: Path, section: str
) -> None:
    """fairlib declares no cache section, so a file that carries one loads with it dropped."""
    settings_file = tmp_path / "old_cache.yml"
    settings_file.write_text(_MINIMAL_SETTINGS + section, encoding="utf-8")
    loaded = load_settings(settings_file)
    assert not hasattr(loaded, "cache")
    assert "cache" not in loaded.model_dump()


def test_the_shipped_settings_file_has_no_cache_section() -> None:
    import yaml

    shipped = Path(fairlib.__file__).with_name("config") / "settings.yml"
    assert "cache" not in yaml.safe_load(shipped.read_text(encoding="utf-8"))


def test_a_default_model_that_names_no_configured_model_is_refused_at_load(
    tmp_path: Path,
) -> None:
    settings_file = tmp_path / "dangling_default.yml"
    settings_file.write_text(
        _MINIMAL_SETTINGS.replace("default_model: default", "default_model: zzz"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="default_model") as caught:
        load_settings(settings_file)
    assert "zzz" in str(caught.value)


def test_an_empty_default_model_with_no_models_validates() -> None:
    from fairlib.core.config_schemas import AppSettings

    loaded = AppSettings.model_validate(
        {"api_keys": {}, "models": {}, "default_model": ""}
    )
    assert loaded.default_model == ""
    assert loaded.models == {}


def test_the_agent_section_refuses_inexact_values_and_unknown_keys(
    tmp_path: Path,
) -> None:
    for section in (
        "agent:\n  max_parse_attempts: '2'\n",
        "agent:\n  max_parse_attempts: true\n",
        "agent:\n  max_parse_attempts: 0\n",
        "agent:\n  loop_guard:\n    repeated_call_threshold: '2'\n",
        "agent:\n  loop_guard:\n    repeated_call_threshold: 2.0\n",
        "agent:\n  loop_guard:\n    repeated_call_threshold: -1\n",
        "agent:\n  loop_guard:\n    repeated_call_threshold: 1\n",
        "agent:\n  loop_guard:\n    stop_on_trip: 'yes'\n",
        "agent:\n  loop_guard:\n    unknown: 1\n",
        "agent:\n  unknown: 1\n",
    ):
        settings_file = tmp_path / "agent.yml"
        settings_file.write_text(_MINIMAL_SETTINGS + section, encoding="utf-8")
        with pytest.raises(ConfigurationError, match="agent"):
            load_settings(settings_file)
    settings_file.write_text(
        _MINIMAL_SETTINGS
        + "agent:\n  max_parse_attempts: 3\n  loop_guard:\n    stop_on_trip: true\n",
        encoding="utf-8",
    )
    loaded = load_settings(settings_file)
    assert loaded.agent.max_parse_attempts == 3
    assert loaded.agent.loop_guard.stop_on_trip is True
    assert loaded.agent.loop_guard.repeated_call_threshold == 2


def test_an_invalid_settings_message_holds_no_raw_exception_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic import ValidationError

    class _Unrenderable(ValidationError):
        def __str__(self) -> str:
            raise RuntimeError("a message that cannot be rendered")

    def _refuse(**kwargs: object) -> None:
        raise _Unrenderable.from_exception_data("AppSettings", [])

    settings_file = tmp_path / "settings.yml"
    settings_file.write_text("logging: {}\n", encoding="utf-8")
    monkeypatch.setattr(config_mod, "AppSettings", _refuse)
    with pytest.raises(ConfigurationError) as caught:
        load_settings(path=settings_file)
    assert "<unrenderable" in str(caught.value)


def _settings_with(tmp_path: Path, security: str) -> Path:
    settings_file = tmp_path / "grants.yml"
    settings_file.write_text(_MINIMAL_SETTINGS + security, encoding="utf-8")
    return settings_file


def test_a_grants_block_builds_the_bag(tmp_path: Path) -> None:
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    workspace = tmp_path / "ws"
    workspace.mkdir()
    loaded = load_settings(
        path=_settings_with(
            tmp_path,
            "security:\n  grants:\n"
            "    tools: [read_file]\n"
            f"    path_prefixes: ['{workspace}']\n"
            "    hosts: ['api.example.com:443']\n"
            "    models: ['Qwen/Qwen2.5-7B-Instruct']\n",
        )
    )
    bag = SecurityManager.from_settings(loaded, LocalWorkspace()).get_capability_bag()
    assert bag is not None
    assert bag.tools == frozenset({"read_file"})
    assert bag.allows_path(str(workspace / "a.txt"))
    assert bag.allows_host("api.example.com", 443)
    assert bag.allows_model("Qwen/Qwen2.5-7B-Instruct")
    assert load_settings(path=_settings_with(tmp_path, "")).security.grants is None


def test_a_home_relative_grant_is_expanded_to_an_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.setenv("HOME", str(tmp_path))
    loaded = load_settings(
        path=_settings_with(
            tmp_path, "security:\n  grants:\n    path_prefixes: ['~/ws']\n"
        )
    )
    assert loaded.security.grants is not None
    assert loaded.security.grants.path_prefixes == [
        os.path.realpath(str(tmp_path / "ws"))
    ]


@pytest.mark.parametrize(
    ("grants", "reason"),
    [
        ("    path_prefixes: ['ws']\n", "relative"),
        ('    path_prefixes: ["/srv/a\\0b"]\n', "NUL"),
        ("    paths: ['/srv']\n", "paths"),
        ("    tools: ['']\n", "non-empty"),
        ("    hosts: ['[::1']\n", "host grant"),
    ],
    ids=["relative_prefix", "nul_prefix", "unknown_key", "empty_grant", "bad_host"],
)
def test_a_malformed_grant_is_refused_at_load(
    tmp_path: Path, grants: str, reason: str
) -> None:
    with pytest.raises(ConfigurationError) as caught:
        load_settings(path=_settings_with(tmp_path, "security:\n  grants:\n" + grants))
    assert "grants" in str(caught.value)
    assert reason in str(caught.value)


@pytest.mark.parametrize(
    ("section", "past", "at"),
    [
        ("limits:\n  compute:\n    memory_bytes: {}\n", 2**63, 2**63 - 1),
        (
            "limits:\n  compute:\n    tools:\n      t:\n        memory_bytes: {}\n",
            2**63,
            2**63 - 1,
        ),
        ("limits:\n  compute:\n    cpu_seconds: {}\n", 2**31, 2**31 - 1),
        ("limits:\n  compute:\n    wall_seconds: {}\n", "1.0e10", 2**31 - 1),
        ("limits:\n  files:\n    max_read_bytes: {}\n", 2**63, 2**63 - 1),
        (
            "rag_system:\n  document_processing:\n    max_chunk_chars: {}\n",
            2**63,
            2**63 - 1,
        ),
        ("agent:\n  max_parse_attempts: {}\n", 2**63, 2**63 - 1),
        ("security:\n  allowed_egress: [['example.org', {}]]\n", 65536, 65535),
    ],
    ids=[
        "compute_memory",
        "compute_tool_memory",
        "compute_cpu",
        "compute_wall",
        "files",
        "document_processing",
        "agent_parse_attempts",
        "egress_port",
    ],
)
def test_a_cap_past_its_ceiling_is_refused_at_load(
    tmp_path: Path, section: str, past: object, at: int
) -> None:
    settings_file = tmp_path / "ceiling.yml"
    settings_file.write_text(_MINIMAL_SETTINGS + section.format(past), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="less than or equal"):
        load_settings(settings_file)
    settings_file.write_text(_MINIMAL_SETTINGS + section.format(at), encoding="utf-8")
    load_settings(settings_file)


def test_an_egress_port_below_zero_is_refused_at_load(tmp_path: Path) -> None:
    section = "security:\n  allowed_egress: [['example.org', {}]]\n"
    settings_file = tmp_path / "floor.yml"
    settings_file.write_text(_MINIMAL_SETTINGS + section.format(-1), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="greater than or equal"):
        load_settings(settings_file)
    settings_file.write_text(_MINIMAL_SETTINGS + section.format(0), encoding="utf-8")
    assert load_settings(settings_file).security.allowed_egress == [("example.org", 0)]


def _integer_slots(annotation: object, metadata: list, path: str) -> Iterator[tuple]:
    """Every integer the settings schema can hold under annotation, with the constraints on it.

    A model is walked field by field; an Optional passes its constraints to
    its inner type; a list, tuple or dict element carries the constraints
    written on the element type itself.
    """
    import types
    import typing

    from pydantic import BaseModel
    from pydantic.fields import FieldInfo

    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        base, *extra = typing.get_args(annotation)
        found = list(metadata)
        for item in extra:
            found.extend(item.metadata if isinstance(item, FieldInfo) else [item])
        yield from _integer_slots(base, found, path)
    elif annotation is bool:
        return
    elif annotation is int:
        yield path, metadata
    elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
        for name, info in annotation.model_fields.items():
            yield from _integer_slots(info.annotation, info.metadata, f"{path}.{name}")
    elif origin in (typing.Union, types.UnionType):
        for arg in typing.get_args(annotation):
            yield from _integer_slots(arg, metadata, path)
    elif origin is not None:
        for index, arg in enumerate(typing.get_args(annotation)):
            if arg is not Ellipsis:
                yield from _integer_slots(arg, [], f"{path}[{index}]")


def test_every_integer_setting_has_a_ceiling() -> None:
    from fairlib.core.config_schemas import AppSettings
    from fairlib.core.limits import _COUNT_CEILING

    slots = list(_integer_slots(AppSettings, [], "settings"))
    assert len(slots) > 50
    unbounded = [
        path
        for path, metadata in slots
        if not any(
            getattr(item, "le", None) is not None
            and getattr(item, "le") <= _COUNT_CEILING
            for item in metadata
        )
    ]
    assert unbounded == []


def test_the_shipped_rag_paths_are_the_schema_defaults() -> None:
    """settings.yml and the schema carry one value for each RAG path."""
    import yaml

    from fairlib.core.config_schemas import RAGPathSettings

    shipped = Path(fairlib.__file__).with_name("config") / "settings.yml"
    paths = yaml.safe_load(shipped.read_text(encoding="utf-8"))["rag_system"]["paths"]

    assert paths == RAGPathSettings().model_dump()
    assert paths["files_directory"] == "./uploads"


def test_the_rag_paths_carry_only_the_folder_fairlib_reads() -> None:
    """files_directory is the one RAG path fairlib reads, so it is the only one there."""
    from fairlib.core.config_schemas import RAGPathSettings

    assert set(RAGPathSettings.model_fields) == {"files_directory"}
