import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest
from PIL import Image

import fairlib.modules.action.tools.graphing_tool as gt_mod
from fairlib.core.errors import (
    CapabilityDeniedError,
    GrantKind,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import StringInput
from fairlib.core.sandbox import (
    CODE_RUN_ENTRY_POINT,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    JsonValue,
    RaisedInChild,
)
from fairlib.core.security_context import security_manager_scope


def _png(size: tuple[int, int] = (64, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (40, 140, 220)).save(buffer, format="PNG")
    return buffer.getvalue()


PNG = _png()


def _use(tool, raw: str, manager: Optional[AbstractSecurityManager] = None) -> str:
    """Run the tool over the typed contract under a bound manager; return the observation."""
    bound = FakeSecurityManager() if manager is None else manager

    async def run():
        with security_manager_scope(bound):
            return await tool.acall(StringInput(input=raw))

    return asyncio.run(run()).render()


async def _acall(tool, raw: str, manager: AbstractSecurityManager):
    with security_manager_scope(manager):
        return await tool.acall(StringInput(input=raw))


class FakeSecurityManager(AbstractSecurityManager):
    """Stands in for the child: records every bounded run and answers with a PNG.

    sandbox_code_execution is the ABC's own, so a model-code render reaches
    arun_bounded here as the code-run entry point with its code and bindings.
    """

    def __init__(
        self,
        *,
        raised: Optional[RaisedInChild] = None,
        artifacts: Optional[Mapping[str, bytes]] = None,
        deny_paths: bool = False,
    ) -> None:
        self.raised = raised
        self.artifacts = {"plot.png": PNG} if artifacts is None else dict(artifacts)
        self.deny_paths = deny_paths
        self.runs: list[dict[str, Any]] = []
        self.checked_paths: list[str] = []

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return True

    def check_path_capability(self, path: str) -> None:
        self.checked_paths.append(path)
        if self.deny_paths:
            raise CapabilityDeniedError(
                f"Path '{path}' is not granted.",
                grant_kind=GrantKind.PATH,
                resource=path,
            )

    async def arun_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
    ) -> BoundedResult:
        self.runs.append(
            {"entry_point": entry_point, "arguments": arguments, "required": required}
        )
        return BoundedResult(
            value=None if self.raised is not None else {"title": "drawn"},
            raised=self.raised,
            stdout="",
            stderr="",
            truncated=frozenset(),
            isolation=required,
            exit_status=0,
            duration_seconds=0.01,
            artifacts=self.artifacts,
        )


class FakeLLM:
    """Returns raw or fenced code for the LLM-driven path."""

    def __init__(self, code: str):
        self.code = code
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return self.code


def test_parse_input_from_extracted_data(tmp_path):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    payload = {
        "extracted_data": [
            {
                "columns": ["year", "value"],
                "rows": [["2020", "1"], ["2021", "2"]],
            }
        ]
    }
    out = tool._parse_input(json.dumps(payload))
    assert out["data"]["columns"] == ["year", "value"]
    assert out["data"]["rows"] == [["2020", "1"], ["2021", "2"]]


def test_parse_input_convert_various_formats(tmp_path):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))

    # Separate arrays format -> handled via _parse_input auto-convert
    data1 = {"data": {"months": ["Jan", "Feb"], "values": [1, 2]}}
    out1 = tool._parse_input(json.dumps(data1))
    assert out1["data"]["columns"] == ["months", "values"]
    assert out1["data"]["rows"] == [["Jan", 1], ["Feb", 2]]

    # List of dicts -> use the converter directly (since _parse_input only auto-converts dicts)
    list_of_dicts = [{"x": 1, "y": 5}, {"x": 2, "y": 9}]
    conv = tool._convert_to_standard_format(list_of_dicts)
    assert conv["columns"] == ["x", "y"]
    assert conv["rows"] == [[1, 5], [2, 9]]

    # x/y keys dict -> handled via _parse_input auto-convert
    data3 = {"data": {"x": [10, 20], "y": [3, 4]}}
    out3 = tool._parse_input(json.dumps(data3))
    assert out3["data"]["columns"] == ["x", "y"]
    assert out3["data"]["rows"] == [[10, 3], [20, 4]]


def test_parse_input_errors_when_no_data(tmp_path):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    with pytest.raises(ToolInvocationError):
        tool._parse_input("{}")  # no data or extracted_data


def test_analyze_data_suggests_line_for_years(tmp_path):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    data = {"columns": ["year", "value"], "rows": [[2020, 1], [2021, 2], [2022, 3]]}
    analysis = tool._analyze_data(data)
    assert analysis["has_time_series"] is True
    assert analysis["suggested_plot_type"] == "line"
    assert "year" in analysis["date_columns"]
    assert "value" in analysis["numeric_columns"]


def _arguments_for(tmp_path, data):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    analysis = tool._analyze_data(data)
    arguments = tool._template_arguments(data, analysis, "T")
    # Data, never source: the columns and rows reach the child as they came.
    assert arguments["columns"] == data["columns"]
    assert arguments["rows"] == data["rows"]
    assert arguments["title"] == "T"
    json.dumps(arguments)
    return arguments


def test_template_arguments_for_a_time_series(tmp_path):
    arguments = _arguments_for(
        tmp_path,
        {"columns": ["date", "value"], "rows": [["2020-01-01", 1], ["2020-02-01", 2]]},
    )
    assert arguments["plot_type"] == "line"
    assert arguments["date_column"] == "date"
    assert arguments["date_kind"] == "date"
    assert arguments["numeric_columns"] == ["value"]


def test_template_arguments_carry_a_month_column_kind(tmp_path):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    data = {"columns": ["period", "value"], "rows": [["January", 1], ["March", 2]]}
    analysis = {
        "suggested_plot_type": "line",
        "date_columns": ["period"],
        "column_types": {"period": "month", "value": "numeric"},
        "numeric_columns": ["value"],
        "text_columns": [],
    }
    arguments = tool._template_arguments(data, analysis, "T")
    assert arguments["date_column"] == "period"
    assert arguments["date_kind"] == "month"


def test_template_arguments_for_a_small_categorical(tmp_path):
    arguments = _arguments_for(
        tmp_path,
        {"columns": ["category", "value"], "rows": [["A", 3], ["B", 5], ["A", 2]]},
    )
    assert arguments["plot_type"] == "bar"
    assert arguments["text_columns"] == ["category"]
    assert arguments["date_column"] is None


def test_template_arguments_for_two_numeric(tmp_path):
    arguments = _arguments_for(
        tmp_path, {"columns": ["x", "y"], "rows": [[1, 2], [2, 3], [3, 5]]}
    )
    assert arguments["plot_type"] == "scatter"


def test_template_arguments_for_a_single_numeric(tmp_path):
    arguments = _arguments_for(
        tmp_path, {"columns": ["value"], "rows": [[1], [2], [2], [3], [5]]}
    )
    assert arguments["plot_type"] == "histogram"


def test_template_arguments_for_a_large_categorical(tmp_path):
    rows = [["A" if i % 2 == 0 else "B", i % 7] for i in range(30)]
    arguments = _arguments_for(tmp_path, {"columns": ["group", "score"], "rows": rows})
    assert arguments["plot_type"] == "box"


def test_template_arguments_when_a_heatmap_is_suggested(tmp_path):
    arguments = _arguments_for(
        tmp_path,
        {"columns": ["n1", "n2", "n3"], "rows": [[1, 2, 3], [2, 4, 1], [3, 1, 5]]},
    )
    assert arguments["plot_type"] == "heatmap"


def test_a_raised_render_is_a_typed_failure_carrying_the_code(tmp_path):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    result = _bounded(
        raised=RaisedInChild(type_name="ValueError", text="Sandbox exploded")
    )
    with pytest.raises(ToolInvocationError, match="Sandbox exploded") as info:
        tool._plot_bytes(result, "the code")
    assert info.value.raw_output == "the code"


def test_a_render_that_saved_no_plot_is_a_typed_failure(tmp_path):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    with pytest.raises(ToolInvocationError, match="saved no plot.png"):
        tool._plot_bytes(_bounded(artifacts={"other.png": PNG}), None)


def test_a_plot_that_is_not_a_png_is_refused(tmp_path):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    with pytest.raises(ToolInvocationError, match="not a PNG"):
        tool._plot_bytes(_bounded(artifacts={"plot.png": b"GIF89a..."}), None)
    assert tool._plot_bytes(_bounded(artifacts={"plot.png": PNG}), None) == PNG


def _bounded(
    *, raised: Optional[RaisedInChild] = None, artifacts: Optional[dict] = None
) -> BoundedResult:
    return BoundedResult(
        value=None,
        raised=raised,
        stdout="",
        stderr="",
        truncated=frozenset(),
        isolation=IsolationLevel.BOUNDED,
        exit_status=0,
        duration_seconds=0.01,
        artifacts=artifacts or {},
    )


def test_the_models_plot_code_is_returned_as_it_wrote_it(tmp_path):
    # The data is a binding the code reads, so nothing is prepended to it.
    fenced = "```python\nimport matplotlib.pyplot as plt\nplt.plot(data['rows'])\n```"
    llm = FakeLLM(fenced)
    tool = gt_mod.GraphingTool(llm=llm, output_dir=str(tmp_path))

    data = {"columns": ["a", "b"], "rows": [[1, 2], [3, 4]]}
    analysis = tool._analyze_data({"columns": ["a", "b"], "rows": [[1, 2], [3, 4]]})
    code = tool._plot_code_from_llm(data, analysis, "custom", "LLM Plot")

    assert code == "\nimport matplotlib.pyplot as plt\nplt.plot(data['rows'])\n"
    assert "data = " not in code
    assert llm.calls, "LLM should have been called"


def test_save_plot_and_preview(tmp_path):
    # Create a real small image on disk
    img_path = tmp_path / "plot.png"
    img = Image.new("RGB", (100, 50), (200, 100, 50))
    img.save(img_path, format="PNG")

    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    input_data = {"data": {"columns": ["x", "y"], "rows": [[1, 2]]}, "title": "T"}
    analysis = {"suggested_plot_type": "line"}

    png = img_path.read_bytes()
    size = tool._checked_size(png, None)
    meta = tool._save_plot(img_path, png, size, input_data, analysis)
    assert meta["file_path"] == str(img_path)
    assert meta["dimensions"]["width"] == 100
    assert meta["dimensions"]["height"] == 50
    assert meta["plot_type"] == "line"
    assert meta["data_shape"]["rows"] == 1
    assert meta["title"] == "T"

    assert meta["preview"].startswith("data:image/png;base64,")
    base64.b64decode(meta["preview"].split(",", 1)[1])


def test_generate_preview_handles_errors(tmp_path, monkeypatch):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))

    # Monkeypatch PIL to raise when opening
    class BadImage:
        def __enter__(self):
            raise OSError("bad image")

        def __exit__(self, *a):
            pass

    monkeypatch.setattr(
        gt_mod, "Image", type("ImgNS", (), {"open": lambda *a, **k: BadImage()})
    )
    assert tool._generate_preview(str(tmp_path / "nope.png")) == ""


def test_use_happy_path_end_to_end(tmp_path):
    sec = FakeSecurityManager()
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))

    payload = {
        "data": {
            "columns": ["year", "value"],
            "rows": [[2020, 1], [2021, 3], [2022, 2]],
        },
        "title": "Demo",
    }

    result = _use(tool, json.dumps(payload), sec)
    j = json.loads(result)
    assert j["status"] == "success"
    assert "plot_metadata" in j
    assert Path(j["plot_metadata"]["file_path"]).read_bytes() == PNG
    assert j["renderer"] == "template"
    assert j["rendered"] == {"title": "drawn"}
    assert "code_executed" not in j
    assert "data_analysis" in j
    assert sec.checked_paths == [str(Path(j["plot_metadata"]["file_path"]).resolve())]


def test_use_raises_when_execution_fails(tmp_path, caplog):
    sec = FakeSecurityManager(
        raised=RaisedInChild(type_name="ValueError", text="Sandbox exploded")
    )
    tool = gt_mod.GraphingTool(llm=FakeLLM("plt.plot([1])"), output_dir=str(tmp_path))

    payload = {
        "data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]},
        "instructions": "dashed",
    }
    with caplog.at_level("DEBUG", logger=gt_mod.logger.name):
        with pytest.raises(ToolInvocationError) as info:
            _use(tool, json.dumps(payload), sec)
    # One failure, one report: the raised error, no ERROR record of the tool's own.
    assert not [
        r for r in caplog.records if r.name == gt_mod.logger.name and r.levelno >= 40
    ]
    assert info.value.tool_name == tool.name
    assert "Plot code execution failed" in str(info.value)
    assert "Sandbox exploded" in str(info.value)
    assert info.value.raw_output == "plt.plot([1])"
    assert list(tmp_path.iterdir()) == []


def test_input_without_data_is_a_typed_error(tmp_path, caplog):
    # The tool's own rejection (no data to plot) reaches the executor as a
    # ToolInvocationError; the executor renders and audits it, so the tool
    # itself logs nothing and no traceback is emitted.
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    with caplog.at_level("DEBUG", logger=gt_mod.logger.name):
        with pytest.raises(ToolInvocationError) as info:
            _use(tool, json.dumps({"instructions": "plot it"}))
    assert info.value.tool_name == tool.name
    assert "No data provided for plotting" in str(info.value)
    assert not [r for r in caplog.records if r.name == gt_mod.logger.name]


def test_raw_render_exception_is_wrapped_typed(tmp_path, monkeypatch):
    class Hostile(Exception):
        def __str__(self):
            raise RuntimeError("no text for you")

    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))

    def boom(data):
        raise Hostile()

    monkeypatch.setattr(tool, "_analyze_data", boom)
    payload = {"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}}
    with pytest.raises(ToolInvocationError) as info:
        _use(tool, json.dumps(payload))
    assert info.value.tool_name == tool.name
    assert "unrenderable" in str(info.value)
    assert isinstance(info.value.__cause__, Hostile)


@pytest.mark.asyncio
async def test_concurrent_renders_never_overlap_in_the_sandbox(tmp_path):
    # pyplot is process-global, so the sandbox section runs one render at a time.
    class OverlapCountingSecurityManager(FakeSecurityManager):
        active = 0
        peak = 0

        async def arun_bounded(self, entry_point, arguments, **options):
            OverlapCountingSecurityManager.active += 1
            OverlapCountingSecurityManager.peak = max(
                OverlapCountingSecurityManager.peak,
                OverlapCountingSecurityManager.active,
            )
            await asyncio.sleep(0.05)
            try:
                return await super().arun_bounded(entry_point, arguments, **options)
            finally:
                OverlapCountingSecurityManager.active -= 1

    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    manager = OverlapCountingSecurityManager()
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}})
    results = await asyncio.gather(*(_acall(tool, payload, manager) for _ in range(4)))
    assert all(json.loads(r.render())["status"] == "success" for r in results)
    assert OverlapCountingSecurityManager.peak == 1


@pytest.mark.asyncio
async def test_a_wedged_render_costs_later_renders_a_typed_timeout_not_a_wait(
    tmp_path, restore_settings_singleton
):
    import time as _time

    import fairlib.core.config as config_mod

    config_mod.settings.limits.graphing.render_wait_seconds = 1
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}})
    # The test stands in for a render that never returns: it holds the point.
    assert gt_mod._PLOT_LOCK.acquire(timeout=1)
    try:
        started = _time.perf_counter()
        # Bounded by the test as well, so a wait that stopped being bounded
        # fails here instead of hanging the run.
        with pytest.raises(ToolInvocationError) as info:
            await asyncio.wait_for(_acall(tool, payload, FakeSecurityManager()), 5)
        assert info.value.kind is ToolInvocationError.Kind.TIMEOUT
        assert info.value.tool_name == tool.name
        assert "render_wait_seconds" in str(info.value)
        assert 0.9 < _time.perf_counter() - started < 5
        assert gt_mod._PLOT_LOCK.locked()
    finally:
        gt_mod._PLOT_LOCK.release()
    # Once the point is free again a render goes through: nothing was damaged.
    result = await _acall(tool, payload, FakeSecurityManager())
    assert json.loads(result.render())["status"] == "success"
    assert not gt_mod._PLOT_LOCK.locked()


@pytest.mark.asyncio
async def test_the_default_render_wait_is_as_long_as_it_takes(tmp_path):
    import threading

    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}})
    assert gt_mod._PLOT_LOCK.acquire(timeout=1)
    threading.Timer(0.3, gt_mod._PLOT_LOCK.release).start()
    try:
        result = await _acall(tool, payload, FakeSecurityManager())
    finally:
        if gt_mod._PLOT_LOCK.locked():
            gt_mod._PLOT_LOCK.release()
    assert json.loads(result.render())["status"] == "success"


@pytest.mark.parametrize("raw", ["42", "null", '"my data"'])
def test_parse_input_json_that_is_not_an_object_carries_no_data(tmp_path, raw):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    with pytest.raises(ToolInvocationError, match="No data provided"):
        tool._parse_input(raw)


@pytest.mark.parametrize(
    "columns, rows",
    [
        (["a", "a"], [[1, 2], [3, 4]]),
        (["year", "year"], [[2001, 2], [2002, 4]]),
    ],
)
def test_analyze_data_rejects_a_repeated_column_name(tmp_path, columns, rows):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    with pytest.raises(ToolInvocationError, match="more than once") as excinfo:
        tool._analyze_data({"columns": columns, "rows": rows})
    assert excinfo.value.tool_name == "graphing_tool"


def test_llm_plot_code_without_an_llm_is_a_typed_failure(tmp_path):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    data = {"columns": ["a", "b"], "rows": [[1, 2], [3, 4]]}
    analysis = tool._analyze_data(data)
    with pytest.raises(ToolInvocationError, match="language model"):
        tool._plot_code_from_llm(data, analysis, "custom", "T")


# The render seam: the tool holds no manager of its own, draws through the one
# bound for the dispatch, and hands the child data, never source text.

SENTINEL_TITLE = "SENTINEL-TITLE-7c1e'\"\\\n)"
SENTINEL_COLUMN = "SENTINEL-COLUMN-51ad'\"\\\n)"
SENTINEL_VALUE = "SENTINEL-VALUE-e90b'\"\\\n)"
SENTINELS = ("SENTINEL-TITLE-7c1e", "SENTINEL-COLUMN-51ad", "SENTINEL-VALUE-e90b")

MODEL_CODE = "import matplotlib.pyplot as plt\nplt.plot([1, 2, 3])"


def _sentinel_payload(**extra: Any) -> str:
    return json.dumps(
        {
            "data": {
                "columns": [SENTINEL_COLUMN, "value"],
                "rows": [[SENTINEL_VALUE, 1], ["b", 2], [SENTINEL_VALUE, 3]],
            },
            "title": SENTINEL_TITLE,
            **extra,
        }
    )


def test_the_tool_takes_no_security_manager():
    import inspect

    parameters = inspect.signature(gt_mod.GraphingTool.__init__).parameters
    assert list(parameters) == ["self", "llm", "output_dir", "allowed_libraries"]


def test_no_bound_manager_is_a_typed_refusal_naming_the_fix(tmp_path):
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2]]}})
    with pytest.raises(SandboxUnavailableError) as info:
        asyncio.run(tool.acall(StringInput(input=payload)))
    assert info.value.required is IsolationLevel.BOUNDED
    assert "ToolExecutor(registry" in str(info.value)
    assert list(tmp_path.iterdir()) == []


def test_a_template_plot_runs_the_data_only_entry_point_at_bounded(tmp_path):
    sec = FakeSecurityManager()
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    _use(tool, _sentinel_payload(), sec)
    assert len(sec.runs) == 1
    run = sec.runs[0]
    assert run["entry_point"] == (
        "fairlib.modules.action.tools.graphing_render:render_template"
    )
    assert run["required"] is IsolationLevel.BOUNDED
    assert run["arguments"]["title"] == SENTINEL_TITLE
    assert run["arguments"]["columns"] == [SENTINEL_COLUMN, "value"]


def test_model_plot_code_runs_isolated_with_the_data_bound(tmp_path):
    sec = FakeSecurityManager()
    tool = gt_mod.GraphingTool(llm=FakeLLM(MODEL_CODE), output_dir=str(tmp_path))
    report = json.loads(_use(tool, _sentinel_payload(instructions="dashed"), sec))
    assert report["renderer"] == "model_code"
    assert report["code_executed"] == MODEL_CODE
    (run,) = sec.runs
    assert run["entry_point"] == CODE_RUN_ENTRY_POINT
    assert run["required"] is IsolationLevel.ISOLATED
    arguments = run["arguments"]
    assert arguments["code"] == (
        gt_mod._MODEL_CODE_HEADER + MODEL_CODE + gt_mod._MODEL_CODE_TRAILER
    )
    assert arguments["bindings"]["title"] == SENTINEL_TITLE
    assert arguments["bindings"]["columns"] == [SENTINEL_COLUMN, "value"]
    assert arguments["bindings"]["data"]["rows"][0] == [SENTINEL_VALUE, 1]


@pytest.mark.parametrize("instructions", ["", "dashed purple lines"])
def test_no_sentinel_reaches_any_source_the_tool_produces(tmp_path, instructions):
    sec = FakeSecurityManager()
    tool = gt_mod.GraphingTool(llm=FakeLLM(MODEL_CODE), output_dir=str(tmp_path))
    _use(tool, _sentinel_payload(instructions=instructions), sec)
    sources = [
        run["arguments"]["code"]
        for run in sec.runs
        if run["entry_point"] == CODE_RUN_ENTRY_POINT
    ]
    for source in sources:
        for sentinel in SENTINELS:
            assert sentinel not in source
    # The template path hands the child no source at all.
    if not instructions:
        assert sources == []


def test_every_source_producing_function_is_enumerated():
    """A new function that builds source text must join the sentinel test above."""
    import inspect

    import fairlib.modules.action.tools.graphing_render as render_mod

    source_like = ("code", "source", "script", "snippet", "template")
    found = set()
    for owner in (gt_mod.GraphingTool, gt_mod, render_mod):
        for name, member in inspect.getmembers(owner, inspect.isfunction):
            if member.__module__ not in (gt_mod.__name__, render_mod.__name__):
                continue
            if any(word in name.lower() for word in source_like):
                found.add(name)
    assert found == {"_plot_code_from_llm", "_template_arguments", "render_template"}
    # Of those, only the model's own code is source; the two template
    # functions build and take JSON arguments.
    assert "_generate_plot_code_template" not in dir(gt_mod.GraphingTool)


def test_the_png_is_written_only_after_the_path_grant(tmp_path):
    sec = FakeSecurityManager(deny_paths=True)
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}})
    with pytest.raises(CapabilityDeniedError):
        _use(tool, payload, sec)
    assert len(sec.checked_paths) == 1
    assert Path(sec.checked_paths[0]).parent == tmp_path.resolve()
    assert list(tmp_path.iterdir()) == []


def test_a_render_that_left_no_png_writes_nothing(tmp_path):
    sec = FakeSecurityManager(artifacts={"plot.png": b"not a png"})
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}})
    with pytest.raises(ToolInvocationError, match="not a PNG"):
        _use(tool, payload, sec)
    assert sec.checked_paths == []
    assert list(tmp_path.iterdir()) == []


# Through real children: the shipped entry points under a real manager.
from tests.modules.conftest import (  # noqa: E402
    PATIENCE_SECONDS,
    linux_only,
    supported_host_only,
)

LITERAL_TITLE = 'Earth\'s "Population" \\ by\nContinent'
LITERAL_COLUMN = 'it\'s "the" \\ region\nname'


def _executor_with(tool, manager):
    from fairlib.modules.action.executor import ToolExecutor
    from fairlib.modules.action.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register_tool(tool)
    return ToolExecutor(registry, manager, events=manager.events_for_test)


def _real_manager(**options: Any):
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import BoundedRunEvent, CapabilityDeniedEvent
    from fairlib.modules.security.basic_security_manager import BasicSecurityManager

    bus = AgentEventBus()
    seen: list[Any] = []
    bus.subscribe(BoundedRunEvent, seen.append)
    bus.subscribe(CapabilityDeniedEvent, seen.append)
    manager = BasicSecurityManager(
        events=bus,
        compute_bounds=ComputeBounds(wall_seconds=PATIENCE_SECONDS),
        **options,
    )
    # The executor shares the manager's bus, so its denial events land beside
    # the manager's run events in one list.
    manager.events_for_test = bus
    return manager, seen


@linux_only
@pytest.mark.usefixtures("work_root", "spawned")
class TestRealChildRender:
    def test_quotes_backslashes_and_newlines_render_as_literal_text(self, tmp_path):
        manager, seen = _real_manager()
        tool = gt_mod.GraphingTool(output_dir=str(tmp_path / "plots"))
        payload = json.dumps(
            {
                "data": {
                    "columns": [LITERAL_COLUMN, "people"],
                    "rows": [["Asia", 4.7], ["Africa", 1.4], ["Asia", 0.1]],
                },
                "title": LITERAL_TITLE,
            }
        )
        observation = asyncio.run(
            _executor_with(tool, manager).aexecute("graphing_tool", payload)
        )
        report = json.loads(observation)
        assert report["renderer"] == "template"
        drawn = report["rendered"]
        assert drawn["title"] == LITERAL_TITLE
        assert drawn["xlabel"] == LITERAL_COLUMN
        assert report["plot_metadata"]["title"] == LITERAL_TITLE
        written = Path(report["plot_metadata"]["file_path"])
        assert written.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        (event,) = seen
        assert event.required is IsolationLevel.BOUNDED
        assert event.achieved is IsolationLevel.BOUNDED
        assert event.outcome.value == "completed"

    @pytest.mark.parametrize(
        "data",
        [
            {
                "columns": ["date", "value"],
                "rows": [["2020-01-01", 1], ["2020-03-01", 2]],
            },
            {"columns": ["month", "value"], "rows": [["February", 1], ["January", 2]]},
            {"columns": ["category", "value"], "rows": [["A", 3], ["B", 5], ["A", 2]]},
            {"columns": ["x", "y"], "rows": [[1, 2], [2, 3], [3, 5]]},
            {"columns": ["value"], "rows": [[1], [2], [2], [3], [5]]},
            {
                "columns": ["group", "score"],
                "rows": [["A" if i % 2 else "B", i % 7] for i in range(30)],
            },
            {"columns": ["n1", "n2", "n3"], "rows": [[1, 2, 3], [2, 4, 1], [3, 1, 5]]},
        ],
        ids=["dates", "months", "bar", "scatter", "histogram", "box", "default"],
    )
    def test_every_template_renders_a_png(self, tmp_path, data):
        manager, _ = _real_manager()
        tool = gt_mod.GraphingTool(output_dir=str(tmp_path / "plots"))
        report = json.loads(
            _use(tool, json.dumps({"data": data, "title": "T"}), manager)
        )
        assert report["rendered"]["title"] == "T"
        with Image.open(report["plot_metadata"]["file_path"]) as image:
            assert image.format == "PNG"

    @supported_host_only
    def test_model_plot_code_runs_in_an_isolated_child(self, tmp_path):
        manager, seen = _real_manager()
        code = (
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "df = pd.DataFrame(data['rows'], columns=data['columns'])\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot(df[columns[0]], df[columns[1]], linestyle='--', color='purple')\n"
            "ax.set_title(title)\n"
            "ax.grid(True)\n"
        )
        tool = gt_mod.GraphingTool(
            llm=FakeLLM(code), output_dir=str(tmp_path / "plots")
        )
        payload = json.dumps(
            {
                "data": {"columns": ["year", "value"], "rows": [[2020, 1], [2021, 3]]},
                "title": LITERAL_TITLE,
                "instructions": "dashed purple line with a grid",
            }
        )
        report = json.loads(_use(tool, payload, manager))
        assert report["renderer"] == "model_code"
        written = Path(report["plot_metadata"]["file_path"])
        assert written.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        (event,) = seen
        assert event.entry_point == CODE_RUN_ENTRY_POINT
        assert event.required is IsolationLevel.ISOLATED
        assert event.achieved is IsolationLevel.ISOLATED

    def test_an_output_path_the_bag_does_not_grant_is_denied(self, tmp_path):
        from fairlib.core.capability_bag import CapabilityBag
        from fairlib.core.events import CapabilityDeniedEvent

        elsewhere = tmp_path / "granted"
        elsewhere.mkdir()
        bag = CapabilityBag.from_grants(
            tools=["graphing_tool"], path_prefixes=[str(elsewhere)]
        )
        manager, seen = _real_manager(capability_bag=bag)
        plots = tmp_path / "plots"
        tool = gt_mod.GraphingTool(output_dir=str(plots))
        payload = json.dumps(
            {"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}}
        )
        with pytest.raises(ToolInvocationError) as info:
            asyncio.run(
                _executor_with(tool, manager).aexecute("graphing_tool", payload)
            )
        assert info.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
        denials = [event for event in seen if isinstance(event, CapabilityDeniedEvent)]
        assert len(denials) == 1
        assert list(plots.iterdir()) == []


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    import struct
    import zlib

    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def _huge_png(width: int, height: int) -> bytes:
    """A small file whose header claims width x height grey pixels."""
    import struct
    import zlib

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        gt_mod._PNG_MAGIC
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(b"\x00" * 64))
        + _png_chunk(b"IEND", b"")
    )


def test_a_png_whose_body_is_corrupt_writes_nothing(tmp_path):
    sec = FakeSecurityManager(artifacts={"plot.png": gt_mod._PNG_MAGIC + b"junk" * 64})
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}})
    with pytest.raises(ToolInvocationError, match="not a PNG"):
        _use(tool, payload, sec)
    assert list(tmp_path.iterdir()) == []


def test_a_png_over_the_pixel_ceiling_is_refused_before_it_is_decoded(tmp_path):
    side = int(gt_mod._MAX_PLOT_PIXELS**0.5) + 1
    sec = FakeSecurityManager(artifacts={"plot.png": _huge_png(side, side)})
    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}})
    with pytest.raises(ToolInvocationError, match="pixels"):
        _use(tool, payload, sec)
    assert sec.checked_paths == []
    assert list(tmp_path.iterdir()) == []


def test_the_pixel_ceiling_holds_a_large_figure():
    # A 36 by 24 inch figure at the trailer's 150 dpi.
    assert gt_mod._MAX_PLOT_PIXELS >= 5400 * 3600


def test_the_declared_description_names_the_input_keys_and_the_styled_path():
    description = gt_mod.GraphingTool.description
    for key in ("data", "columns", "rows", "title", "instructions"):
        assert key in description, key
    assert "isolated" in description
    assert "graphing_tool" not in description


@linux_only
@pytest.mark.usefixtures("work_root", "spawned")
class TestTextIsNeverParsedAsMath:
    @pytest.mark.parametrize("title", ["Cost $\\frac$ total", "From $5 to $10"])
    def test_a_dollar_sign_in_the_title_is_drawn_as_it_is(self, tmp_path, title):
        manager, _ = _real_manager()
        tool = gt_mod.GraphingTool(output_dir=str(tmp_path / "plots"))
        payload = json.dumps(
            {
                "data": {
                    "columns": ["cost $x$", "value"],
                    "rows": [["a $b", 1], ["c", 2], ["a $b", 3]],
                },
                "title": title,
            }
        )
        report = json.loads(_use(tool, payload, manager))
        assert report["rendered"]["title"] == title
        assert report["rendered"]["xlabel"] == "cost $x$"
        assert "a $b" in report["rendered"]["xticklabels"]

    def test_a_column_whose_name_starts_with_an_underscore_keeps_its_legend(
        self, tmp_path
    ):
        manager, _ = _real_manager()
        tool = gt_mod.GraphingTool(output_dir=str(tmp_path / "plots"))
        payload = json.dumps(
            {
                "data": {
                    "columns": ["year", "_v", "$w$"],
                    "rows": [[2020, 1, 4], [2021, 2, 5], [2022, 3, 6]],
                },
                "title": "T",
            }
        )
        report = json.loads(_use(tool, payload, manager))
        assert report["rendered"]["legend"] == ["_v", "$w$"]


class TestTheTableOutsideTheDataKey:
    def test_top_level_columns_and_rows_are_the_table(self, tmp_path):
        tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
        out = tool._parse_input(
            json.dumps(
                {
                    "columns": ["Continent", "Population"],
                    "rows": [["Asia", 4.7], ["Africa", 1.4]],
                    "title": "t",
                }
            )
        )
        assert out["data"] == {
            "columns": ["Continent", "Population"],
            "rows": [["Asia", 4.7], ["Africa", 1.4]],
        }
        assert out["title"] == "t"

    def test_rows_given_as_records_become_lists_in_column_order(self, tmp_path):
        tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
        out = tool._parse_input(
            json.dumps(
                {
                    "data": {
                        "columns": ["Continent", "Population"],
                        "rows": [
                            {"Population": 4.7, "Continent": "Asia"},
                            {"Continent": "Africa", "Population": 1.4},
                        ],
                    }
                }
            )
        )
        assert out["data"]["rows"] == [["Asia", 4.7], ["Africa", 1.4]]

    def test_the_no_data_error_names_the_data_key(self, tmp_path):
        tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
        with pytest.raises(ToolInvocationError, match='"data"'):
            tool._parse_input(json.dumps({"title": "t", "instructions": "teal"}))


def test_the_default_libraries_are_ones_the_package_installs(tmp_path):
    """The prompt names only libraries fairlib's own dependencies bring."""
    import importlib.util

    tool = gt_mod.GraphingTool(output_dir=str(tmp_path))
    missing = [
        name
        for name in tool.allowed_libraries
        if importlib.util.find_spec(name) is None
    ]
    assert missing == []
