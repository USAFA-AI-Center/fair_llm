import asyncio
import base64
import json
from pathlib import Path

import pytest
from PIL import Image

import fairlib.modules.action.tools.graphing_tool as gt_mod
from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import StringInput


def _use(tool, raw: str) -> str:
    """Run the tool over the typed contract and return the rendered observation."""
    output = asyncio.run(tool.acall(StringInput(input=raw)))
    return output.render()


class FakeSecurityManager:
    """
    Simulates sandboxed code execution. Instead of executing the code,
    it just creates a valid PNG at the path (which GraphingTool already substituted).
    """

    def __init__(self, should_raise=False):
        self.should_raise = should_raise
        self.calls = []

    def sandbox_code_execution(self, code: str, language: str = "python"):
        self.calls.append((code, language))
        if self.should_raise:
            raise RuntimeError("Sandbox exploded")

        # Find the first occurrence of a .png path in the code to write the image.
        # GraphingTool replaces '__PLOT_PATH__' before calling, so the path is literal.
        target = None
        for line in code.splitlines():
            if ".png" in line and "savefig(" in line:
                # Extract between savefig('...') or savefig("...")
                start = line.find("savefig(")
                if start >= 0:
                    # naive parse
                    s = line[start:]
                    q1 = s.find("'")
                    q2 = s.find('"')
                    if q1 == -1 and q2 == -1:
                        continue
                    # pick the first quote char
                    if q1 == -1 or (q2 != -1 and q2 < q1):
                        q = '"'
                    else:
                        q = "'"
                    first = s.find(q)
                    last = s.find(q, first + 1)
                    if first != -1 and last != -1:
                        target = s[first + 1 : last]
                        break

        # If we found a plot path, write a small PNG
        if target:
            p = Path(target)
            p.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (64, 48), (40, 140, 220))
            img.save(p, format="PNG")
            return {"ok": True, "path": str(p)}

        return {"ok": True, "note": "no file path detected"}


class FakeLLM:
    """Returns raw or fenced code for the LLM-driven path."""

    def __init__(self, code: str):
        self.code = code
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return self.code


def test_parse_input_from_extracted_data():
    tool = gt_mod.GraphingTool(
        security_manager=FakeSecurityManager(), output_dir="test_out"
    )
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


def test_parse_input_convert_various_formats():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())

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


def test_parse_input_errors_when_no_data():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())
    with pytest.raises(ToolInvocationError):
        tool._parse_input("{}")  # no data or extracted_data


def test_analyze_data_suggests_line_for_years():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())
    data = {"columns": ["year", "value"], "rows": [[2020, 1], [2021, 2], [2022, 3]]}
    analysis = tool._analyze_data(data)
    assert analysis["has_time_series"] is True
    assert analysis["suggested_plot_type"] == "line"
    assert "year" in analysis["date_columns"]
    assert "value" in analysis["numeric_columns"]


def _assert_common_plot_elements(code: str):
    assert "__PLOT_PATH__" in code
    assert "plt.savefig(" in code
    assert "result = 'Plot saved successfully'" in code


def test_generate_line_code_from_time_series():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())
    data = {
        "columns": ["date", "value"],
        "rows": [["2020-01-01", 1], ["2020-02-01", 2]],
    }
    analysis = tool._analyze_data(data)
    assert analysis["suggested_plot_type"] == "line"
    code = tool._generate_plot_code(data, analysis, title="Line")
    _assert_common_plot_elements(code)
    assert "ax.plot(" in code  # line plot path


def test_generate_bar_code_from_small_categorical():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())
    data = {"columns": ["category", "value"], "rows": [["A", 3], ["B", 5], ["A", 2]]}
    analysis = tool._analyze_data(data)
    # small row count + categorical -> bar
    assert analysis["suggested_plot_type"] == "bar"
    code = tool._generate_plot_code(data, analysis, title="Bar")
    _assert_common_plot_elements(code)
    assert "groupby(" in code and "kind='bar'" in code


def test_generate_scatter_code_from_two_numeric():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())
    data = {"columns": ["x", "y"], "rows": [[1, 2], [2, 3], [3, 5]]}
    analysis = tool._analyze_data(data)
    # two numeric, no time series -> scatter
    assert analysis["suggested_plot_type"] == "scatter"
    code = tool._generate_plot_code(data, analysis, title="Scatter")
    _assert_common_plot_elements(code)
    assert "ax.scatter(" in code and "np.polyfit" in code  # trend line added


def test_generate_histogram_code_from_single_numeric():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())
    data = {"columns": ["value"], "rows": [[1], [2], [2], [3], [5]]}
    analysis = tool._analyze_data(data)
    assert analysis["suggested_plot_type"] == "histogram"
    code = tool._generate_plot_code(data, analysis, title="Hist")
    _assert_common_plot_elements(code)
    assert ".hist(" in code and "axvline" in code  # mean/median markers


def test_generate_box_code_from_large_categorical():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())
    # many rows + categorical + numeric -> box (per _suggest_plot_type)
    rows = []
    for i in range(30):
        cat = "A" if i % 2 == 0 else "B"
        rows.append([cat, i % 7])
    data = {"columns": ["group", "score"], "rows": rows}
    analysis = tool._analyze_data(data)
    assert analysis["suggested_plot_type"] == "box"
    code = tool._generate_plot_code(data, analysis, title="Box")
    _assert_common_plot_elements(code)
    assert "boxplot(" in code


def test_generate_default_code_when_heatmap_suggested():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())
    # >2 numeric columns -> _suggest_plot_type returns 'heatmap'
    data = {
        "columns": ["n1", "n2", "n3"],
        "rows": [[1, 2, 3], [2, 4, 1], [3, 1, 5]],
    }
    analysis = tool._analyze_data(data)
    assert analysis["suggested_plot_type"] == "heatmap"
    code = tool._generate_plot_code(data, analysis, title="Default")
    _assert_common_plot_elements(code)
    assert "numeric_cols = df.select_dtypes" in code


def test_execute_plot_code_success_creates_file(tmp_path):
    # Fake sandbox writes a PNG file at the path inside code
    sec = FakeSecurityManager()
    tool = gt_mod.GraphingTool(security_manager=sec, output_dir=str(tmp_path))

    # Minimal code that will be parsed by FakeSecurityManager to find the path and create a PNG
    code = "import matplotlib.pyplot as plt\nplt.figure(); plt.savefig('__PLOT_PATH__', dpi=200); result='Plot saved successfully'"

    res = tool._execute_plot_code(code)
    assert res["success"] is True
    assert Path(res["plot_path"]).exists()
    assert Path(res["plot_path"]).suffix == ".png"


def test_execute_plot_code_error_bubbles_as_error(tmp_path):
    sec = FakeSecurityManager(should_raise=True)
    tool = gt_mod.GraphingTool(security_manager=sec, output_dir=str(tmp_path))

    code = "plt.savefig('__PLOT_PATH__')"
    out = tool._execute_plot_code(code)
    assert out["success"] is False
    assert "Sandbox exploded" in out["error"]


def test_generate_plot_code_does_not_replace_data_json_token(tmp_path):
    tool = gt_mod.GraphingTool(
        security_manager=FakeSecurityManager(), output_dir=str(tmp_path)
    )
    data = {
        "columns": ["{data_json}", "v"],
        "rows": [["a", 1], ["b", 2]],
    }
    analysis = tool._analyze_data(data)
    code = tool._generate_plot_code(data, analysis, title="{data_json}")
    assert 'code.replace("{data_json}"' not in code
    assert "json.loads(" in code
    assert "{data_json}" in code


def test_save_plot_and_preview(tmp_path):
    # Create a real small image on disk
    img_path = tmp_path / "plot.png"
    img = Image.new("RGB", (100, 50), (200, 100, 50))
    img.save(img_path, format="PNG")

    tool = gt_mod.GraphingTool(
        security_manager=FakeSecurityManager(), output_dir=str(tmp_path)
    )
    input_data = {"data": {"columns": ["x", "y"], "rows": [[1, 2]]}, "title": "T"}
    analysis = {"suggested_plot_type": "line"}

    meta = tool._save_plot(str(img_path), input_data, analysis)
    assert meta["file_path"] == str(img_path)
    assert meta["dimensions"]["width"] == 100
    assert meta["dimensions"]["height"] == 50
    assert meta["plot_type"] == "line"
    assert meta["data_shape"]["rows"] == 1
    assert meta["title"] == "T"

    assert meta["preview"].startswith("data:image/png;base64,")
    base64.b64decode(meta["preview"].split(",", 1)[1])


def test_generate_preview_handles_errors(tmp_path, monkeypatch):
    tool = gt_mod.GraphingTool(
        security_manager=FakeSecurityManager(), output_dir=str(tmp_path)
    )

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
    tool = gt_mod.GraphingTool(security_manager=sec, output_dir=str(tmp_path))

    payload = {
        "data": {
            "columns": ["year", "value"],
            "rows": [[2020, 1], [2021, 3], [2022, 2]],
        },
        "title": "Demo",
    }

    result = _use(tool, json.dumps(payload))
    j = json.loads(result)
    assert j["status"] == "success"
    assert "plot_metadata" in j
    assert Path(j["plot_metadata"]["file_path"]).exists()
    assert "code_executed" in j
    assert "data_analysis" in j


def test_use_raises_when_execution_fails(tmp_path, caplog):
    sec = FakeSecurityManager(should_raise=True)
    tool = gt_mod.GraphingTool(security_manager=sec, output_dir=str(tmp_path))

    payload = {"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}}
    with caplog.at_level("DEBUG", logger=gt_mod.logger.name):
        with pytest.raises(ToolInvocationError) as info:
            _use(tool, json.dumps(payload))
    # One failure, one report: the raised error, no ERROR record of the tool's own.
    assert not [
        r for r in caplog.records if r.name == gt_mod.logger.name and r.levelno >= 40
    ]
    assert info.value.tool_name == tool.name
    assert "Plot code execution failed" in str(info.value)
    assert "Sandbox exploded" in str(info.value)
    assert "savefig" in info.value.raw_output


def test_input_without_data_is_a_typed_error(tmp_path, caplog):
    # The tool's own rejection (no data to plot) reaches the executor as a
    # ToolInvocationError; the executor renders and audits it, so the tool
    # itself logs nothing and no traceback is emitted.
    tool = gt_mod.GraphingTool(
        security_manager=FakeSecurityManager(), output_dir=str(tmp_path)
    )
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

    tool = gt_mod.GraphingTool(
        security_manager=FakeSecurityManager(), output_dir=str(tmp_path)
    )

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
    import time as _time

    class OverlapCountingSecurityManager(FakeSecurityManager):
        active = 0
        peak = 0

        def sandbox_code_execution(self, code: str, language: str = "python"):
            OverlapCountingSecurityManager.active += 1
            OverlapCountingSecurityManager.peak = max(
                OverlapCountingSecurityManager.peak,
                OverlapCountingSecurityManager.active,
            )
            _time.sleep(0.05)
            try:
                return super().sandbox_code_execution(code, language)
            finally:
                OverlapCountingSecurityManager.active -= 1

    tool = gt_mod.GraphingTool(
        security_manager=OverlapCountingSecurityManager(), output_dir=str(tmp_path)
    )
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}})
    results = await asyncio.gather(
        *(tool.acall(StringInput(input=payload)) for _ in range(4))
    )
    assert all(json.loads(r.render())["status"] == "success" for r in results)
    assert OverlapCountingSecurityManager.peak == 1


@pytest.mark.asyncio
async def test_a_wedged_render_costs_later_renders_a_typed_timeout_not_a_wait(
    tmp_path, restore_settings_singleton
):
    import time as _time

    import fairlib.core.config as config_mod

    config_mod.settings.limits.graphing.render_wait_seconds = 1
    tool = gt_mod.GraphingTool(
        security_manager=FakeSecurityManager(), output_dir=str(tmp_path)
    )
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}})
    # The test stands in for a render that never returns: it holds the point.
    assert gt_mod._PLOT_LOCK.acquire(timeout=1)
    try:
        started = _time.perf_counter()
        # Bounded by the test as well, so a wait that stopped being bounded
        # fails here instead of hanging the run.
        with pytest.raises(ToolInvocationError) as info:
            await asyncio.wait_for(tool.acall(StringInput(input=payload)), 5)
        assert info.value.kind is ToolInvocationError.Kind.TIMEOUT
        assert info.value.tool_name == tool.name
        assert "render_wait_seconds" in str(info.value)
        assert 0.9 < _time.perf_counter() - started < 5
        assert gt_mod._PLOT_LOCK.locked()
    finally:
        gt_mod._PLOT_LOCK.release()
    # Once the point is free again a render goes through: nothing was damaged.
    result = await tool.acall(StringInput(input=payload))
    assert json.loads(result.render())["status"] == "success"
    assert not gt_mod._PLOT_LOCK.locked()


@pytest.mark.asyncio
async def test_the_default_render_wait_is_as_long_as_it_takes(tmp_path):
    import threading

    tool = gt_mod.GraphingTool(
        security_manager=FakeSecurityManager(), output_dir=str(tmp_path)
    )
    payload = json.dumps({"data": {"columns": ["x", "y"], "rows": [[1, 2], [2, 3]]}})
    assert gt_mod._PLOT_LOCK.acquire(timeout=1)
    threading.Timer(0.3, gt_mod._PLOT_LOCK.release).start()
    try:
        result = await tool.acall(StringInput(input=payload))
    finally:
        if gt_mod._PLOT_LOCK.locked():
            gt_mod._PLOT_LOCK.release()
    assert json.loads(result.render())["status"] == "success"


def test_plot_title_is_data_not_source():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())
    hostile = "t'); open('/tmp/pwned','w').write('x'); plt.title('t"
    code = tool._generate_plot_code(
        {"columns": ["x"], "rows": [[1]]},
        {
            "numeric_columns": ["x"],
            "text_columns": [],
            "date_columns": [],
            "column_types": {"x": "number"},
            "has_time_series": False,
            "suggested_plot_type": "histogram",
        },
        hostile,
    )
    assert f"plt.title({hostile!r}" in code
    assert "plt.title('t');" not in code


def test_graphing_tool_respects_path_capability(tmp_path):
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.modules.security.basic_security_manager import BasicSecurityManager

    out = tmp_path / "plots"
    ok = tmp_path / "allowed"
    ok.mkdir()
    bag = CapabilityBag.from_grants(
        tools=["graphing_tool", "filesystem_write"],
        path_prefixes=[str(ok)],
    )
    sec = BasicSecurityManager(capability_bag=bag)
    with pytest.raises(ToolInvocationError) as ei:
        gt_mod.GraphingTool(security_manager=sec, output_dir=str(out))
    assert ei.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
    assert not out.exists()


def test_generated_plot_code_does_not_import_seaborn():
    tool = gt_mod.GraphingTool(security_manager=FakeSecurityManager())
    code = tool._generate_plot_code(
        {"columns": ["x"], "rows": [[1]]},
        {
            "numeric_columns": ["x"],
            "text_columns": [],
            "date_columns": [],
            "column_types": {"x": "number"},
            "has_time_series": False,
            "suggested_plot_type": "histogram",
        },
        "t",
    )
    assert "import seaborn" not in code


def test_embedded_plot_path_token_is_not_rewritten(tmp_path):
    sec = FakeSecurityManager()
    tool = gt_mod.GraphingTool(security_manager=sec, output_dir=str(tmp_path))
    data = {"columns": ["x"], "rows": [["__PLOT_PATH__"]]}
    analysis = {
        "numeric_columns": [],
        "text_columns": ["x"],
        "date_columns": [],
        "column_types": {"x": "text"},
        "has_time_series": False,
        "suggested_plot_type": "bar",
    }
    code = tool._generate_plot_code(data, analysis, "t")
    tool._execute_plot_code_locked(code)
    rendered = sec.calls[0][0]
    assert rendered.count("__PLOT_PATH__") == 1
    assert "savefig(" in rendered
    assert (
        "__PLOT_PATH__"
        not in [line for line in rendered.splitlines() if "savefig(" in line][0]
    )
