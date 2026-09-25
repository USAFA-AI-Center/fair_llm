"""GraphingTool: plots structured data in a child process and saves the PNG.

The data is classified here, in the agent's process, and the figure is drawn
in a child the security manager bound for the dispatch runs. A template plot
is fairlib's own code: render_template in graphing_render draws it at the
bounded level from the plot type, the data, the column names and the title,
all passed as JSON data and never as source text. Plot code a language model
writes, when the caller asks for a styled plot with instructions, runs through
the manager's asandbox_code_execution at the isolated level, with the data,
the column names and the title bound as globals. Either way the PNG comes
back from the child as an artifact, and this process checks its header, its
size in pixels and its chunks without decoding it, asks the manager for the
path grant, and writes it under output_dir.
"""

import asyncio
import base64
import io
import json
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image

from fairlib.core.errors import (
    CapabilityDeniedError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.limits import bounded, exception_text, limit
from fairlib.core.log import get_logger
from fairlib.core.sandbox import BoundedResult, IsolationLevel, JsonValue
from fairlib.core.security_context import current_security_manager
from fairlib.modules.action.tools.graphing_render import DPI, PLOT_FILE

logger = get_logger(__name__)

# Renders take one process-wide serialization point, one child render at a
# time; limits.graphing.render_wait_seconds bounds the wait. With the shipped
# values (no wait bound and no wall-clock bound) a render that never ends
# holds every later render in this process, so set a wall clock where a
# model's plot code can loop.
_PLOT_LOCK = threading.Lock()

_RENDER_ENTRY_POINT = "fairlib.modules.action.tools.graphing_render:render_template"
"""The shipped data-only entry point that draws a template plot."""

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_FAILURE_TEXT_CHARS = 400

_MAX_PLOT_PIXELS = 25_000_000
"""The most pixels a plot from the child may hold, checked from its header.

The PNG is decoded in this process for its preview, and a small, highly
compressed file can claim a huge image, so a plot over this is refused
before any of it is decoded. A 36 by 24 inch figure at the DPI the plot
is saved at fits beneath it."""

_MODEL_CODE_HEADER = 'import matplotlib\nmatplotlib.use("Agg")\n'
"""Placed before the model's plot code: no display exists in the child."""

_MODEL_CODE_TRAILER = f"""
import matplotlib.pyplot as _fairlib_plt
if _fairlib_plt.get_fignums():
    _fairlib_plt.savefig({PLOT_FILE!r}, dpi={DPI}, bbox_inches="tight")
    _fairlib_plt.close("all")
"""
"""Placed after the model's plot code: saves the figure it drew as PLOT_FILE,
at the DPI a template plot is saved at."""

# Errors of the render seam a dispatch boundary routes by type: they pass
# through unwrapped, so the executor audits a denial and classifies a bound.
_SEAM_ERRORS = (
    CapabilityDeniedError,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ToolInvocationError,
)


class GraphingTool(AbstractTool):
    """
    Plots structured data in a child process and returns metadata for the saved PNG.

    The tool renders through the security manager bound for the dispatch
    (the executor binds its own), and raises SandboxUnavailableError when
    none is bound. A template plot runs at the bounded level; plot code a
    model writes for instructions runs at the isolated level. The data,
    the column names and the title reach the child as data, never as
    source text. The bounded level runs only on Linux, so the tool raises
    SandboxUnavailableError on macOS and Windows; a styled plot also needs
    the isolated level, which runs on Linux x86_64 with Landlock ABI 4 or
    later and seccomp, and raises SandboxUnavailableError elsewhere.

    The errors of the child run pass through as the manager raised them:
    ResourceBoundExceededError when a bound stopped the render,
    SandboxWorkerError when the child failed outside the plotting, and
    CapabilityDeniedError when the bag does not grant the output path.
    Every other failure is a ToolInvocationError carrying the tool name:
    input with no plottable data, plotting that raised in the child or
    produced no PNG, a PNG that does not check out or holds more than
    _MAX_PLOT_PIXELS pixels (raw_output carries the model's code when there
    was any), or any other error on the render path, wrapped.
    """

    name = "graphing_tool"
    description = (
        "Draws a chart from a table of data, saves it as a PNG file, and returns "
        "the file path and the chart's metadata as JSON. The input is a JSON "
        "object. Its data key holds the table as an object with a columns key "
        "(a list of column names) and a rows key (a list of rows, each a list "
        "with one value per column); a list of objects, one per row, or an "
        "object of equal-length lists, one per column, is accepted as well. An "
        "optional title key sets the chart title. Without an instructions key "
        "the tool picks a standard chart for the data. An optional "
        "instructions key asks for a styled chart in plain words (chart type, "
        "colors, line styles, labels); the tool then writes plotting code for "
        "those instructions and runs it in an isolated sandbox."
    )
    # Input is a free-text/JSON blob the tool parses itself.
    input_schema = StringInput
    output_schema = TextResult
    # Writes plot files to the output directory, so local mutation is the
    # binding class even though it also calls the LLM.
    side_effect = SideEffect.MUTATING
    required_capability = "filesystem_write"

    def __init__(
        self,
        llm: Optional[AbstractChatModel] = None,
        output_dir: str = "./outputs",
        allowed_libraries: Optional[List[str]] = None,
    ) -> None:
        """
        Args:
            llm: Optional LLM for instruction-driven plot code.
            output_dir: Directory to save generated plots.
            allowed_libraries: Python libraries the prompt tells the model its
                plot code may use. The list is prompt text and is not enforced;
                the isolated child is what bounds the code, whatever it imports.
        """
        self.llm = llm
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.allowed_libraries = allowed_libraries or [
            "matplotlib",
            "numpy",
            "pandas",
            "datetime",
        ]

        logger.info(
            f"GraphingTool initialized with output directory: {self.output_dir}"
        )

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        """Render the plot for the input and return the JSON metadata as a TextResult.

        The parsing, the pandas analysis and the language model call run on
        a thread; the child runs are awaited on the loop, where the manager
        emits their BoundedRunEvent.

        Raises:
            SandboxUnavailableError: No security manager is bound, or it
                cannot run the child the plot needs on this host.
            CapabilityDeniedError: The manager's capability bag does not
                grant the path the plot is written to.
            ResourceBoundExceededError: A compute bound stopped the child.
            SandboxWorkerError: The child failed outside the plotting.
            ToolInvocationError: No plottable data, plotting that failed in
                the child, a PNG that does not check out, or any other
                failure on the render path.
        """
        manager = current_security_manager()
        if manager is None:
            raise SandboxUnavailableError(
                f"{self.name} draws its plots in a child process through the "
                "security manager the executor binds, and none is bound. Build "
                "the agent's executor with one: ToolExecutor(registry, "
                "BasicSecurityManager.from_settings(settings)).",
                required=IsolationLevel.BOUNDED,
                available=(),
            )
        try:
            return TextResult(result=await self._render(manager, tool_input.input))
        except _SEAM_ERRORS:
            raise
        except Exception as e:
            raise ToolInvocationError.wrap(self.name, e) from e

    async def _render(self, manager: AbstractSecurityManager, tool_input: str) -> str:
        """Parse, classify, draw in a child, write the PNG, and describe the result.

        Args:
            manager: The security manager that runs the child.
            tool_input: JSON string containing:
                - data: The structured data to plot
                - plot_type: Optional plot type hint
                - title: Optional plot title
                - instructions: Optional specific plotting instructions

        Returns:
            JSON string with plot metadata and file path.
        """
        input_data = await asyncio.to_thread(self._parse_input, tool_input)
        data = input_data["data"]
        data_analysis = await asyncio.to_thread(self._analyze_data, data)
        instructions = input_data.get("instructions", "")
        title = input_data.get("title", "Data Visualization")
        if type(title) is not str:
            title = str(title)

        code: Optional[str] = None
        if self.llm and instructions:
            code = await asyncio.to_thread(
                self._plot_code_from_llm, data, data_analysis, instructions, title
            )
            model_code = code
            result = await self._serialized(
                lambda: manager.asandbox_code_execution(
                    _MODEL_CODE_HEADER + model_code + _MODEL_CODE_TRAILER,
                    bindings={
                        "data": {"columns": data["columns"], "rows": data["rows"]},
                        "columns": data["columns"],
                        "title": title,
                    },
                )
            )
        else:
            arguments = self._template_arguments(data, data_analysis, title)
            result = await self._serialized(
                lambda: manager.arun_bounded(
                    _RENDER_ENTRY_POINT, arguments, required=IsolationLevel.BOUNDED
                )
            )

        png = self._plot_bytes(result, code)
        size = await asyncio.to_thread(self._checked_size, png, code)
        plot_path = self._plot_path()
        manager.check_path_capability(str(plot_path.resolve()))
        plot_metadata = await asyncio.to_thread(
            self._save_plot, plot_path, png, size, input_data, data_analysis
        )
        report: Dict[str, Any] = {
            "status": "success",
            "plot_metadata": plot_metadata,
            "renderer": "model_code" if code is not None else "template",
            "data_analysis": data_analysis,
        }
        if code is not None:
            report["code_executed"] = code
        elif result.completed:
            report["rendered"] = result.value
        return json.dumps(report, indent=2)

    def _parse_input(self, tool_input: str) -> Dict[str, Any]:
        """Parse the input and normalize its data to the columns and rows form."""
        try:
            parsed = json.loads(tool_input)
        except json.JSONDecodeError:
            parsed = None

        # Only a JSON object can carry data; anything else is a bare
        # instruction with none.
        data: Dict[str, Any] = (
            parsed if isinstance(parsed, dict) else {"instructions": tool_input}
        )

        if "data" not in data:
            # WebDataExtractor output: use its first dataset.
            if "columns" in data and "rows" in data:
                data["data"] = {"columns": data["columns"], "rows": data["rows"]}
            elif "extracted_data" in data and data["extracted_data"]:
                extracted = data["extracted_data"][0]
                data["data"] = {
                    "columns": extracted["columns"],
                    "rows": extracted["rows"],
                }
            else:
                raise ToolInvocationError(
                    'No data provided for plotting: put the table under a "data" '
                    'key, as {"data": {"columns": [...], "rows": [[...], ...]}}.',
                    tool_name=self.name,
                )
        else:
            data_content = data["data"]

            if isinstance(data_content, dict):
                if "columns" not in data_content or "rows" not in data_content:
                    converted_data = self._convert_to_standard_format(data_content)
                    data["data"] = converted_data

        table = data["data"]
        if isinstance(table, dict) and isinstance(table.get("columns"), list):
            columns = table["columns"]
            rows = table.get("rows")
            # Rows given as records become lists in column order.
            if (
                isinstance(rows, list)
                and rows
                and all(isinstance(r, dict) for r in rows)
            ):
                table["rows"] = [[row.get(name) for name in columns] for row in rows]
        return data

    def _convert_to_standard_format(
        self, data_content: Dict[str, Any] | List[Any]
    ) -> Dict[str, Any]:
        """Convert parallel arrays, a list of records, or x/y keys to columns and rows."""

        # Parallel arrays, one per dimension (e.g. months and anomalies).
        if isinstance(data_content, dict) and all(
            isinstance(v, list) for v in data_content.values()
        ):
            keys = list(data_content.keys())
            if len(keys) >= 2:
                x_key = keys[0]
                y_key = keys[1]
                x_values = data_content[x_key]
                y_values = data_content[y_key]
                min_len = min(len(x_values), len(y_values))
                return {
                    "columns": [x_key, y_key],
                    "rows": [[x_values[i], y_values[i]] for i in range(min_len)],
                }

        # A list of records.
        elif (
            isinstance(data_content, list)
            and data_content
            and isinstance(data_content[0], dict)
        ):
            columns = list(data_content[0].keys())
            rows = [[item.get(col) for col in columns] for item in data_content]
            return {"columns": columns, "rows": rows}

        # Explicit x and y keys.
        elif (
            isinstance(data_content, dict)
            and "x" in data_content
            and "y" in data_content
        ):
            return {
                "columns": ["x", "y"],
                "rows": [[x, y] for x, y in zip(data_content["x"], data_content["y"])],
            }

        raise ToolInvocationError(
            f"Unable to convert data format. Expected format: "
            f"{{'columns': ['col1', 'col2'], 'rows': [[val1, val2], ...]}}. "
            f"Got type={type(data_content).__name__}, keys={getattr(data_content, 'keys', lambda: [])()}",
            tool_name=self.name,
        )

    def _analyze_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Classify each column and suggest a plot type."""
        columns = data.get("columns", [])
        rows = data.get("rows", [])

        if not columns or not rows:
            raise ToolInvocationError("Empty data provided", tool_name=self.name)

        df = pd.DataFrame(rows, columns=columns)

        analysis = {
            "num_columns": len(columns),
            "num_rows": len(rows),
            "column_types": {},
            "suggested_plot_type": "line",
            "has_time_series": False,
            "has_categories": False,
            "numeric_columns": [],
            "date_columns": [],
            "text_columns": [],
        }

        for col in columns:
            column = df[col]
            if not isinstance(column, pd.Series):
                # A repeated name selects a frame of columns, which has no
                # single type to classify.
                raise ToolInvocationError(
                    f"Column name {col!r} appears more than once",
                    tool_name=self.name,
                )
            sample_values = column.dropna().head(10)

            if self._is_date_column(col, sample_values):
                analysis["date_columns"].append(col)
                analysis["has_time_series"] = True
                analysis["column_types"][col] = "date"
            # Month names are text that stands for time.
            elif self._is_month_column(col, sample_values):
                analysis["date_columns"].append(col)
                analysis["has_time_series"] = True
                analysis["column_types"][col] = "month"
            elif pd.api.types.is_numeric_dtype(column):
                analysis["numeric_columns"].append(col)
                analysis["column_types"][col] = "numeric"
            else:
                analysis["text_columns"].append(col)
                analysis["column_types"][col] = "text"
                if column.nunique() < len(df) * 0.5:
                    analysis["has_categories"] = True

        analysis["suggested_plot_type"] = self._suggest_plot_type(analysis, df)

        return analysis

    def _is_month_column(self, col_name: str, values: pd.Series) -> bool:
        """Check if a column is named or filled with month names."""
        months = [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ]

        if "month" in col_name.lower():
            return True

        try:
            values_lower = values.astype(str).str.lower()
            if all(v in months for v in values_lower):
                return True
        except Exception:
            pass

        return False

    def _is_date_column(self, col_name: str, values: pd.Series) -> bool:
        date_keywords = ["date", "time", "year", "month", "day", "timestamp"]
        if any(keyword in col_name.lower() for keyword in date_keywords):
            return True

        s = values.astype(str).dropna()

        if not s.empty and s.str.fullmatch(r"\d{4}").all():
            year = pd.to_numeric(s, errors="coerce")
            # A series converts to a series; any other shape is not a year column.
            if not isinstance(year, pd.Series):
                return False
            return year.between(1900, 2100).all()

        try:
            parsed = pd.to_datetime(s, format="mixed", errors="coerce")
        except TypeError:
            parsed = pd.to_datetime(s, errors="coerce")

        return parsed.notna().mean() >= 0.8

    def _suggest_plot_type(self, analysis: Dict[str, Any], df: pd.DataFrame) -> str:
        """Pick a plot type from the column classification."""
        num_numeric = len(analysis["numeric_columns"])
        _num_date = len(analysis["date_columns"])
        num_text = len(analysis["text_columns"])
        num_rows = analysis["num_rows"]

        if analysis["has_time_series"] and num_numeric >= 1:
            return "line"

        elif analysis["has_categories"] and num_numeric >= 1:
            if num_rows < 20:
                return "bar"
            else:
                return "box"

        elif num_numeric == 2 and not analysis["has_time_series"]:
            return "scatter"

        elif num_numeric == 1 and num_text == 0:
            return "histogram"

        elif num_numeric > 2:
            return "heatmap"

        else:
            return "bar"

    def _template_arguments(
        self, data: Dict[str, Any], analysis: Dict[str, Any], title: str
    ) -> Dict[str, JsonValue]:
        """The JSON arguments render_template draws a template plot from."""
        date_columns = analysis["date_columns"]
        date_column = date_columns[0] if date_columns else None
        return {
            "plot_type": analysis["suggested_plot_type"],
            "columns": data["columns"],
            "rows": data["rows"],
            "title": title,
            "date_column": date_column,
            "date_kind": (
                analysis["column_types"].get(date_column)
                if date_column is not None
                else None
            ),
            "numeric_columns": list(analysis["numeric_columns"]),
            "text_columns": list(analysis["text_columns"]),
        }

    def _plot_code_from_llm(
        self,
        data: Dict[str, Any],
        analysis: Dict[str, Any],
        instructions: str,
        title: str,
    ) -> str:
        """Ask the LLM for plotting code that follows the instructions.

        The prompt shows the model the columns and a few rows as prompt
        text; the code it writes reads the data and the title from the
        globals it runs with, so nothing is formatted into the source here.
        The model's code is returned as it wrote it, fences removed.
        """

        from fairlib import Message

        llm = self.llm
        if llm is None:
            raise ToolInvocationError(
                "Instruction-driven plot code needs a language model, and this "
                "tool was built without one",
                tool_name=self.name,
            )

        prompt = f"""
Generate Python code to create a data visualization based on the following:

Data structure:
- Columns: {data["columns"]}
- Number of rows: {len(data["rows"])}
- Sample rows: {data["rows"][:3]}

Data analysis:
{json.dumps(analysis, indent=2)}

User instructions: {instructions}
Plot title: {title}

The code runs with these globals already defined:
- data: a dict with "columns" (the column names) and "rows" (a list of rows)
- columns: the column names
- title: the plot title

Requirements:
1. Use only these libraries: {self.allowed_libraries}
2. Build the DataFrame with pd.DataFrame(data["rows"], columns=data["columns"])
3. Create a high-quality, publication-ready plot on one matplotlib figure
4. Include proper labels, the title from the title variable, and a legend
5. Use appropriate plot type for the data
6. Do not save or show the figure; it is saved for you

Generate only the Python code, no explanations:
"""

        response = llm.chat([Message(role="system", content=prompt)])

        code = response.strip()
        if code.startswith("```python"):
            code = code[9:]
        if code.startswith("```"):
            code = code[3:]
        if code.endswith("```"):
            code = code[:-3]
        return code

    async def _serialized(
        self, run: Callable[[], Awaitable[BoundedResult]]
    ) -> BoundedResult:
        """Run one child render under the process-wide plot serialization point.

        limits.graphing.render_wait_seconds bounds how long a render waits
        for the point before it fails with a typed timeout (0 waits as long
        as it takes). The wait happens on a thread, so the loop stays free;
        a cancelled wait releases the point once the thread takes it.

        Raises:
            ToolInvocationError: kind TIMEOUT when the wait expires.
        """
        wait = limit("limits", "graphing", "render_wait_seconds")
        acquiring = asyncio.ensure_future(
            asyncio.to_thread(_PLOT_LOCK.acquire, True, wait if wait > 0 else -1)
        )
        try:
            acquired = await asyncio.shield(acquiring)
        except asyncio.CancelledError:
            acquiring.add_done_callback(_release_if_taken)
            raise
        if not acquired:
            raise ToolInvocationError(
                "another render has held the plot serialization point for over "
                f"{wait} seconds (limits.graphing.render_wait_seconds)",
                tool_name=self.name,
                kind=ToolInvocationError.Kind.TIMEOUT,
            )
        try:
            return await run()
        finally:
            _PLOT_LOCK.release()

    def _plot_bytes(self, result: BoundedResult, code: Optional[str]) -> bytes:
        """The PNG the child produced, or the typed failure that says why there is none."""
        if not result.completed and result.raised is not None:
            raise ToolInvocationError(
                "Plot code execution failed: "
                f"{result.raised.type_name}: {result.raised.text}",
                tool_name=self.name,
                raw_output=code,
            )
        png = result.artifacts.get(PLOT_FILE)
        if png is None:
            raise ToolInvocationError(
                "Plot code execution failed: the plot code ran and saved no "
                f"{PLOT_FILE}. Its output ends: "
                f"{bounded(result.stderr[-_FAILURE_TEXT_CHARS:], _FAILURE_TEXT_CHARS)}",
                tool_name=self.name,
                raw_output=code,
            )
        if not png.startswith(_PNG_MAGIC):
            raise ToolInvocationError(
                f"Plot code execution failed: the {PLOT_FILE} it saved is not a PNG.",
                tool_name=self.name,
                raw_output=code,
            )
        return png

    def _checked_size(self, png: bytes, code: Optional[str]) -> Tuple[int, int]:
        """The width and height of the PNG, once it checks out; refused otherwise.

        Read from the header and the chunks, before anything is written and
        without decoding the pixels: the size is held to _MAX_PLOT_PIXELS,
        and every chunk must be whole with a matching checksum.
        """
        try:
            with Image.open(io.BytesIO(png), formats=["PNG"]) as img:
                width, height = img.size
                if width * height > _MAX_PLOT_PIXELS:
                    raise ToolInvocationError(
                        f"Plot code execution failed: the {PLOT_FILE} it saved is "
                        f"{width} by {height}, more than the {_MAX_PLOT_PIXELS} "
                        "pixels a plot may hold.",
                        tool_name=self.name,
                        raw_output=code,
                    )
                img.verify()
        except ToolInvocationError:
            raise
        except Exception as exc:
            raise ToolInvocationError(
                f"Plot code execution failed: the {PLOT_FILE} it saved is not a "
                f"PNG that can be read: {exception_text(exc)}",
                tool_name=self.name,
                raw_output=code,
            ) from exc
        return width, height

    def _plot_path(self) -> Path:
        """A fresh file path under output_dir; two renders in one second never share one."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.output_dir / f"plot_{timestamp}_{uuid.uuid4().hex[:8]}.png"

    def _save_plot(
        self,
        plot_path: Path,
        png: bytes,
        size: Tuple[int, int],
        input_data: Dict[str, Any],
        analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Write the checked PNG and describe it: path, size, dimensions, type, and a preview."""
        plot_path.write_bytes(png)
        file_size = plot_path.stat().st_size
        width, height = size

        metadata = {
            "file_path": str(plot_path),
            "file_name": plot_path.name,
            "file_size_bytes": file_size,
            "dimensions": {"width": width, "height": height},
            "plot_type": analysis["suggested_plot_type"],
            "data_shape": {
                "columns": len(input_data["data"]["columns"]),
                "rows": len(input_data["data"]["rows"]),
            },
            "creation_time": datetime.now().isoformat(),
            "title": input_data.get("title", "Data Visualization"),
        }

        metadata["preview"] = self._generate_preview(str(plot_path))

        logger.info(f"Plot saved successfully: {plot_path}")

        return metadata

    def _generate_preview(
        self, plot_path: str, max_size: Tuple[int, int] = (200, 200)
    ) -> str:
        """A base64 PNG thumbnail of the plot as a data URL, or empty on failure."""
        try:
            with Image.open(plot_path) as img:
                img.thumbnail(max_size)

                buffer = io.BytesIO()
                img.save(buffer, format="PNG")
                img_str = base64.b64encode(buffer.getvalue()).decode()

                return f"data:image/png;base64,{img_str}"
        except Exception as e:
            logger.error(f"Failed to generate preview: {exception_text(e)}")
            return ""


def _release_if_taken(acquiring: "asyncio.Future[bool]") -> None:
    """Release the plot point a cancelled wait took after its caller left."""
    if acquiring.cancelled() or acquiring.exception() is not None:
        return
    if acquiring.result():
        _PLOT_LOCK.release()
