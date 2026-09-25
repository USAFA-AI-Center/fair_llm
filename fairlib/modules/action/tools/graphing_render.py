"""The entry point that draws GraphingTool's template plots in a bounded child.

GraphingTool classifies the data in the agent's process and hands the plot
type, the data, the column names and the title to render_template as plain
JSON arguments. Nothing here builds source text: every value, however it is
quoted or escaped, reaches matplotlib as data and is drawn as the literal
text it is. Math text is off for every text of the figure, so a dollar sign
is a dollar sign, and the legend is given its labels by hand, so a column
whose name starts with an underscore keeps its entry. The figure is saved
as plot.png in the child's working directory, which the bounded run
returns as an artifact, and the value is the title, the axis labels, the
tick labels and the legend entries read back from the drawn figure.

The code here is fairlib's own and trusted, so it runs at the bounded level;
plot code a model writes goes through sandbox_code_execution instead.
"""

from typing import Any, Optional

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import type_name
from fairlib.core.sandbox import JsonValue, bounded_entry_point

__all__ = ["DPI", "PLOT_FILE", "render_template"]

PLOT_FILE = "plot.png"
"""The file name the rendered figure is saved under in the working directory."""

DPI = 150
"""The resolution every plot is saved at, template or model-written."""

_PLOT_TYPES = ("line", "bar", "scatter", "histogram", "box")
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_STYLE = "seaborn-v0_8-darkgrid"
_FIGURE_SIZE = (12, 8)
_MANY_BARS = 10


def _require(value: object, kind: type, name: str) -> None:
    if type(value) is not kind:
        raise ConfigurationError(
            f"render_template takes {name} as a {kind.__name__}, not a "
            f"{type_name(value)}."
        )


def _label(value: JsonValue) -> str:
    """The text a column name is drawn as: the name itself, never re-quoted."""
    return value if type(value) is str else str(value)


def _line(
    ax: Any,
    fig: Any,
    df: Any,
    date_column: Optional[JsonValue],
    date_kind: Optional[str],
    numeric: list[JsonValue],
) -> None:
    month = date_column is not None and date_kind == "month"
    x_labels = None
    if date_column is None:
        x_data = range(len(df))
    elif month:
        if df[date_column].iloc[0] in _MONTHS:
            order = {name: index for index, name in enumerate(_MONTHS)}
            df = df.assign(_month_order=df[date_column].map(order))
            df = df.sort_values("_month_order")
        x_data = range(len(df))
        x_labels = [_label(value) for value in df[date_column]]
    else:
        import pandas as pd

        try:
            converted = pd.to_datetime(df[date_column])
        except (TypeError, ValueError):
            converted = pd.to_numeric(df[date_column], errors="coerce")
        df = df.copy()
        df[date_column] = converted
        df = df.sort_values(date_column)
        x_data = df[date_column]
    if len(numeric) == 1:
        y_column = numeric[0]
        values = df[y_column]
        if month:
            ax.plot(x_data, values, marker="o", linewidth=2, markersize=8)
            ax.set_xticks(list(x_data))
            ax.set_xticklabels(x_labels, rotation=45, ha="right")
            for x, y in zip(x_data, values):
                ax.annotate(
                    f"{y:.2f}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                )
        else:
            ax.plot(x_data, values, marker="o", linewidth=2, markersize=6)
        ax.set_xlabel(_label(date_column) if date_column is not None else "Index")
        ax.set_ylabel(_label(y_column))
    else:
        lines = [
            ax.plot(x_data, df[column], marker="o", linewidth=2, markersize=6)[0]
            for column in numeric
        ]
        ax.set_xlabel(_label(date_column) if date_column is not None else "Index")
        # Labels passed with their lines: matplotlib leaves out of a legend
        # it builds itself any label that starts with an underscore.
        ax.legend(lines, [_label(column) for column in numeric], loc="best")
    if date_column is not None and not month:
        fig.autofmt_xdate()
    ax.grid(True, alpha=0.3, linestyle="--")


def _bar(
    ax: Any,
    df: Any,
    columns: list[JsonValue],
    text: list[JsonValue],
    numeric: list[JsonValue],
) -> None:
    ordered = text + numeric or columns
    category = text[0] if text else (ordered[0] if ordered else columns[0])
    if numeric:
        value = numeric[0]
    elif len(ordered) > 1:
        value = ordered[1]
    else:
        value = ordered[0]
    grouped = df.groupby(category)[value].sum().sort_values(ascending=False)
    grouped.plot(kind="bar", ax=ax, color="skyblue", edgecolor="black")
    ax.set_xlabel(_label(category))
    ax.set_ylabel(_label(value))
    if len(grouped) > _MANY_BARS:
        for tick in ax.get_xticklabels():
            tick.set_rotation(45)
            tick.set_horizontalalignment("right")


def _scatter(ax: Any, df: Any, numeric: list[JsonValue]) -> None:
    import numpy as np

    x_column, y_column = numeric[0], numeric[1]
    ax.scatter(
        df[x_column], df[y_column], alpha=0.6, s=50, edgecolor="black", linewidth=0.5
    )
    ax.set_xlabel(_label(x_column))
    ax.set_ylabel(_label(y_column))
    pairs = df[[x_column, y_column]].dropna()
    if len(pairs) >= 2:
        slope, intercept = np.polyfit(pairs[x_column], pairs[y_column], 1)
        xs = pairs[x_column].sort_values()
        ax.plot(xs, slope * xs + intercept, "r--", alpha=0.8, label="Trend line")
        ax.legend()


def _histogram(
    ax: Any, df: Any, columns: list[JsonValue], numeric: list[JsonValue]
) -> None:
    column = numeric[0] if numeric else columns[0]
    df[column].hist(ax=ax, bins=30, alpha=0.7, color="skyblue", edgecolor="black")
    ax.set_xlabel(_label(column))
    ax.set_ylabel("Frequency")
    if numeric:
        mean, median = df[column].mean(), df[column].median()
        ax.axvline(
            mean,
            color="red",
            linestyle="dashed",
            linewidth=2,
            label=f"Mean: {mean:.2f}",
        )
        ax.axvline(
            median,
            color="green",
            linestyle="dashed",
            linewidth=2,
            label=f"Median: {median:.2f}",
        )
        ax.legend()


def _box(
    ax: Any, fig: Any, df: Any, text: list[JsonValue], numeric: list[JsonValue]
) -> None:
    if text and numeric:
        df.boxplot(column=numeric, by=text[0], ax=ax)
        ax.set_xlabel(_label(text[0]))
        fig.suptitle("")
    elif numeric:
        df[numeric].boxplot(ax=ax)
    else:
        _default(ax, df)


def _default(ax: Any, df: Any) -> None:
    import numpy as np

    numbers = df.select_dtypes(include=[np.number]).columns
    if len(numbers) > 0:
        df[numbers[0]].plot(ax=ax, kind="line", marker="o")
    else:
        df.iloc[:, 0].value_counts().plot(kind="bar", ax=ax)


@bounded_entry_point
def render_template(
    plot_type: str,
    columns: list[JsonValue],
    rows: list[JsonValue],
    title: str,
    date_column: Optional[JsonValue] = None,
    date_kind: Optional[str] = None,
    numeric_columns: Optional[list[JsonValue]] = None,
    text_columns: Optional[list[JsonValue]] = None,
) -> dict[str, JsonValue]:
    """Draw one template plot, save it as plot.png, and report its texts.

    Every argument is data: the column names and the title are drawn as
    the literal text they are. The returned value holds the title, the
    axis labels, the tick labels and the legend entries as drawn.
    """
    _require(plot_type, str, "plot_type")
    _require(columns, list, "columns")
    _require(rows, list, "rows")
    _require(title, str, "title")
    numeric = list(numeric_columns or [])
    text = list(text_columns or [])
    if not columns:
        raise ConfigurationError("render_template needs at least one column.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    if _STYLE in plt.style.available:
        plt.style.use(_STYLE)
    plt.rcParams["font.size"] = 12
    plt.rcParams["text.parse_math"] = False
    names: Any = list(columns)
    df = pd.DataFrame(rows, columns=names)
    fig, ax = plt.subplots(1, 1, figsize=_FIGURE_SIZE)
    kind = plot_type if plot_type in _PLOT_TYPES else ""
    if kind == "line":
        _line(ax, fig, df, date_column, date_kind, numeric)
    elif kind == "bar":
        _bar(ax, df, columns, text, numeric)
    elif kind == "scatter" and len(numeric) >= 2:
        _scatter(ax, df, numeric)
    elif kind == "histogram":
        _histogram(ax, df, columns, numeric)
    elif kind == "box":
        _box(ax, fig, df, text, numeric)
    else:
        _default(ax, df)
    ax.set_title(title, fontsize=16, fontweight="bold", pad=20)
    ax.set_xlabel(ax.get_xlabel() or "X-axis", fontsize=14)
    ax.set_ylabel(ax.get_ylabel() or "Y-axis", fontsize=14)
    fig.tight_layout()
    fig.savefig(PLOT_FILE, dpi=DPI, bbox_inches="tight")
    legend = ax.get_legend()
    drawn: dict[str, JsonValue] = {
        "title": ax.get_title(),
        "xlabel": ax.get_xlabel(),
        "ylabel": ax.get_ylabel(),
        "xticklabels": [tick.get_text() for tick in ax.get_xticklabels()],
        "legend": [] if legend is None else [t.get_text() for t in legend.get_texts()],
    }
    plt.close(fig)
    return drawn
