"""Module for visualizing LLM performance."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from brokenaxes import brokenaxes
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from pandas.io.formats.style import Styler
from plotly.subplots import make_subplots

from mdner_llm.visualization.export import save_figure
from mdner_llm.visualization.theme import apply_journal_theme, generate_palette

HEATMAP_COLORS = ["#e6edf6", "#42689c"]
# Cold colors for the LLMs (warm colors are for the GLiNER models, see
# FAMILY_PALETTE): blue to turquoise for frontier LLMs, mauve for lightweight ones.
LLM_PALETTE = {
    "anthropic/claude-fable-5.2": "#8fcbd8",
    "google/gemini-4-neon": "#87c1d5",
    "openai/gpt-6.3-astra": "#a6c3de",
    "moonshotai/kimi-k3.1-pro": "#5f98a6",
    "z-ai/glm-5.4": "#88a0ce",
    "amazon/ergo-1.0": "#5b78bc",
    "deepseek/deepseek-v4.1-flash-1214": "#42689c",
    "mistralai/mistral-large-4-0": "#92a2b1",
    "openai/gpt-6.1-terra": "#8accc0",
    "google/gemma-4-31b-it": "#c9aee6",
    "openai/gpt-oss-20b": "#9b74cc",
    "qwen/qwen4-35b-a3b": "#6a4699",
}
# Horizontal legend centered above the plot
LEGEND_STYLE = {"orientation": "h", "x": 0.5, "xanchor": "center", "yanchor": "bottom"}
# Matplotlib look of the Plotly figures: Arial (Liberation Sans on Linux), sizes
# of the Plotly figures converted from pixels to points (1 px = 0.72 pt)
PLOTLY_LIKE_STYLE = {
    "font.family": ["Liberation Sans"],
    "font.size": 11.5,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 10,
    "xtick.direction": "out",
    "ytick.direction": "out",
}
# Families of the consensus figure, from top to bottom
FAMILY_COLORS = {
    "Small LLM (single run)": "#d8c4e9",
    "Consensus of small LLMs": "#9f7fc4",
    "Frontier LLM": "#42689c",
}
# Titles that cannot be derived from the metric name
METRIC_TITLES = {
    "correct_format_(%)": "Correct format<br>(%)",
    "hallucinations_(%)": "Hallucinations<br>(%)",
    "cost_total_($)": "Total cost",
    "inference_time_total_(s)": "Total time",
}


def load_results(file_path_or_df: str | pd.DataFrame) -> pd.DataFrame:
    """Read the results from a CSV file, unless they are already loaded.

    Returns
    -------
    pd.DataFrame
        Evaluation results.
    """
    if isinstance(file_path_or_df, str):
        return pd.read_csv(file_path_or_df)
    return file_path_or_df


def format_score(score: float, best_score: float | None = None) -> str:
    """Format a score with 2 decimals, in bold when it is the best one.

    Returns
    -------
    str
        Formatted score, as HTML.
    """
    text = f"{score:.2f}"
    return f"<b>{text}</b>" if round(score, 2) == best_score else text


def label_strategies(
    results: pd.DataFrame,
    instructor_labels: tuple[str, str],
    guideline_labels: tuple[str, str],
) -> tuple[pd.Series, pd.Series]:
    """Label the use of Instructor and of the guidelines in each row.

    Labels are given as (without, with).

    Returns
    -------
    tuple[pd.Series, pd.Series]
        Instructor labels and guideline labels.
    """
    with_instructor = results["framework"].str.lower().str.contains("instructor")
    with_guideline = results["with_guideline"].astype(bool)
    return (
        with_instructor.map({False: instructor_labels[0], True: instructor_labels[1]}),
        with_guideline.map({False: guideline_labels[0], True: guideline_labels[1]}),
    )


def style_table(table: pd.DataFrame, formats: dict[str, str]) -> Styler:
    """Center a table and format its numeric columns.

    Returns
    -------
    Styler
        Formatted table, with "-" for missing values.
    """
    return (
        table.style.format(formats, na_rep="-")
        .set_properties(**{"text-align": "center"})
        .set_table_styles([{"selector": "th", "props": [("text-align", "center")]}])
    )


def build_strategy_heatmap(micro_df: pd.DataFrame, metric: str) -> go.Heatmap:
    """Build the annotated 2x2 heatmap of the mean metric per prompting strategy.

    Returns
    -------
    go.Heatmap
        Rows: without/with Instructor, columns: minimal rules/full guidelines.
    """
    instructor_labels = ("Free text", "With Instructor")
    guideline_labels = ("Minimal rules", "Full guidelines")
    strategy, prompt = label_strategies(micro_df, instructor_labels, guideline_labels)
    summary = micro_df.groupby(
        [strategy.rename("Strategy"), prompt.rename("Prompt")]
    ).agg(
        mean=(metric, "mean"),
        std=(metric, "std"),
        valid=("correct_format_(%)", "mean"),
        hallucinations=("hallucinations_(%)", "mean"),
    )
    # Cell text: mean ± std, then format and hallucinations in small
    summary["label"] = [
        f"<b>{row.mean:.2f}</b>"
        + (f" ± {row.std:.1f}" if pd.notna(row.std) else "")
        + f"<br><span style='font-size:11px'>{row.valid:.0f}% valid · "
        f"{row.hallucinations:.1f}% halluc.</span>"
        for row in summary.itertuples()
    ]
    # Reshape to 2x2 grids
    grid = summary.pivot_table(
        index="Strategy", columns="Prompt", values=["mean", "label"], aggfunc="first"
    )
    means, labels = (
        grid[column].reindex(index=instructor_labels, columns=guideline_labels)
        for column in ("mean", "label")
    )
    # One color scale per heatmap
    return (
        px.imshow(means)
        .data[0]
        .update(
            coloraxis=None,
            colorscale=HEATMAP_COLORS,
            showscale=False,
            text=labels.to_numpy(),
            texttemplate="%{text}",
            textfont_size=20,
            xgap=8,
            ygap=8,
        )
    )


def plot_strategy_heatmaps(
    raw_df: pd.DataFrame,
    metrics: list[str] | None = None,
    model: str | None = None,
    output_path: str | Path | None = None,
) -> go.Figure:
    """Plot the strategy heatmaps of several metrics side by side on one row.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Strategy benchmark results.
    metrics : list[str] | None
        Metric columns to plot, one heatmap each. Defaults to F1, precision, recall.
    model : str | None
        If given, only plot this model; otherwise average over all models.
    output_path : str | Path | None
        If given, save the figure there.

    Returns
    -------
    go.Figure
        One-row Plotly figure with one annotated heatmap per metric.
    """
    metrics = metrics or ["f1", "precision", "recall"]
    micro_df = raw_df[raw_df["category"] == "OVERALL_MICRO"]
    if model is not None:
        micro_df = micro_df[micro_df["name"] == model]
        title = f"<b>Scores of {model}</b>"
    else:
        title = f"<b>Mean Scores of {micro_df['name'].nunique()} models</b>"
    fig = make_subplots(
        rows=1,
        cols=len(metrics),
        shared_yaxes=True,
        horizontal_spacing=0.03,
        subplot_titles=[
            "<b>Micro F1</b>" if metric == "f1" else f"<b>{metric.capitalize()}</b>"
            for metric in metrics
        ],
    )
    for col, metric in enumerate(metrics, start=1):
        fig.add_trace(build_strategy_heatmap(micro_df, metric), row=1, col=col)
    fig.update_xaxes(side="top", showline=False, ticks="")
    fig.update_yaxes(showline=False, ticks="", autorange="reversed")
    # Metric names above the column names
    fig.update_annotations(yshift=30)
    fig.update_layout(
        title=title,
        width=480 * len(metrics),
        height=420,
        template="simple_white",
        margin={"l": 10, "r": 10, "t": 130, "b": 10},
        font_family="Inter, Arial, sans-serif",
    )
    save_figure(fig, output_path)
    return fig


def display_strategies_table(file_path_or_df: str | pd.DataFrame) -> Styler:
    """Build and format a centered ablation summary table for LLM strategies.

    Returns
    -------
    Styler
        A pandas Styler object representing the formatted ablation table.
    """
    results = load_results(file_path_or_df)
    strategy_keys = ["name", "framework", "with_guideline"]
    macro_df = results[results["category"] == "OVERALL_MACRO"].set_index(strategy_keys)
    micro_df = results[results["category"] == "OVERALL_MICRO"]
    instructor, guidelines = label_strategies(micro_df, ("✗", "✓"), ("✗", "✓"))
    table = pd.DataFrame(
        {
            "Model": micro_df["name"],
            "Instructor": instructor,
            "Guidelines": guidelines,
            "Valid Format (%)": micro_df["correct_format_(%)"],
            "Hallucinations (%)": micro_df["hallucinations_(%)"],
            "Precision": micro_df["precision_with_no_hallucination"],
            "Micro F1": micro_df["f1_with_no_hallucination"],
            "Macro F1": micro_df.set_index(strategy_keys).index.map(macro_df["f1"]),
            "Latency by entity (s)": micro_df["inference_time_by_entity_(s)"],
            "Cost by entity ($)": micro_df["cost_by_entity_($)"],
        }
    ).sort_values(["Model", "Instructor", "Guidelines"], ignore_index=True)
    # No decimals for percentages
    formats = {
        column: "{:.0f}" if "%" in column else "{:.2f}" for column in table.columns[3:]
    }
    return style_table(table, formats)


def style_models(
    available_models: list[str], model_groups: dict[str, list[str]] | None
) -> list[tuple[str, str, str | None]]:
    """Give a color to each model, from LLM_PALETTE if there are groups.

    Returns
    -------
    list[tuple[str, str, str | None]]
        (model, color, group) of each available model, in display order.
    """
    if not model_groups:
        colors = generate_palette(len(available_models))
        return [
            (model, color, None)
            for model, color in zip(available_models, colors, strict=True)
        ]
    return [
        (model, LLM_PALETTE[model], group)
        for group, models in model_groups.items()
        for model in models
        if model in available_models
    ]


def add_group_legends(fig: go.Figure, groups: list[str]) -> None:
    """Give each group of bars its own legend row, the first group on top."""
    for rank, group in enumerate(groups):
        legend_id = f"legend{rank + 1}" if rank else "legend"
        fig.update_traces(legend=legend_id, selector={"meta": group})
        fig.layout[legend_id] = {
            **LEGEND_STYLE,
            "y": 1.04 + 0.1 * (len(groups) - rank),
            "font": {"size": 15},
            "title": {"text": f"<b>{group}</b>", "side": "left", "font": {"size": 15}},
        }


def write_names_in_bars(fig: go.Figure, groups: list[str]) -> None:
    """Write model names inside the bars and only keep the groups in the legend."""
    bars = list(fig.data)
    for bar in bars:
        bar.update(offsetgroup=bar.name, showlegend=False)
        # A bar holds one text only: add a second bar on top for the name
        fig.add_bar(
            x=bar.x,
            y=bar.y,
            marker=bar.marker,
            text=[bar.name.split("/")[-1]] * len(bar.x),
            textposition="inside",
            insidetextanchor="start",
            textangle=-90,
            textfont={"size": 14},
            showlegend=False,
            offsetgroup=bar.name,
        )
    for group in groups:
        colors = [bar.marker.color for bar in bars if bar.meta == group]
        fig.add_scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"symbol": "square", "size": 12, "color": colors[len(colors) // 2]},
            name=group,
            showlegend=True,
        )


def plot_benchmark_llm_strategy(
    df: pd.DataFrame,
    human_iaa: float | None,
    metric: str,
    category: str,
    models_to_keep: list[str] | None = None,
    title: str | None = None,
    model_groups: dict[str, list[str]] | None = None,
    *,
    highlight_best: bool = True,
    show_model_names: bool = False,
    output_path: str | Path | None = None,
) -> go.Figure:
    """Plot the performance of different LLM strategies for a given metric.

    Parameters
    ----------
    df : pd.DataFrame
        Strategy benchmark results.
    human_iaa : float | None
        Human inter-annotator agreement, shown as a dashed line.
    metric : str
        Metric column to plot.
    category : str
        Entity category, or "OVERALL_MICRO" / "OVERALL_MACRO".
    models_to_keep : list[str] | None
        Models to plot. Defaults to all models.
    title : str | None
        Figure title.
    model_groups : dict[str, list[str]] | None
        Mapping "group label -> models" (at most 2 groups), with one color
        gradient and one legend row per group. Overrides `models_to_keep`.
    highlight_best : bool
        Write the best score of each strategy in bold.
    show_model_names : bool
        Write model names inside the bars; the legend only shows the groups.
    output_path : str | Path | None
        If given, save the figure there.

    Returns
    -------
    go.Figure
        Grouped bars, one group of bars per strategy.
    """
    data = df[df["category"] == category]
    if model_groups:
        models_to_keep = [model for models in model_groups.values() for model in models]
    if models_to_keep:
        data = data[data["name"].isin(models_to_keep)]
    instructor, guideline = label_strategies(
        data,
        ("No instructor", "With instructor"),
        ("no guideline", "with guideline"),
    )
    strategy = (instructor + "<br>" + guideline).rename("strategy")
    # Rows: strategies, columns: models
    scores = data.pivot_table(index=strategy, columns="name", values=metric)
    best_scores = (
        scores.round(2).max(axis=1) if highlight_best else [None] * len(scores)
    )
    fig = go.Figure()
    for model, color, group in style_models(list(scores.columns), model_groups):
        fig.add_bar(
            x=scores.index,
            y=scores[model],
            name=model,
            meta=group,
            marker={"color": color, "line": {"color": "white", "width": 1}},
            text=list(map(format_score, scores[model], best_scores)),
            textposition="outside",
            textfont={"size": 12 if group else 13},
        )
    if human_iaa is not None:
        fig.add_hline(
            y=human_iaa,
            line={"color": "#555555", "dash": "dash", "width": 1.5},
            annotation_text="Human IAA",
            annotation_position="right",
            annotation_font={"size": 14, "color": "#555555"},
        )
    y_title = metric.split("_")[0].capitalize()
    apply_journal_theme(fig, y_title)
    if y_title == "F1" and category == "OVERALL_MICRO":
        fig.update_yaxes(title_text="Micro F1")
    groups = list(dict.fromkeys(bar.meta for bar in fig.data if bar.meta))
    legend_rows = 0 if show_model_names else len(groups)
    fig.update_layout(
        hovermode=False,
        width=1300,
        height=600,
        bargroupgap=0.08,
        legend={**LEGEND_STYLE, "y": 1.10, "font": {"size": 15}},
        margin={"r": 100, "t": 80 + 45 * legend_rows + (60 if title else 0)},
        title={"text": title, "x": 0.5, "y": 0.98, "yanchor": "top"},
    )
    if show_model_names:
        write_names_in_bars(fig, groups)
    else:
        add_group_legends(fig, groups)
    save_figure(fig, output_path)
    return fig


def format_model_size(size: dict | None) -> str:
    """Format a model size in billions of parameters.

    Returns
    -------
    str
        Total size, with the active one for mixture-of-experts models
        ("816 (42 active)"), or "-" when unknown (e.g. proprietary models).
    """
    if not size or size.get("all") is None:
        return "-"
    if size.get("active") in (None, size["all"]):
        return f"{size['all']:g}"
    return f"{size['all']:g} ({size['active']:g} active)"


def load_models_metadata(metadata_path: str | Path) -> pd.DataFrame:
    """Load model metadata (size, release date, architecture) indexed by model id.

    Returns
    -------
    pd.DataFrame
        One row per model id with "Size (B)", "Release Date" and
        "Architecture" columns.
    """
    models = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    return pd.DataFrame(
        {
            "Size (B)": [format_model_size(model.get("size_in_B")) for model in models],
            "Release Date": [model.get("release_date") or "-" for model in models],
            "Architecture": [model.get("architecture") or "-" for model in models],
        },
        index=[model["id"] for model in models],
    )


def format_mean_std(mean: float, std: float, mean_format: str = "{:.2f}") -> str:
    """Format a mean as "mean ± std", or the mean alone when std is missing.

    Returns
    -------
    str
        Formatted value, "-" when the mean is missing.
    """
    if pd.isna(mean):
        return "-"
    text = mean_format.format(mean)
    return text if pd.isna(std) else f"{text} ± {std:.2f}"


def format_hhmmss(seconds: float) -> str:
    """Format a duration in seconds as "hh:mm:ss".

    Returns
    -------
    str
        Formatted duration, "-" when missing.
    """
    if pd.isna(seconds):
        return "-"
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}:{seconds:02d}"


def to_sortable(column: pd.Series) -> pd.Series:
    """Convert model sizes to numbers ("816 (42 active)" -> 816) to sort them.

    Returns
    -------
    pd.Series
        Numeric sizes, or the column itself for any other column.
    """
    if column.name != "Size (B)":
        return column
    return pd.to_numeric(column.str.split(" ").str[0], errors="coerce")


def display_benchmark_table(
    file_path_or_df: str | pd.DataFrame,
    category: str = "OVERALL_MICRO",
    sort_by: str = "Micro F1",
    *,
    is_ascending: bool = False,
    without_consensus: bool = True,
    target_nb_texts: int = 4000,
    metadata_path: str | Path | None = None,
) -> Styler:
    """Build and format a centered benchmark summary table for LLMs.

    Returns
    -------
    Styler
        A pandas Styler object representing the formatted benchmark table.
    """
    results = load_results(file_path_or_df)
    if without_consensus:
        results = results[~results["name"].str.startswith("consensus_", na=False)]
    results = results.drop_duplicates(subset=["name", "category"], keep="last")
    macro_df = results[results["category"] == "OVERALL_MACRO"].set_index("name")
    cat_df = results[results["category"] == category].join(
        macro_df[["f1", "f1_std"]].add_prefix("macro_"), on="name"
    )
    metadata = load_models_metadata(metadata_path) if metadata_path else {}
    # Extrapolate time and cost to the MDverse corpus
    # Each model is scaled by the number of texts it was run on (e.g. 160).
    scale = target_nb_texts / cat_df["number_of_texts_with_category"]
    time_s, cost = cat_df["inference_time_total_(s)"], cat_df["cost_total_($)"]
    estimation = f"MDverse Inference {{}} Estimation (n = {target_nb_texts})"
    # Displayed column: (source column, format of the mean)
    mean_std_columns = {
        "Number of Predicted Entities": ("number_of_predicted_entities", "{:.0f}"),
        "Valid Format (%)": ("correct_format_(%)", "{:.0f}"),
        "Hallucinations (%)": ("hallucinations_(%)", "{:.0f}"),
        "Precision": ("precision", "{:.2f}"),
        "Recall": ("recall", "{:.2f}"),
        "Micro F1": ("f1", "{:.2f}"),
        "Macro F1": ("macro_f1", "{:.2f}"),
        # Seen: good examples of the prompt, unseen: every other entity
        "Share of good examples in correct predictions (%)": (
            "seen_among_correct_(%)",
            "{:.1f}",
        ),
        "Recall of good examples": ("recall_seen", "{:.2f}"),
        "Recall of entities not in good examples": ("recall_unseen", "{:.2f}"),
        "Share of bad examples in all predictions (%)": (
            "bad_examples_extracted_(%)",
            "{:.1f}",
        ),
    }
    table = pd.DataFrame(
        {
            "Model": cat_df["name"],
            **{
                column: cat_df["name"].map(values).fillna("-")
                for column, values in metadata.items()
            },
            "Number of Runs": cat_df["number_of_runs"],
            "Number of Texts with Category": cat_df["number_of_texts_with_category"],
            **{
                column: cat_df[source]
                for column, (source, _) in mean_std_columns.items()
            },
            "Inference Time (hh:mm:ss)": time_s.map(format_hhmmss),
            "Inference Cost ($)": cost,
            estimation.format("Time"): (time_s * scale).map(format_hhmmss),
            estimation.format("Cost"): cost * scale,
        }
    )
    table = table.sort_values(sort_by, ascending=is_ascending, key=to_sortable)
    # Once sorted, replace numbers by "mean ± std"
    sorted_df = cat_df.loc[table.index]
    for column, (source, mean_format) in mean_std_columns.items():
        table[column] = [
            format_mean_std(mean, std, mean_format)
            for mean, std in zip(
                sorted_df[source], sorted_df[f"{source}_std"], strict=True
            )
        ]
    return style_table(
        table.reset_index(drop=True),
        {"Inference Cost ($)": "{:.2f}", estimation.format("Cost"): "{:.2f}"},
    )


def format_time_label(seconds: float) -> str:
    """Format a duration in seconds as hours and minutes ("1h 5m").

    Returns
    -------
    str
        Formatted duration.
    """
    hours, minutes = int(seconds // 3600), round((seconds % 3600) / 60)
    if hours == 0:
        return f"{minutes}m"
    return f"{hours}h {minutes}m" if minutes else f"{hours}h"


def bar_values(metric: str, values: pd.Series) -> tuple[pd.Series, list[str], dict]:
    """Bar lengths, bar texts and x axis settings for one metric.

    Returns
    -------
    tuple[pd.Series, list[str], dict]
        Bar lengths, texts (same order as values) and x axis settings.
    """
    if metric == "cost_total_($)":
        texts = [f"${cost:.2f}" for cost in values]
        return values, texts, {"range": [0, values.max() * 1.35]}
    if metric == "inference_time_total_(s)":
        hours = values / 3600
        step = 10 if hours.max() > 20 else 2
        ticks = list(range(0, int(hours.max()) + step, step))
        x_axis = {
            "range": [0, hours.max() * 1.4],
            "tickvals": ticks,
            "ticktext": [f"{tick}h" for tick in ticks],
        }
        return hours, [format_time_label(seconds) for seconds in values], x_axis
    # Scores between 0 and 1, best value in bold
    best = round(values.max(), 2)
    texts = [format_score(score, best) for score in values]
    return values, texts, {"range": [0, 1.15], "tickvals": [0, 0.2, 0.4, 0.6, 0.8, 1]}


def format_percent(value: float, ideal_value: int) -> str:
    """Format a percentage, in red and bold when it is not the ideal value.

    Returns
    -------
    str
        Rounded percentage, as HTML.
    """
    if round(value) == ideal_value:
        return f"{round(value)}"
    return f"<span style='color:red'><b>{round(value)}</b></span>"


def add_percent_column(
    fig: go.Figure, metric: str, values: pd.Series, runs: pd.DataFrame, col: int
) -> None:
    """Add a column of percentages, written as text."""
    ideal_value = 0 if metric.startswith("hallucinations") else 100
    fig.add_scatter(
        x=[0] * len(runs),
        y=runs["position"],
        mode="text",
        text=[format_percent(value, ideal_value) for value in values],
        textfont={"size": 13},
        showlegend=False,
        row=1,
        col=col,
    )
    fig.update_xaxes(range=[-1, 1], visible=False, row=1, col=col)
    fig.update_yaxes(visible=False, row=1, col=col)


def add_bar_column(
    fig: go.Figure, metric: str, values: pd.Series, runs: pd.DataFrame, col: int
) -> None:
    """Add a column of horizontal bars, colored by family."""
    lengths, texts, x_axis = bar_values(metric, values)
    bars = runs.assign(length=lengths, text=texts)
    for family, family_bars in bars.groupby("family", sort=False):
        fig.add_bar(
            x=family_bars["length"],
            y=family_bars["position"],
            orientation="h",
            marker={"color": FAMILY_COLORS[family]},
            text=family_bars["text"],
            textposition="outside",
            textfont={"size": 13},
            cliponaxis=False,
            width=0.75,
            name=family,
            legendgroup=family,
            showlegend=col == 1,
            row=1,
            col=col,
        )
    axis_style = {"showline": True, "linecolor": "black", "showgrid": False}
    fig.update_xaxes(**x_axis, **axis_style, row=1, col=col)
    fig.update_yaxes(
        tickvals=runs["position"],
        ticktext=runs["label"],
        showticklabels=col == 1,
        ticks="outside" if col == 1 else "",
        tickfont={"size": 12},
        **axis_style,
        row=1,
        col=col,
    )


def plot_small_llm_consensus_vs_frontier(
    df: pd.DataFrame,
    small_models: list[str],
    frontier_models: list[str],
    consensus_group: str,
    consensus_threshold: float = 0.5,
    metrics: tuple[str, ...] = (
        "precision_with_no_hallucination",
        "recall",
        "f1_with_no_hallucination",
        "correct_format_(%)",
        "hallucinations_(%)",
    ),
    category: str = "OVERALL_MICRO",
    output_path: str | Path | None = None,
) -> go.Figure:
    """Plot Small LLMs, Consensus and Frontier LLMs, one column per metric.

    Parameters
    ----------
    df : pd.DataFrame
        Model benchmark results.
    small_models : list[str]
        Small models, shown on top.
    frontier_models : list[str]
        Frontier models, shown at the bottom.
    consensus_group : str
        Name of the consensus group in the config.
    consensus_threshold : float
        Vote threshold of the consensus.
    metrics : tuple[str, ...]
        Metric columns to plot. Percentages are written as text.
    category : str
        Entity category, or "OVERALL_MICRO" / "OVERALL_MACRO".
    output_path : str | Path | None
        If given, save the figure there.

    Returns
    -------
    go.Figure
        One row per model and one column per metric.
    """
    scores = df[df["category"] == category].groupby("name")[list(metrics)].mean()
    consensus_name = f"consensus_{consensus_group}_th_{consensus_threshold:g}"
    family_models = [small_models, [consensus_name], frontier_models]
    rows = []
    for rank, (family, models) in enumerate(
        zip(FAMILY_COLORS, family_models, strict=True)
    ):
        for model in models:
            if model in scores.index:
                label = "Consensus" if model == consensus_name else model.split("/")[-1]
                # Half a row of space between families
                rows.append((model, family, label, len(rows) + 0.5 * rank))
    runs = pd.DataFrame(rows, columns=["name", "family", "label", "position"])
    runs = runs.set_index("name")
    # Percentages need less space than bars
    column_widths = [0.45 if "%" in metric else 1.0 for metric in metrics]
    fig = make_subplots(
        rows=1,
        cols=len(metrics),
        shared_yaxes=True,
        horizontal_spacing=0.04,
        column_widths=column_widths,
        subplot_titles=[
            METRIC_TITLES.get(metric, metric.split("_")[0].capitalize())
            for metric in metrics
        ],
    )
    for col, metric in enumerate(metrics, start=1):
        add_column = add_percent_column if "%" in metric else add_bar_column
        add_column(fig, metric, scores.loc[runs.index, metric], runs, col)
    # First model on top
    fig.update_yaxes(autorange="reversed")
    fig.update_annotations(font={"size": 12}, y=1.01, yanchor="bottom")
    fig.update_layout(
        template="simple_white",
        hovermode=False,
        width=int(260 + 180 * sum(column_widths)),
        height=30 * len(runs) + 170,
        margin={"l": 230, "r": 30, "t": 85, "b": 40},
        legend={
            **LEGEND_STYLE,
            "yref": "container",
            "y": 1,
            "yanchor": "top",
            "font": {"size": 13},
        },
    )
    save_figure(fig, output_path)
    return fig


def plot_strategy_slopes(
    df: pd.DataFrame,
    model_groups: dict[str, list[str]],
    metric: str = "f1",
    human_iaa: float | None = None,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Plot the effect of Instructor as one slope per model, one panel per guideline.

    The first group of `model_groups` is drawn in solid lines, the others dotted.
    The y axis is broken between 0.04 and 0.5.

    Returns
    -------
    plt.Figure
        Two panels: without and with guidelines.
    """
    data = df[df["category"] == "OVERALL_MICRO"]
    instructor, guideline = label_strategies(
        data, ("No Instructor", "With Instructor"), ("Without", "With")
    )
    scores = data.pivot_table(
        index=[guideline, instructor], columns="name", values=metric
    )
    styles = style_models(list(scores.columns), model_groups)
    first_group = next(iter(model_groups))
    line = {"linewidth": 2.2, "marker": "o", "markersize": 7.2}
    with plt.rc_context(PLOTLY_LIKE_STYLE):
        fig = plt.figure(figsize=(11, 5.5))
        # Same plot area as the Plotly figures (1100 x 550 px)
        grid = fig.add_gridspec(
            1, 2, left=0.063, right=0.778, bottom=0.163, top=0.873, wspace=0.27
        )
        for col, panel in enumerate(("Without", "With")):
            bax = brokenaxes(
                ylims=((0, 0.04), (0.5, 1)),
                height_ratios=(12, 1),
                subplot_spec=grid[col],
                hspace=0.1,
                d=0.012,
            )
            for model, color, group in styles:
                bax.plot(
                    [0, 1],
                    scores.loc[panel, model],
                    color=color,
                    linestyle="-" if group == first_group else (0, (1, 1)),
                    **line,
                )
            if human_iaa is not None:
                bax.axhline(
                    human_iaa, color="#cccccc", linestyle=(0, (6, 4)), linewidth=1.1
                )
            bax.set_title(f"{panel} guidelines", pad=8)
            bax.grid(axis="y", color="black", alpha=0.08)
            for ax in bax.axs:
                ax.set_xlim(-0.12, 1.12)
                ax.tick_params(labelleft=col == 0, length=5)
                ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            bax.axs[0].set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1])
            bax.axs[-1].set_yticks([0])
            bax.axs[-1].set_xticks([0, 1], scores.loc[panel].index)
        if human_iaa is not None:
            bax.axs[0].text(
                1.12,
                human_iaa - 0.006,
                "Human IAA",
                ha="right",
                va="top",
                color="#555555",
            )
        metric_name = metric.split("_")[0]
        fig.supylabel(
            "Micro " + {"f1": "F1"}.get(metric_name, metric_name.capitalize()),
            x=0.005,
            fontsize=12.2,
        )
        # One legend block per group, on the right
        for rank, group in enumerate(model_groups):
            group_styles = [(m, c) for m, c, g in styles if g == group]
            handles = [
                Line2D(
                    [],
                    [],
                    color=c,
                    linestyle="-" if group == first_group else (0, (1, 1)),
                    **line,
                )
                for _, c in group_styles
            ]
            fig.legend(
                handles,
                [m.split("/")[-1] for m, _ in group_styles],
                title=group,
                title_fontproperties={"weight": "bold", "size": 10.8},
                fontsize=10,
                loc="upper left",
                bbox_to_anchor=(0.795, 0.655 - 0.24 * rank),
                frameon=False,
                alignment="left",
            )
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300)
    # Closed so that Jupyter shows the figure once (the returned one), not twice
    plt.close(fig)
    return fig
