"""Module for visualizing LLM performance."""

import json
from itertools import combinations
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pandas.io.formats.style import Styler
from plotly.subplots import make_subplots

from mdner_llm.visualization.theme import apply_journal_theme, generate_palette


def plot_strategy_heatmap(
    raw_df: pd.DataFrame, metric: str, model: str | None = None
) -> go.Figure:
    """Plot mean metric per prompting strategy as an annotated 2x2 heatmap.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Strategy benchmark results.
    metric : str
        Metric column to plot (e.g. "f1", "precision", "recall").
    model : str | None
        If given, only plot this model; otherwise average over all models.

    Returns
    -------
    go.Figure
        Annotated Plotly heatmap.
    """
    if model is not None:
        raw_df = raw_df[raw_df["name"] == model]
    micro_df = raw_df[raw_df["category"] == "OVERALL_MICRO"].assign(
        Strategy=lambda frame: (
            frame["framework"]
            .str.lower()
            .str.contains("instructor")
            .map({False: "Free text", True: "With Instructor"})
        ),
        Prompt=lambda frame: (
            frame["with_guideline"]
            .astype(bool)
            .map({False: "Minimal rules", True: "Full guidelines"})
        ),
    )
    summary = micro_df.groupby(["Strategy", "Prompt"]).agg(
        mean=(metric, "mean"),
        std=(metric, "std"),
        valid=("correct_format_(%)", "mean"),
        hallucinations=("hallucinations_(%)", "mean"),
    )
    # Cell text: mean ± std, then valid format and hallucinations in small font.
    summary["label"] = summary.apply(
        lambda row: (
            f"<b>{row['mean']:.2f}</b>"
            + (f" ± {row['std']:.1f}" if pd.notna(row["std"]) else "")
            + "<br>"
            f"<span style='font-size:11px'>{row['valid']:.0f}% valid · "
            f"{row['hallucinations']:.1f}% halluc.</span>"
        ),
        axis=1,
    )
    order = {
        "index": ["Free text", "With Instructor"],
        "columns": ["Minimal rules", "Full guidelines"],
    }
    # Reshape to a 2x2 grid (rows: Strategy, columns: Prompt).
    grid = summary.reset_index().pivot_table(
        index="Strategy", columns="Prompt", values=["mean", "label"], aggfunc="first"
    )
    means = grid["mean"].reindex(**order)
    labels = grid["label"].reindex(**order)
    fig = px.imshow(means, color_continuous_scale=["#F6E1EC", "#A3306A"], aspect="auto")
    fig.update_traces(
        text=labels.to_numpy(), texttemplate="%{text}", textfont_size=20, xgap=8, ygap=8
    )
    metric_label = "F1" if metric == "f1" else metric.capitalize()
    if model is not None:
        title = f"<b>{metric_label} of {model}</b>"
    else:
        title = f"<b>Mean {metric_label} of {micro_df['name'].nunique()} models</b>"
    fig.update_layout(
        title=title,
        coloraxis_showscale=False,
        width=520,
        height=380,
        xaxis={"side": "top", "title": None, "showline": False, "ticks": ""},
        yaxis={"title": None, "showline": False, "ticks": ""},
        template="simple_white",
        margin={"l": 10, "r": 10, "t": 80, "b": 10},
        font_family="Inter, Arial, sans-serif",
    )
    return fig


def plot_strategy_heatmaps(
    raw_df: pd.DataFrame,
    metrics: list[str] | None = None,
    model: str | None = None,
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

    Returns
    -------
    go.Figure
        One-row Plotly figure with one annotated heatmap per metric.
    """
    metrics = metrics or ["f1", "precision", "recall"]
    figures = [plot_strategy_heatmap(raw_df, metric, model) for metric in metrics]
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
    for col, sub_fig in enumerate(figures, start=1):
        trace = sub_fig.data[0]
        # Give each heatmap its own color scale, since metrics have different ranges.
        trace.update(coloraxis=None, colorscale=["#F6E1EC", "#A3306A"], showscale=False)
        fig.add_trace(trace, row=1, col=col)
    # Keep the single-heatmap title, without its metric name.
    title = figures[0].layout.title.text.replace(
        "F1" if metrics[0] == "f1" else metrics[0].capitalize(), "Scores", 1
    )
    fig.update_xaxes(side="top", showline=False, ticks="")
    fig.update_yaxes(showline=False, ticks="", autorange="reversed")
    # Move the metric names above the "Minimal rules / Full guidelines" ticks.
    fig.update_annotations(yshift=30)
    fig.update_layout(
        title=title,
        width=480 * len(metrics),
        height=420,
        template="simple_white",
        margin={"l": 10, "r": 10, "t": 130, "b": 10},
        font_family="Inter, Arial, sans-serif",
    )
    return fig


def display_strategies_table(file_path_or_df: str | pd.DataFrame) -> Styler:
    """Build and format a centered ablation summary table for LLM strategies.

    Returns
    -------
    Styler
        A pandas Styler object representing the formatted ablation table.
    """
    raw_df = (
        pd.read_csv(file_path_or_df)
        if isinstance(file_path_or_df, str)
        else file_path_or_df.copy()
    )
    # Filter micro and macro evaluation summaries.
    eval_df = raw_df[raw_df["category"].isin(["OVERALL_MICRO", "OVERALL_MACRO"])].copy()
    # Extract per-run metrics from micro rows and map macro F1 scores.
    micro_df = eval_df[eval_df["category"] == "OVERALL_MICRO"].copy()
    macro_series = eval_df[eval_df["category"] == "OVERALL_MACRO"].set_index(
        ["name", "framework", "with_guideline"]
    )["f1"]
    micro_df["Macro F1"] = micro_df.set_index(
        ["name", "framework", "with_guideline"]
    ).index.map(macro_series)
    # Standardize boolean flags for Instructor usage and Guideline inclusion.
    micro_df["Instructor"] = (
        micro_df["framework"]
        .str.lower()
        .str.contains("instructor")
        .map({True: "✓", False: "✗"})
    )
    micro_df["Guidelines"] = (
        micro_df["with_guideline"].astype(bool).map({True: "✓", False: "✗"})
    )
    # Assign publication column names and sort by model and strategy hierarchy.
    ablation_table = (
        micro_df.assign(
            **{
                "Model": micro_df["name"],
                "Valid Format (%)": micro_df["correct_format_(%)"],
                "Hallucinations (%)": micro_df["hallucinations_(%)"],
                "Precision": micro_df["precision_with_no_hallucination"],
                "Micro F1": micro_df["f1_with_no_hallucination"],
                "Latency by entity (s)": micro_df["inference_time_by_entity_(s)"],
                "Cost by entity ($)": micro_df["cost_by_entity_($)"],
            }
        )[
            [
                "Model",
                "Instructor",
                "Guidelines",
                "Valid Format (%)",
                "Hallucinations (%)",
                "Precision",
                "Micro F1",
                "Macro F1",
                "Latency by entity (s)",
                "Cost by entity ($)",
            ]
        ]
        .sort_values(
            ["Model", "Instructor", "Guidelines"], ascending=[True, True, True]
        )
        .reset_index(drop=True)
    )
    # Render centered publication-ready table with numeric formatting.
    return (
        ablation_table.style.format(
            {
                "Valid Format (%)": "{:.0f}",
                "Hallucinations (%)": "{:.0f}",
                "Precision": "{:.2f}",
                "Micro F1": "{:.2f}",
                "Macro F1": "{:.2f}",
                "Latency by entity (s)": "{:.2f}",
                "Cost by entity ($)": "{:.2f}",
            },
            na_rep="-",
        )
        .set_properties(**{"text-align": "center"})
        .set_table_styles([{"selector": "th", "props": [("text-align", "center")]}])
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
) -> go.Figure:
    """Plot the performance of different LLM strategies for a given metric.

    Parameters
    ----------
    model_groups : dict[str, list[str]] | None
        Optional mapping "group label -> models" (at most 2 groups). Models are
        ordered by group, colored with one color family per group, and the
        legend shows one row per group. Overrides `models_to_keep`.
    highlight_best : bool
        Write the best score of each strategy in bold.

    Returns
    -------
    go.Figure
        A Plotly figure object representing the benchmark performance of LLM strategies.
    """
    # Define mapping dictionary for strategy display labels.
    combo_labels = {
        "no_instructor_no_guidelines": "No instructor<br>no guideline",
        "no_instructor_with_guidelines": "No instructor<br>with guideline",
        "with_instructor_no_guidelines": "With instructor<br>no guideline",
        "with_instructor_with_guidelines": "With instructor<br>with guideline",
    }
    # Filter dataset by selected category.
    data = df[df["category"] == category].copy()
    # Grouped models replace the plain model filter.
    if model_groups is not None:
        models_to_keep = [m for models in model_groups.values() for m in models]
    # Filter by specific models if provided, otherwise keep all models.
    if models_to_keep is not None and len(models_to_keep) > 0:
        data = data[data["name"].isin(models_to_keep)]
    # Construct strategy key matching combo_labels dictionary keys.
    inst_part = (
        data["framework"]
        .astype(str)
        .str.lower()
        .apply(lambda x: "with_instructor" if "instructor" in x else "no_instructor")
    )
    guide_part = data["with_guideline"].map(
        {True: "with_guidelines", False: "no_guidelines"}
    )
    data["combo_key"] = inst_part + "_" + guide_part
    # Map raw strategy keys into formatted multi-line strings.
    data["strategy"] = data["combo_key"].map(combo_labels)
    # Filter strategies maintaining predefined order.
    strategies = [lbl for lbl in combo_labels.values() if lbl in set(data["strategy"])]
    # Directly assign input metric column.
    metric_col = metric
    # Aggregate duplicates by model and strategy to allow reindexing.
    data = data.groupby(["name", "strategy"], as_index=False)[metric_col].mean()
    # Compute maximum value per strategy for bold highlighting.
    max_per_strat = data.groupby("strategy")[metric_col].apply(
        lambda s: s.round(2).max()
    )
    present = set(data["name"])
    if model_groups is not None:
        # One color family per group (indigo, then plum), light to dark.
        group_ramps = [
            ["#a9b8e8", "#5468c4", "#26307a", "#7d8fd6"],
            ["#f3bfd6", "#d0609a", "#8e2259", "#e28fb8"],
        ]
        models, colors, groups = [], [], []
        for (group, group_models), ramp in zip(
            model_groups.items(), group_ramps, strict=False
        ):
            kept = [m for m in group_models if m in present]
            models += kept
            colors += ramp[: len(kept)]
            groups += [group] * len(kept)
    else:
        models = list(data["name"].unique())
        # Generate distinct colors for each unique model.
        colors = generate_palette(len(models))
        groups = [None] * len(models)
    # Legend ids: "legend" for the first group, "legend2" for the second.
    legend_ids = {
        group: "legend" if rank == 0 else f"legend{rank + 1}"
        for rank, group in enumerate(dict.fromkeys(g for g in groups if g))
    }
    fig = go.Figure()
    # Add grouped bars with journal styling and highlighted values.
    for model, color, group in zip(models, colors, groups, strict=True):
        sub = data[data["name"] == model].set_index("strategy").reindex(strategies)
        text_labels = [
            f"<b>{value:.2f}</b>"
            if highlight_best and round(value, 2) == max_per_strat.get(strat)
            else f"{value:.2f}"
            for strat, value in sub[metric_col].items()
        ]
        # Each group gets its own legend, so that it sits on its own row.
        group_kwargs = {"legend": legend_ids[group]} if group is not None else {}
        fig.add_bar(
            x=strategies,
            y=sub[metric_col],
            name=model,
            marker={"color": color, "line": {"color": "white", "width": 1}},
            text=text_labels,
            textposition="outside",
            textfont={"size": 12 if group is not None else 13},
            **group_kwargs,
        )
    # Add baseline human IAA threshold line if provided.
    if human_iaa is not None:
        fig.add_hline(
            y=human_iaa,
            line={"color": "#555555", "dash": "dash", "width": 1.5},
            annotation_text="Human IAA",
            annotation_position="right",
            annotation_font={"size": 14, "color": "#555555"},
        )
    # Format y-axis title by replacing underscores with spaces.
    clean_y_title = metric_col.split("_")[0].capitalize()
    apply_journal_theme(fig, clean_y_title)
    if clean_y_title == "F1":
        # The theme lowercases the title ("Micro f1"), so set it afterwards.
        fig.update_yaxes(title="Micro F1" if category == "OVERALL_MICRO" else "F1")
    # Disable hover interaction and place title properly above legend.
    fig.update_layout(
        hovermode=False,
        title={
            "text": title,
            "x": 0.5,
            "y": 0.98,
            "xanchor": "center",
            "yanchor": "top",
        }
        if title
        else None,
        bargroupgap=0.08,
        legend={
            "orientation": "h",
            "y": 1.10,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "bottom",
            "font": {"size": 15},
        },
        margin={"r": 100, "t": 140 if title else 80},
    )
    if legend_ids:
        # One horizontal legend row per group, the first group on top.
        row_height = 0.1
        for rank, (group, legend_id) in enumerate(legend_ids.items()):
            fig.update_layout(
                {
                    legend_id: {
                        "orientation": "h",
                        "x": 0.5,
                        "xanchor": "center",
                        "y": 1.04 + row_height * (len(legend_ids) - rank),
                        "yanchor": "bottom",
                        "font": {"size": 18},
                        "title": {"text": f"<b>{group}</b>", "side": "left"},
                    }
                }
            )
        fig.update_layout(
            margin={"t": 80 + 45 * len(legend_ids) + (60 if title else 0)}
        )
    return fig


def load_models_metadata(metadata_path: str | Path) -> pd.DataFrame:
    """Load model metadata (size, release date, architecture) indexed by model id.

    Returns
    -------
    pd.DataFrame
        One row per model id with "Size (B)", "Release Date" and
        "Architecture" columns.
    """
    with Path(metadata_path).open(encoding="utf-8") as file:
        models = json.load(file)

    def format_size(size: dict | None) -> str:
        # Unknown size (e.g. proprietary models).
        if not size or size.get("all") is None:
            return "-"
        # Show active parameters for mixture-of-experts models.
        if size.get("active") not in (None, size["all"]):
            return f"{size['all']:g} ({size['active']:g} active)"
        return f"{size['all']:g}"

    return pd.DataFrame(
        {
            "Size (B)": [format_size(m.get("size_in_B")) for m in models],
            "Release Date": [m.get("release_date") or "-" for m in models],
            "Architecture": [m.get("architecture") or "-" for m in models],
        },
        index=[m["id"] for m in models],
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
    if pd.isna(std):
        return mean_format.format(mean)
    return f"{mean_format.format(mean)} ± {std:.3f}"


def size_sort_key(column: pd.Series) -> pd.Series:
    """Sort "Size (B)" on the total size, e.g. "816 (42 active)" -> 816.

    Other columns are sorted as they are. Unknown sizes ("-") become NaN
    and are placed last.

    Returns
    -------
    pd.Series
        Values used for sorting.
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
    base_nb_texts: int = 160,
    metadata_path: str | Path | None = None,
) -> Styler:
    """Build and format a centered benchmark summary table for LLMs.

    Returns
    -------
    Styler
        A pandas Styler object representing the formatted benchmark table.
    """
    # Read CSV path or copy DataFrame input.
    raw_df = (
        pd.read_csv(file_path_or_df)
        if isinstance(file_path_or_df, str)
        else file_path_or_df.copy()
    )
    # Filter consensus models
    if without_consensus:
        # Remove models starting with consensus.
        raw_df = raw_df[~raw_df["name"].str.startswith("consensus_", na=False)]
        # Strip (T = 1) label from model names.
        raw_df["name"] = raw_df["name"].str.replace(" (T = 1)", "", regex=False)
        # Exclude all remaining models containing any temperature tag.
        raw_df = raw_df[~raw_df["name"].str.contains(r"\(T\s*=", regex=True, na=False)]
    # Filter category rows and drop duplicate evaluations keeping last record.
    cat_df = (
        raw_df[raw_df["category"] == category]
        .drop_duplicates(subset=["name"], keep="last")
        .copy()
    )
    # Add macro F1 (mean and std over runs) to the rows of each model.
    macro_df = (
        raw_df[raw_df["category"] == "OVERALL_MACRO"]
        .drop_duplicates(subset=["name"], keep="last")
        .set_index("name")
    )
    cat_df["macro_f1"] = cat_df["name"].map(macro_df["f1"])
    cat_df["macro_f1_std"] = cat_df["name"].map(macro_df["f1_std"])
    # Scale inference time and reformat into total hours, minutes, and seconds.
    sec = pd.to_timedelta(
        cat_df["inference_time_total_(hh:mm:ss)"]
    ).dt.total_seconds() * (target_nb_texts / base_nb_texts)
    # Build consolidated display DataFrame with direct estimates.
    table_df = pd.DataFrame(
        {
            "Model": cat_df["name"],
            "Number of Runs": cat_df["number_of_runs"],
            "Valid Format (%)": cat_df["correct_format_(%)"],
            "Hallucinations (%)": cat_df["hallucinations_(%)"],
            "Precision": cat_df["precision"],
            "Recall": cat_df["recall"],
            "Micro F1": cat_df["f1"],
            "Macro F1": cat_df["macro_f1"],
            "Inference Time (hh:mm:ss)": cat_df["inference_time_total_(hh:mm:ss)"],
            "Inference Cost ($)": cat_df["cost_total_($)"],
            f"MDverse Inference Time Estimation (n = {target_nb_texts})": sec.apply(
                lambda s: (
                    (
                        f"{int(s // 3600):02d}:{int((s % 3600) // 60):02d}:"
                        f"{int(s % 60):02d}"
                    )
                    if pd.notna(s)
                    else "-"
                )
            ),
            f"MDverse Inference Cost Estimation (n = {target_nb_texts})": cat_df[
                "cost_total_($)"
            ]
            * (target_nb_texts / base_nb_texts),
        }
    )
    # Insert model metadata columns right after the model name.
    if metadata_path is not None:
        meta_df = load_models_metadata(metadata_path)
        for position, column in enumerate(meta_df.columns, start=1):
            table_df.insert(
                position, column, table_df["Model"].map(meta_df[column]).fillna("-")
            )
    # Sort on numeric means, before the "mean ± std" columns become strings.
    table_df = table_df.sort_values(
        by=sort_by, ascending=is_ascending, key=size_sort_key
    )
    # table_df keeps the index of cat_df, so .loc gives the rows in table order.
    sorted_cat_df = cat_df.loc[table_df.index]
    # Display column: (column in cat_df, mean format).
    mean_std_columns = {
        "Valid Format (%)": ("correct_format_(%)", "{:.0f}"),
        "Hallucinations (%)": ("hallucinations_(%)", "{:.0f}"),
        "Precision": ("precision", "{:.2f}"),
        "Recall": ("recall", "{:.2f}"),
        "Micro F1": ("f1", "{:.2f}"),
        "Macro F1": ("macro_f1", "{:.2f}"),
    }
    # Replace each mean by "mean ± std" (or the mean alone without std).
    for column, (source_column, mean_format) in mean_std_columns.items():
        table_df[column] = [
            format_mean_std(mean, std, mean_format)
            for mean, std in zip(
                sorted_cat_df[source_column],
                sorted_cat_df[f"{source_column}_std"],
                strict=True,
            )
        ]
    # Center alignment and style table.
    return (
        table_df.reset_index(drop=True)
        .style.format(
            {
                "Inference Cost ($)": "{:.2f}",
                f"MDverse Inference Cost Estimation (n = {target_nb_texts})": "{:.2f}",
            },
            na_rep="-",
        )
        .set_properties(**{"text-align": "center"})
        .set_table_styles([{"selector": "th", "props": [("text-align", "center")]}])
    )


FAMILY_COLORS = {
    "Small LLM (single run)": "#BDD7EE",
    "Consensus of small LLMs": "#1F77B4",
    "Frontier LLM": "#595959",
}


def build_families(
    small_models: list[str],
    frontier_models: list[str],
    consensus_group: str,
    consensus_temperatures: list[float | int | str],
    consensus_threshold: float,
) -> list[tuple[str, list[list[tuple[str, str]]]]]:
    """Build model families, each split into blocks of (run name, label).

    Returns
    -------
    list[tuple[str, list[list[tuple[str, str]]]]]
        Family name and its blocks (one block per temperature for small LLMs).
    """
    # Temperature labels without trailing zeros (1.0 -> "1")
    temps = [f"{float(temp):g}" for temp in consensus_temperatures]
    # Show temperatures in labels only when several are compared
    suffix = (lambda t: f" (T = {t})") if len(temps) > 1 else (lambda t: "")
    small_blocks = [
        [(f"{m} (T = {t})", m.split("/")[-1] + suffix(t)) for m in small_models]
        for t in temps
    ]
    consensus_block = [
        (
            f"consensus_{consensus_group}_temp_{'_and_'.join(subset)}"
            f"_th_{consensus_threshold:g}",
            "Consensus" + suffix(", ".join(subset)),
        )
        for size in range(1, len(temps) + 1)
        for subset in combinations(temps, size)
    ]
    frontier_block = [(m, m.split("/")[-1]) for m in frontier_models]
    return [
        ("Small LLM (single run)", small_blocks),
        ("Consensus of small LLMs", [consensus_block]),
        ("Frontier LLM", [frontier_block]),
    ]


def format_time_label(seconds: float) -> str:
    """Format a duration in seconds as hours and minutes ("1h 5m").

    Returns
    -------
    str
        Formatted duration.
    """
    hrs, mins = int(seconds // 3600), round((seconds % 3600) / 60)
    if hrs == 0:
        return f"{mins}m"
    return f"{hrs}h" if mins == 0 else f"{hrs}h {mins}m"


def layout_rows(
    families: list[tuple[str, list[list[tuple[str, str]]]]],
    available_names: set[str],
) -> tuple[list[tuple[str, str, str, float]], float]:
    """Give each available run a y position, with a gap after each block.

    Returns
    -------
    tuple[list[tuple[str, str, str, float]], float]
        (family, name, label, position) rows and total height in rows.
    """
    rows, position = [], 0.0
    for family, blocks in families:
        kept_blocks = [
            [run for run in block if run[0] in available_names] for block in blocks
        ]
        for block in filter(None, kept_blocks):
            for name, label in block:
                rows.append((family, name, label, position))
                position += 1.0
            position += 0.5
        if not any(kept_blocks):
            position += 0.5
    return rows, position


def bar_values(metric: str, values: pd.Series) -> tuple[pd.Series, list[str], dict]:
    """Bar lengths, bar texts and x axis settings for one metric.

    Returns
    -------
    tuple[pd.Series, list[str], dict]
        Bar lengths, texts (same order as values) and x axis settings.
    """
    if metric == "cost_total_($)":
        texts = [f"${v:.2f}" for v in values]
        return values, texts, {"range": [0, values.max() * 1.35]}
    if metric == "inference_time_total_(s)":
        hours = values / 3600
        step = 10 if hours.max() > 20 else 2
        ticks = list(range(0, int(hours.max()) + step, step))
        x_axis = {
            "range": [0, hours.max() * 1.4],
            "tickvals": ticks,
            "ticktext": [f"{h}h" for h in ticks],
        }
        return hours, [format_time_label(v) for v in values], x_axis
    # Scores between 0 and 1, best value in bold
    best = round(values.max(), 2)
    texts = [f"<b>{v:.2f}</b>" if round(v, 2) == best else f"{v:.2f}" for v in values]
    return values, texts, {"range": [0, 1.15], "tickvals": [0, 0.2, 0.4, 0.6, 0.8, 1]}


def plot_small_llm_consensus_vs_frontier(
    df: pd.DataFrame,
    small_models: list[str],
    frontier_models: list[str],
    consensus_group: str,
    consensus_temperatures: list[float | int | str],
    consensus_threshold: float = 0.5,
    metrics: tuple[str, ...] = (
        "precision_with_no_hallucination",
        "recall",
        "f1_with_no_hallucination",
        "correct_format_(%)",
        "hallucinations_(%)",
    ),
    category: str = "OVERALL_MICRO",
) -> go.Figure:
    """Plot Small LLMs, Consensus and Frontier LLMs, one column per metric.

    Percent metrics are shown as text, cost in $ and time in hours.

    Returns
    -------
    go.Figure
        Formatted Plotly multi-column figure with top legend.
    """
    data = df[df["category"] == category]
    values_by_name = data.groupby("name")[list(metrics)].mean()

    # Y position of each run: Small -> Consensus -> Frontier
    families = build_families(
        small_models,
        frontier_models,
        consensus_group,
        consensus_temperatures,
        consensus_threshold,
    )
    rows, position = layout_rows(families, set(values_by_name.index))
    names = [name for _, name, _, _ in rows]
    positions = [pos for _, _, _, pos in rows]

    # Percent columns only display text, so they are narrower than bar columns
    column_widths = [0.45 if "%" in metric else 1.0 for metric in metrics]
    fig = make_subplots(
        rows=1,
        cols=len(metrics),
        shared_yaxes=True,
        horizontal_spacing=0.04,
        column_widths=column_widths,
        # Two-line titles for percent metrics to avoid overlaps
        subplot_titles=[
            metric.replace("_with_no_hallucination", "")
            .replace("correct_format_(%)", "correct format<br>(%)")
            .replace("hallucinations_(%)", "hallucinations<br>(%)")
            .replace("cost_total_($)", "total cost")
            .replace("inference_time_total_(s)", "total time")
            .replace("_", " ")
            .capitalize()  # "f1" -> "F1", "recall" -> "Recall"
            for metric in metrics
        ],
    )
    axis_style = {"showline": True, "linewidth": 1, "linecolor": "black"}
    for col, metric in enumerate(metrics, start=1):
        values = values_by_name[metric]
        if "%" in metric:
            # Ideal value is 0 for hallucinations and 100 for correct format,
            # anything else is red and bold
            ideal_value = 0 if metric.startswith("hallucinations") else 100
            texts = [
                f"{round(values[name]):.0f}"
                if round(values[name]) == ideal_value
                else f"<span style='color:red'><b>{round(values[name]):.0f}</b></span>"
                for name in names
            ]
            fig.add_scatter(
                x=[0] * len(positions),
                y=positions,
                mode="text",
                text=texts,
                textfont={"size": 13},
                showlegend=False,
                row=1,
                col=col,
            )
            # No axis line, same row order as the bars
            fig.update_xaxes(range=[-1, 1], visible=False, row=1, col=col)
            fig.update_yaxes(visible=False, autorange="reversed", row=1, col=col)
            continue

        # Bar length, text and x axis depend on the metric
        xs, texts, x_axis = bar_values(metric, values[names])
        text_by_name = dict(zip(names, texts, strict=True))
        for family, color in FAMILY_COLORS.items():
            family_rows = [(name, pos) for fam, name, _, pos in rows if fam == family]
            if not family_rows:
                continue
            fig.add_bar(
                x=[xs[name] for name, _ in family_rows],
                y=[pos for _, pos in family_rows],
                orientation="h",
                marker={"color": color},
                text=[text_by_name[name] for name, _ in family_rows],
                textposition="outside",
                textfont={"size": 13},
                cliponaxis=False,
                width=0.75,
                name=family,
                legendgroup=family,
                showlegend=(col == 1),
                row=1,
                col=col,
            )
        fig.update_xaxes(**x_axis, **axis_style, showgrid=False, row=1, col=col)
        # Labels only on the first column, Small LLMs on top
        fig.update_yaxes(
            tickvals=positions if col == 1 else [],
            ticktext=[label for _, _, label, _ in rows] if col == 1 else [],
            showticklabels=(col == 1),
            autorange="reversed",
            tickfont={"size": 12},
            **axis_style,
            showgrid=False,
            row=1,
            col=col,
        )

    # Same size and bottom alignment for all subplot titles
    fig.update_annotations(font={"size": 12}, y=1.01, yanchor="bottom")
    margin = {"l": 230, "r": 30, "t": 85, "b": 40}
    fig.update_layout(
        template="simple_white",
        hovermode=False,
        # Fixed width per column and height per row
        width=int(260 + 180 * sum(column_widths)),
        height=int(position * 30 + margin["t"] + margin["b"]),
        margin=margin,
        legend={
            "orientation": "h",
            # Anchored to the top of the figure, independent of the plot height
            "yref": "container",
            "y": 1,
            "yanchor": "top",
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 13},
        },
    )
    return fig
