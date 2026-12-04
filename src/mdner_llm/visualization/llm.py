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
) -> go.Figure:
    """Plot the performance of different LLM strategies for a given metric.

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
    models = data["name"].unique()
    # Generate distinct colors for each unique model.
    palette = generate_palette(len(models))
    fig = go.Figure()
    # Add grouped bars with journal styling and highlighted values.
    for model, color in zip(models, palette, strict=False):
        sub = data[data["name"] == model].set_index("strategy").reindex(strategies)
        text_labels = [
            f"<b>{value:.2f}</b>"
            if round(value, 2) == max_per_strat.get(strat)
            else f"{value:.2f}"
            for strat, value in sub[metric_col].items()
        ]
        fig.add_bar(
            x=strategies,
            y=sub[metric_col],
            name=model,
            marker={"color": color, "line": {"color": "white", "width": 1}},
            text=text_labels,
            textposition="outside",
            textfont={"size": 13},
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


def build_families(
    small_models: list[str],
    frontier_models: list[str],
    consensus_group: str,
    consensus_temperatures: list[float | int],
    consensus_threshold: float,
) -> list[tuple[str, list[tuple[str, str]]]]:
    """Build hierarchy of model families.

    Returns
    -------
    list[tuple[str, list[tuple[str, str]]]]
        A list of tuples where each tuple contains a family name and a list of runs
        with their corresponding labels.
    """
    # Temperature labels without trailing zeros (1.0 -> "1")
    temperature_labels = [
        f"{float(temperature):g}" for temperature in consensus_temperatures
    ]
    # Build the small LLM runs with temperature labels for each model
    small_runs = [
        (
            f"{model} (T = {temp})",
            f"{model.split('/')[-1]} (T = {temp})",
        )
        for temp in temperature_labels
        for model in small_models
    ]
    consensus_runs = [
        (
            f"consensus_{consensus_group}_temp_{'_and_'.join(subset)}_th_{consensus_threshold:g}",
            f"Consensus (T = {', '.join(subset)})",
        )
        for size in range(1, len(temperature_labels) + 1)
        for subset in combinations(temperature_labels, size)
    ]
    return [
        ("Small LLM (single run)", small_runs),
        ("Consensus of small LLMs", consensus_runs),
        ("Frontier LLM", [(model, model.split("/")[-1]) for model in frontier_models]),
    ]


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
    """Plot Small LLMs, Consensus and Frontier LLMs.

    Returns
    -------
    go.Figure
        Formatted Plotly multi-column figure with top legend.
    """
    data = df[df["category"] == category]
    mean_by_name = data.groupby("name")[list(metrics)].mean()
    # Build the 3 blocks in order: Small -> Consensus -> Frontier
    families = build_families(
        small_models=small_models,
        frontier_models=frontier_models,
        consensus_group=consensus_group,
        consensus_temperatures=consensus_temperatures,
        consensus_threshold=consensus_threshold,
    )
    family_colors = {
        "Small LLM (single run)": "#BDD7EE",
        "Consensus of small LLMs": "#1F77B4",
        "Frontier LLM": "#595959",
    }
    layout_entries, ticktext = [], []
    position = 0.0
    num_small = len(small_models)

    for family, runs in families:
        kept_runs = [
            (name, label) for name, label in runs if name in mean_by_name.index
        ]
        for idx, (name, label) in enumerate(kept_runs):
            layout_entries.append((family, name, position))
            ticktext.append(label)
            position += 1.0
            if (
                family == "Small LLM (single run)"
                and (idx + 1) % num_small == 0
                and (idx + 1) < len(kept_runs)
            ):
                position += 0.5

        position += 0.5  # Gap standard entre les grandes familles
    positions = [entry_position for _, _, entry_position in layout_entries]
    names = [name for _, name, _ in layout_entries]

    # Percent columns only display text, so they are narrower than bar columns
    fig = make_subplots(
        rows=1,
        cols=len(metrics),
        shared_yaxes=True,
        horizontal_spacing=0.04,
        column_widths=[0.45 if "%" in metric else 1.0 for metric in metrics],
        # Two-line titles for percent metrics to avoid overlaps
        subplot_titles=[
            metric.replace("_with_no_hallucination", "")
            .replace("correct_format_(%)", "correct format<br>(%)")
            .replace("hallucinations_(%)", "hallucinations<br>(%)")
            .replace("_", " ")
            .capitalize()  # "f1" -> "F1", "recall" -> "Recall"
            for metric in metrics
        ],
    )
    for col, metric in enumerate(metrics, start=1):
        values = mean_by_name[metric]
        if "%" in metric:
            # Ideal value is 0 for hallucinations and 100 for correct format,
            # anything else is red and bold
            ideal_value = 0 if metric.startswith("hallucinations") else 100
            texts = [
                f"<span style='color:red'><b>{round(values[name]):.0f}</b></span>"
                if round(values[name]) != ideal_value
                else f"{round(values[name]):.0f}"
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
        best_value = round(values[names].max(), 2)
        for family, _ in families:
            family_rows = [
                (name, pos) for fam, name, pos in layout_entries if fam == family
            ]
            if not family_rows:
                continue
            family_values = [values[name] for name, _ in family_rows]
            fig.add_bar(
                x=family_values,
                y=[pos for _, pos in family_rows],
                orientation="h",
                marker={"color": family_colors[family]},
                text=[
                    f"<b>{value:.2f}</b>"
                    if round(value, 2) == best_value
                    else f"{value:.2f}"
                    for value in family_values
                ],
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
        fig.update_xaxes(
            range=[0, 1.15],
            tickvals=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            showline=True,
            linewidth=1,
            linecolor="black",
            showgrid=False,
            row=1,
            col=col,
        )
        # Y axis only on bar columns, labels only on the first one, Small LLMs on top
        fig.update_yaxes(
            tickvals=positions if col == 1 else [],
            ticktext=ticktext if col == 1 else [],
            showticklabels=(col == 1),
            autorange="reversed",
            tickfont={"size": 12},
            showline=True,
            linewidth=1,
            linecolor="black",
            showgrid=False,
            row=1,
            col=col,
        )

    # Uniformisation de la taille et de l'alignement vertical par le bas
    for annotation in fig["layout"]["annotations"]:
        annotation["font"] = {"size": 12}
        annotation["y"] = 1.01
        annotation["yanchor"] = "bottom"

    fig.update_layout(
        template="simple_white",
        hovermode=False,
        width=1250,
        height=max(450, int(position * 32 + 150)),
        margin={"l": 230, "r": 30, "t": 105, "b": 40},
        legend={
            "orientation": "h",
            "y": 1.22,
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 13},
        },
    )
    return fig


def format_time_label(seconds: float) -> str:
    """Format duration in seconds into human-readable hours and minutes.

    Returns
    -------
    str
        Formatted string representing the duration in hours and minutes.
    """
    hrs = int(seconds // 3600)
    mins = round((seconds % 3600) / 60)
    if hrs == 0:
        return f"{mins}m"
    if mins == 0:
        return f"{hrs}h"
    return f"{hrs}h {mins}m"


def plot_small_llm_consensus_cost_and_time(
    df: pd.DataFrame,
    small_models: list[str],
    frontier_models: list[str],
    consensus_temperatures: list[float | int | str],
    consensus_threshold: float = 0.5,
    consensus_group: str | None = None,
    category: str = "OVERALL_MICRO",
) -> go.Figure:
    """Plot multi-panel horizontal bars comparing total cost and inference time.

    Returns
    -------
    go.Figure
        Formatted Plotly two-column horizontal bar figure with bottom legend.
    """
    data = df[df["category"] == category].copy()
    data = data.sort_values(
        "inference_time_total_(s)", ascending=False
    ).drop_duplicates(subset=["name"])

    # Build the 3 blocks in order: Small -> Consensus -> Frontier
    families = build_families(
        small_models=small_models,
        frontier_models=frontier_models,
        consensus_group=consensus_group,
        consensus_temperatures=consensus_temperatures,
        consensus_threshold=consensus_threshold,
    )

    # Palette matching the publication figure
    family_colors = {
        "Small LLM (single run)": "#BDD7EE",  # Light blue
        "Consensus of small LLMs": "#1F77B4",  # Strong blue
        "Frontier LLM": "#595959",  # Dark grey
    }

    layout_entries, tickvals, ticktext = [], [], []
    pos = 0.0
    for family, runs in families:
        kept = [(n, lab) for n, lab in runs if (data["name"] == n).any()]
        for name, label in kept:
            layout_entries.append((family, name, pos))
            tickvals.append(pos)
            ticktext.append(label)
            pos += 1.0
        pos += 0.5  # Gap between families

    all_names = [name for _, name, _ in layout_entries]

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        subplot_titles=["Total Cost", "Total Time"],
    )

    # 1. Cost Panel
    cost_values = {
        n: float(data.loc[data["name"] == n, "cost_total_($)"].mean())
        for n in all_names
        if not data.loc[data["name"] == n, "cost_total_($)"].empty
    }
    max_cost = max(cost_values.values()) if cost_values else 10.0
    for family, _ in families:
        family_rows = [(n, p) for fam, n, p in layout_entries if fam == family]
        if not family_rows:
            continue
        xs = [cost_values.get(n, 0.0) for n, _ in family_rows]
        ys = [p for _, p in family_rows]
        fig.add_bar(
            x=xs,
            y=ys,
            orientation="h",
            marker={"color": family_colors.get(family, "#1F77B4")},
            text=[f"${x:.2f}" for x in xs],
            textposition="outside",
            textfont={"size": 12},
            cliponaxis=False,
            width=0.75,
            name=family,
            legendgroup=family,
            showlegend=True,
            row=1,
            col=1,
        )

    # 2. Time Panel (Values converted to hours)
    time_values_sec = {
        n: float(data.loc[data["name"] == n, "inference_time_total_(s)"].mean())
        for n in all_names
        if not data.loc[data["name"] == n, "inference_time_total_(s)"].empty
    }
    time_values_hrs = {n: s / 3600.0 for n, s in time_values_sec.items()}
    max_hours = max(time_values_hrs.values()) if time_values_hrs else 10.0
    for family, _ in families:
        family_rows = [(n, p) for fam, n, p in layout_entries if fam == family]
        if not family_rows:
            continue
        xs_hrs = [time_values_hrs.get(n, 0.0) for n, _ in family_rows]
        xs_sec = [time_values_sec.get(n, 0.0) for n, _ in family_rows]
        ys = [p for _, p in family_rows]
        fig.add_bar(
            x=xs_hrs,
            y=ys,
            orientation="h",
            marker={"color": family_colors.get(family, "#1F77B4")},
            text=[format_time_label(s) for s in xs_sec],
            textposition="outside",
            textfont={"size": 12},
            cliponaxis=False,
            width=0.75,
            name=family,
            legendgroup=family,
            showlegend=False,
            row=1,
            col=2,
        )

    # Axes styling
    fig.update_xaxes(
        range=[0, max_cost * 1.3],
        showline=True,
        linewidth=1,
        linecolor="black",
        showgrid=False,
        row=1,
        col=1,
    )
    hour_step = 10 if max_hours > 20 else 2
    hour_ticks = list(range(0, int(max_hours) + hour_step, hour_step))
    fig.update_xaxes(
        range=[0, max_hours * 1.35],
        tickvals=hour_ticks,
        ticktext=[f"{h}h" for h in hour_ticks],
        showline=True,
        linewidth=1,
        linecolor="black",
        showgrid=False,
        row=1,
        col=2,
    )
    for col in (1, 2):
        fig.update_yaxes(
            tickvals=tickvals,
            ticktext=ticktext if col == 1 else [""] * len(tickvals),
            autorange="reversed",
            tickfont={"size": 13},
            showline=True,
            linewidth=1,
            linecolor="black",
            showgrid=False,
            row=1,
            col=col,
        )

    fig.update_layout(
        template="simple_white",
        hovermode=False,
        width=950,
        height=max(400, int(len(tickvals) * 38 + 140)),
        margin={"l": 250, "r": 90, "t": 60, "b": 90},
        legend={
            "orientation": "h",
            "y": -0.15,
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 13},
        },
    )
    return fig
