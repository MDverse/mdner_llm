"""Module for visualizing GLINER performance."""

import json
import operator
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from gliner2.training.trainer import TrainingConfig
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from pandas.io.formats.style import Styler
from sklearn.metrics import roc_auc_score, roc_curve

from mdner_llm.visualization.export import save_figure
from mdner_llm.visualization.llm import load_models_metadata
from mdner_llm.visualization.theme import apply_journal_theme, generate_palette

# Warm colors for the GLiNER models (cold colors are for the LLMs, see LLM_PALETTE),
# from light for the oldest model to dark for the newest. The order of this dict is
# the bar order of the benchmark figure.
FAMILY_PALETTE = {
    # Warm gradient, light to dark. The GLiNER lineage (GLiNER, GLiNER-BioMed,
    # GLiNER2, GLiNER2.5) gets saturated colors with clear steps between
    # generations; the other families get softer, muted shades in between.
    # BioNER (Kosprdic et al., 2023)
    "bioner": "#f6efcc",
    "zeroshotbioner": "#f1e6b6",
    # NuNER Zero (Bogdanov et al., 2024)
    "nuner_zero-span": "#efe2a8",
    "nuner_zero": "#eadb98",
    "nuner_zero-4k": "#e5d389",
    # GLiNER (Zaratiana et al., 2023)
    "gliner_base": "#f6d867",
    "gliner_large-v2.1": "#f0c945",
    # GLiNER News (Tornquist et al., 2024)
    "gliner_medium_news-v2.1": "#e8c07f",
    # ModernGLiNER (2024)
    "modern-gliner-bi-base-v1.0": "#e3ad78",
    "modern-gliner-bi-large-v1.0": "#dc9f6d",
    # GLiNER-BioMed (Yazdani et al., 2025)
    "gliner-biomed-bi-base-v1.0": "#eea43c",
    "gliner-biomed-bi-large-v1.0": "#ea9a33",
    "gliner-biomed-base-v1.0": "#e58f2b",
    "gliner-biomed-large-v1.0": "#de8222",
    # GLiNER2 (Zaratiana et al., 2025)
    "gliner2-base-v1": "#cf4a3c",
    "gliner2-large-v1": "#a3342f",
    # GLiNER2.5 (Fastino, 2026)
    "gliner2.5-base-v1": "#7d2236",
    # OpenBioNER-v2 (Cocchieri et al., 2026)
    "openbioner-base-v2": "#6a3a45",
    # ReDefiNER (Kumaresan and T A, 2026)
    "redefiner-0.8b": "#3b1d27",
}


def generate_gradient_colors(
    base_color: str,
    n_colors: int,
    min_alpha: float = 0.35,
    max_alpha: float = 1.0,
) -> list[tuple[float, float, float, float]]:
    """Generate RGBA colors with opacity gradient.

    Returns
    -------
    list of RGBA tuples
    """
    red, green, blue, _ = to_rgba(base_color)
    alphas = np.linspace(min_alpha, max_alpha, max(n_colors, 1))
    return [(red, green, blue, a) for a in alphas]


def plot_loss_evolution(
    axis: plt.Axes, results_list: list[dict], cfg: "TrainingConfig"
) -> None:
    """Plot training and validation loss curves across folds."""
    # Generate gradient colors for training and evaluation curves.
    number_of_folds = len(results_list)
    train_colors = generate_gradient_colors("#0055FF", number_of_folds)
    eval_colors = generate_gradient_colors("#FFAA00", number_of_folds)
    # Configure axes layout and appearance.
    axis.grid(visible=True, linestyle="--", linewidth=0.5, alpha=0.4, color="#94A3B8")
    for spine_name in ("top", "right"):
        axis.spines[spine_name].set_visible(False)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_ylim(bottom=0, top=1000)
    axis.set_xlim(left=0, right=cfg.training.num_epochs)
    global_min_loss = {"loss": float("inf"), "epoch": None, "fold": None, "color": None}
    # Plot loss trajectory per fold and track best evaluation point.
    for fold_index, results in enumerate(results_list):
        fold_train_color = train_colors[fold_index]
        fold_eval_color = eval_colors[fold_index]
        for key, color, is_eval in (
            ("train_metrics_history", fold_train_color, False),
            ("eval_metrics_history", fold_eval_color, True),
        ):
            metric_key = "eval_loss" if is_eval else "loss"
            loss_by_epoch = {}
            for entry in results.get(key, []):
                epoch = int(entry["epoch"])
                loss_value = float(entry[metric_key])
                loss_by_epoch[epoch] = min(
                    loss_by_epoch.get(epoch, float("inf")), loss_value
                )
            epochs = sorted(loss_by_epoch)
            losses = [loss_by_epoch[epoch] for epoch in epochs]
            axis.plot(
                epochs, losses, color=color, linewidth=1.6, marker="o", markersize=3
            )
            if is_eval:
                for epoch, loss_val in zip(epochs, losses, strict=False):
                    if loss_val < global_min_loss["loss"]:
                        global_min_loss = {
                            "loss": loss_val,
                            "epoch": epoch,
                            "fold": fold_index + 1,
                            "color": color,
                        }
    # Annotate minimum evaluation loss point.
    if global_min_loss["epoch"] is not None:
        axis.scatter(
            global_min_loss["epoch"],
            global_min_loss["loss"],
            s=80,
            color=global_min_loss["color"],
            edgecolors="#1E293B",
            linewidths=1.2,
            zorder=10,
        )
        axis.annotate(
            f"Best eval loss\nFold {global_min_loss['fold']} "
            f"(Ep. {global_min_loss['epoch']})\nLoss: {global_min_loss['loss']:.0f}",
            xy=(global_min_loss["epoch"], global_min_loss["loss"]),
            xytext=(15, -18),
            textcoords="offset points",
            fontsize=8.5,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": global_min_loss["color"],
                "alpha": 0.95,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": global_min_loss["color"],
                "linewidth": 1.2,
            },
        )
    # Render training and validation fold legends.
    for title, anchor_x, color_theme, colors in (
        ("Train", 1.00, "#0055FF", train_colors),
        ("Validation", 0.87, "#FFAA00", eval_colors),
    ):
        handles = [
            Line2D([0], [0], color=colors[fold_idx], lw=2, label=f"Fold {fold_idx + 1}")
            for fold_idx in range(number_of_folds)
        ]
        legend = axis.legend(
            handles=handles,
            title=title,
            loc="upper right",
            bbox_to_anchor=(anchor_x, 1.00),
            frameon=True,
            facecolor="white",
            edgecolor="#E2E8F0",
            fontsize=7.5,
            title_fontsize=8,
        )
        legend.get_title().set_color(color_theme)
        legend.get_title().set_weight("bold")
        axis.add_artist(legend)
    # Set axis titles and labels.
    axis.set_xlabel("Epoch", fontsize=10.5)
    axis.set_ylabel("Loss", fontsize=10.5)
    axis.set_title("Loss Evolution", fontsize=11.5, pad=8, fontweight="medium")


def collect_validation_metric_records(
    results_list: list[dict],
    target_metric_keys: tuple[str, ...],
) -> tuple[dict[str, dict[int, list[float]]], dict[str, float | int | None]]:
    """Extract validation scores per epoch and identify global peak F1 performance.

    Returns
    -------
    tuple[dict[str, dict[int, list[float]]], dict[str, float | int | None]]
        Tuple containing scores grouped by metric/epoch and global best F1 record.

    Examples
    --------
    >>> # Input fold results from cross-validation:
    >>> # results = [
    >>> #     {"eval_metrics_history":
    >>> #      [{"epoch": 1, "eval_f1": 0.82, "eval_precision": 0.85}]},
    >>> #     {"eval_metrics_history":
    >>> #      [{"epoch": 1, "eval_f1": 0.88, "eval_precision": 0.90}]},
    >>> # ]
    >>> # Output scores_by_metric:
    >>> # {"eval_f1": {1: [0.82, 0.88]}, "eval_precision": {1: [0.85, 0.90]}}
    >>> # Output peak_f1_record:
    >>> # {"score": 0.88, "epoch": 1, "fold": 2}
    """
    scores_by_metric = {
        metric_key: defaultdict(list) for metric_key in target_metric_keys
    }
    peak_f1_record = {"score": float("-inf"), "epoch": None, "fold": None}
    # Traverse each fold evaluation history.
    # Example fold entry: {"epoch": 2, "eval_f1": 0.85, "eval_precision": 0.80}.
    for fold_index, results in enumerate(results_list):
        current_fold_number = fold_index + 1
        for entry in results.get("eval_metrics_history", []):
            epoch_number = int(entry["epoch"])
            for metric_key in target_metric_keys:
                raw_metric_value = entry.get(metric_key)
                if raw_metric_value is None:
                    continue

                metric_score = float(raw_metric_value)
                scores_by_metric[metric_key][epoch_number].append(metric_score)

                # Keep track of global maximum validation F1 score across all folds.
                if metric_key == "eval_f1" and metric_score > peak_f1_record["score"]:
                    peak_f1_record["score"] = metric_score
                    peak_f1_record["epoch"] = epoch_number
                    peak_f1_record["fold"] = current_fold_number

    return scores_by_metric, peak_f1_record


def plot_validation_metrics_evolution(
    axis: plt.Axes,
    results_list: list[dict],
    cfg: "TrainingConfig",
) -> None:
    """Plot aggregated mean validation metrics across folds."""
    metric_configs = {
        "eval_precision": {
            "label": "Precision",
            "color": "#2563EB",
            "style": "--",
            "marker": "^",
            "width": 1.8,
        },
        "eval_f1": {
            "label": "F1",
            "color": "#7C3AED",
            "style": "-",
            "marker": "o",
            "width": 2.2,
        },
        "eval_recall": {
            "label": "Recall",
            "color": "#DC2626",
            "style": ":",
            "marker": "s",
            "width": 1.8,
        },
    }
    axis.grid(visible=True, linestyle="--", linewidth=0.5, alpha=0.4, color="#94A3B8")
    for spine_name in ("top", "right"):
        axis.spines[spine_name].set_visible(False)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_ylim(bottom=0, top=1.0)
    axis.set_xlim(left=0, right=cfg.training.num_epochs)
    scores_by_metric, peak_f1 = collect_validation_metric_records(
        results_list, tuple(metric_configs.keys())
    )
    f1_color = metric_configs["eval_f1"]["color"]
    for epoch_number, f1_scores in scores_by_metric["eval_f1"].items():
        for single_f1_score in f1_scores:
            axis.plot(
                epoch_number,
                single_f1_score,
                marker="o",
                markersize=2.5,
                color=f1_color,
                alpha=0.25,
            )
    legend_handles = []
    for metric_key, config in metric_configs.items():
        epoch_records = scores_by_metric[metric_key]
        if not epoch_records:
            continue
        sorted_epochs = sorted(epoch_records)
        epoch_values = [epoch_records[epoch] for epoch in sorted_epochs]
        metric_means = np.array([np.mean(values) for values in epoch_values])
        axis.plot(
            sorted_epochs,
            metric_means,
            color=config["color"],
            linestyle=config["style"],
            marker=config["marker"],
            linewidth=config["width"],
            markersize=4.5,
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=config["color"],
                lw=config["width"],
                linestyle=config["style"],
                marker=config["marker"],
                markersize=4,
                label=config["label"],
            )
        )
    if peak_f1["epoch"] is not None:
        axis.scatter(
            peak_f1["epoch"],
            peak_f1["score"],
            s=85,
            color=f1_color,
            edgecolors="#1E293B",
            linewidths=1.2,
            zorder=10,
        )
        axis.annotate(
            f"Best eval F1\nFold {peak_f1['fold']} "
            f"(Ep. {peak_f1['epoch']})\nF1: {peak_f1['score']:.2f}",
            xy=(peak_f1["epoch"], peak_f1["score"]),
            xytext=(15, -18),
            textcoords="offset points",
            fontsize=8.5,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": f1_color,
                "alpha": 0.95,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": f1_color,
                "linewidth": 1.2,
            },
        )
    axis.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=8.5,
    )
    axis.set_xlabel("Epoch", fontsize=10.5)
    axis.set_ylabel("Validation metric", fontsize=10.5)
    axis.set_title(
        "Cross-Validation Metrics (Mean)",
        fontsize=11.5,
        pad=8,
        fontweight="medium",
    )


def get_base_family(name: str) -> str:
    """Normalize checkpoint name by extracting the base model family.

    Returns
    -------
    str
        The base architecture family name, with any fine-tuning suffix removed.
    """
    clean_name = name.split("/")[-1].lower().removesuffix("-short")
    return clean_name.replace("-finetuned", "").replace("_finetuned", "")


# Model family shown in the legend, keyed by checkpoint name prefix
# (most specific prefix first: "gliner2.5-" before "gliner2-",
# "gliner_medium_news" before "gliner_").
FAMILY_PREFIXES = {
    "bioner": "BioNER",
    "zeroshotbioner": "BioNER",
    "gliner_medium_news": "GLiNER News",
    "nuner_": "NuNER Zero",
    "modern-gliner-": "ModernGLiNER",
    "gliner-biomed-": "GLiNER-BioMed",
    "gliner2.5-": "GLiNER2.5",
    "gliner2-": "GLiNER2",
    "gliner_": "GLiNER",
    "openbioner": "OpenBioNER",
    "redefiner": "ReDefiNER",
}


def load_model_names(metadata_path: str | Path) -> dict[str, str]:
    """Load the short display names of the models from the metadata file.

    Returns
    -------
    dict[str, str]
        Display name ("GLiNER2 base") keyed by checkpoint name, i.e. the model
        id without its organization ("gliner2-base-v1").
    """
    with Path(metadata_path).open(encoding="utf-8") as file:
        models = json.load(file)
    return {model["id"].split("/")[-1]: model["name"] for model in models}


def get_model_display_name(model: str, model_names: dict[str, str]) -> str:
    """Return the short display name of a model, or its checkpoint name if unknown.

    Models of the short label ablation ("gliner2-base-v1-short") take the
    name of their base model with a "(short)" suffix.

    Returns
    -------
    str
        Display name shown in tables and figures.
    """
    checkpoint = model.split("/")[-1]
    base = checkpoint.removesuffix("-short")
    name = model_names.get(base, base)
    return f"{name} (short)" if base != checkpoint else name


def get_generation_group(family_name: str) -> str:
    """Map architecture family name to its broad GLiNER generation group.

    Returns
    -------
    str
        One of the FAMILY_PREFIXES groups, or the family name itself if none match.
    """
    for prefix, group in FAMILY_PREFIXES.items():
        if family_name.startswith(prefix):
            return group
    return family_name


def get_family_legend_color(group: str, default: str) -> str:
    """Pick the legend color of a model family: the middle-dark shade of its hue.

    Taken from the whole family in FAMILY_PALETTE, so the legend color does not
    depend on which models of the family are plotted.

    Returns
    -------
    str
        A hex color, or `default` if the family has no entry in FAMILY_PALETTE.
    """
    shades = [
        color
        for name, color in FAMILY_PALETTE.items()
        if get_generation_group(name) == group
    ]
    return shades[len(shades) // 2] if shades else default


def aggregate_cv_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate GLiNER metrics by model and category across seeds and CV folds.

    For each metric, ``<metric>_std`` is the standard deviation between folds
    (computed within each seed, then averaged over seeds) and
    ``<metric>_std_seeds`` is the standard deviation between seeds
    (of the scores averaged over the folds of each seed).
    Both are NaN for zero-shot models, evaluated once on all texts.

    Returns
    -------
    pd.DataFrame
        A summary DataFrame with mean and standard deviations of metrics,
        including information about the base model and F1 improvement.
    """
    metrics = ["precision", "f1", "recall", "latency_by_entity"]
    # One row per model, category, seed and fold
    run_metrics = df.groupby(["model", "category", "seed", "fold"], as_index=False).agg(
        precision=("precision_no_hallucination", "mean"),
        f1=("f1_no_hallucination", "mean"),
        recall=("recall", "mean"),
        total_inference_time_sec=("total_inference_time_sec", "sum"),
        nb_predicted_entities=("nb_predicted_entities", "sum"),
    )
    # Compute latency per predicted entity for each run
    run_metrics["latency_by_entity"] = run_metrics["total_inference_time_sec"].div(
        run_metrics["nb_predicted_entities"].replace(0, np.nan)
    )
    # Mean and standard deviation between folds, within each seed
    seed_metrics = run_metrics.groupby(
        ["model", "category", "seed"], as_index=False
    ).agg(
        **{f"{metric}_mean": (metric, "mean") for metric in metrics},
        **{f"{metric}_std": (metric, "std") for metric in metrics},
        n_folds=("fold", "nunique"),
    )
    # Average over seeds, and standard deviation between seed means
    summary = seed_metrics.groupby(["model", "category"], as_index=False).agg(
        **{f"{metric}_mean": (f"{metric}_mean", "mean") for metric in metrics},
        **{f"{metric}_std": (f"{metric}_std", "mean") for metric in metrics},
        **{f"{metric}_std_seeds": (f"{metric}_mean", "std") for metric in metrics},
        n_folds=("n_folds", "max"),
        n_seeds=("seed", "nunique"),
    )
    # Associate each fine-tuned model with its base model
    summary["base_model"] = summary["model"].str.replace("-finetuned", "", regex=False)
    is_finetuned = summary["model"].str.contains("finetuned", case=False, na=False)
    # Extract base-model scores for every category
    base_scores = summary.loc[
        ~is_finetuned,
        ["model", "category", "f1_mean"],
    ].rename(
        columns={
            "model": "base_model",
            "f1_mean": "base_f1_mean",
        }
    )
    # Match fine-tuned models with their base model within the same category
    summary = summary.merge(
        base_scores,
        on=["base_model", "category"],
        how="left",
        validate="many_to_one",
    )
    # Compute the F1 improvement over the corresponding base model
    summary["delta_f1"] = summary["f1_mean"] - summary["base_f1_mean"]
    summary.loc[~is_finetuned, "delta_f1"] = pd.NA
    # Remove temporary columns and sort models by category and F1 score
    return (
        summary.drop(columns=["base_model", "base_f1_mean"])
        .sort_values("f1_mean", ascending=[True])
        .reset_index(drop=True)
    )


def add_score_bar(
    figure: go.Figure,
    position: int,
    value: float,
    error: float,
    name: str,
    marker: dict,
    *,
    horizontal: bool,
) -> None:
    """Add one model bar, with its error bar and its score after the error bar.

    Vertical: a column at x=position, of height value.
    Horizontal: a row at y=position, of length value.
    """
    error_bar = {
        "type": "data",
        "array": [error],
        "visible": True,
        "thickness": 1.5,
        "width": 5,
        "color": "#222222",
    }
    score = {
        "text": f"{value:.2f}",
        "showarrow": False,
        "font": {"size": 14, "color": "#111111"},
    }
    if horizontal:
        figure.add_bar(
            x=[value],
            y=[position],
            orientation="h",
            error_x=error_bar,
            name=name,
            marker=marker,
            showlegend=False,
        )
        # Score just right of the error bar cap.
        figure.add_annotation(
            x=value + error, y=position, xanchor="left", xshift=3, **score
        )
    else:
        figure.add_bar(
            x=[position],
            y=[value],
            error_y=error_bar,
            name=name,
            marker=marker,
            showlegend=False,
        )
        # Score just above the error bar cap.
        figure.add_annotation(
            x=position, y=value + error, yanchor="bottom", yshift=2, **score
        )


def add_finetuning_bridge(
    figure: go.Figure,
    base: pd.Series,
    finetuned: pd.Series,
    metric_col: str,
    std_col: str,
    *,
    horizontal: bool,
) -> None:
    """Draw a bridge from a base model bar to its fine-tuned bar, with the gain.

    Example (vertical): base 0.50 and fine-tuned 0.80 bars, joined above
    the highest error bar, with "+0.30" in the middle of the bridge.
    """
    score_base, score_ft = base[metric_col], finetuned[metric_col]
    delta = score_ft - score_base
    # Bridge height: 0.10 above the highest error bar of the two models.
    bridge = max(score_base + base[std_col], score_ft + finetuned[std_col]) + 0.10
    # Points as (model position, score): from the end of the base bar, out
    # to the bridge, across, then back to the end of the fine-tuned bar.
    points = [
        (base["position"], score_base),
        (base["position"], bridge),
        (finetuned["position"], bridge),
        (finetuned["position"], score_ft),
    ]
    # Horizontal bars: the score is on x, so swap the coordinates.
    if horizontal:
        points = [(score, position) for position, score in points]
    figure.add_shape(
        type="path",
        path="M " + " L ".join(f"{x},{y}" for x, y in points),
        fillcolor="rgba(0,0,0,0)",
        line={"color": "#666666", "width": 1.1},
    )
    middle = (base["position"] + finetuned["position"]) / 2
    gain = {
        "text": f"<b>{'+' if delta >= 0 else ''}{delta:.2f}</b>",
        "showarrow": False,
        "font": {"size": 14, "color": "#111111"},
    }
    if horizontal:
        figure.add_annotation(x=bridge, y=middle, xanchor="left", xshift=2, **gain)
    else:
        figure.add_annotation(
            x=middle, y=bridge, align="center", yanchor="bottom", yshift=2, **gain
        )


def add_human_iaa_line(
    figure: go.Figure, human_iaa: float, *, horizontal: bool
) -> None:
    """Add the human inter-annotator agreement as a dashed line across the bars."""
    line = {"color": "#666666", "dash": "dash", "width": 1.4}
    font = {"size": 13, "color": "#555555"}
    if horizontal:
        figure.add_vline(
            x=human_iaa,
            line=line,
            annotation_text="Human IAA",
            annotation_position="top",
            annotation_font=font,
        )
    else:
        figure.add_hline(
            y=human_iaa,
            line=line,
            annotation_text="  Human IAA",
            annotation_position="top left",
            annotation_font=font,
        )


def apply_benchmark_layout(
    figure: go.Figure,
    data: pd.DataFrame,
    metric: str,
    metric_title: str,
    *,
    horizontal: bool,
) -> None:
    """Apply the theme, the axes and the two legends of the benchmark figure."""
    apply_journal_theme(figure, metric)
    # One name per base model, centered on its group of bars (short labels,
    # base, fine-tuned). Example: bars at positions 4 (short), 5 (base) and
    # 6 (fine-tuned) of "GLiNER2 base" -> one tick at 5, named "GLiNER2 base".
    group_centers = data.groupby("base_family", sort=False)["position"].mean()
    base_rows = data[~data["is_finetuned"] & ~data["is_short"]]
    base_names = base_rows.set_index("base_family")["x_axis_label"]
    model_axis = {
        "tickmode": "array",
        "tickvals": group_centers.tolist(),
        "ticktext": base_names[group_centers.index].tolist(),
        "showgrid": False,
    }
    score_axis = {
        "range": [0, 1.16],
        "title": {"text": metric_title},
        "showgrid": True,
        "gridcolor": "rgba(0,0,0,0.08)",
    }
    # Legend of the families (legend) and of the bar patterns (legend2).
    # Vertical bars: families on top, patterns on the right.
    # Horizontal bars (tall figure): the opposite, families listed on the right
    # and patterns in one row on top.
    on_top = {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "center",
        "x": 0.5,
        "font": {"size": 14},
    }
    on_right = {
        "orientation": "v",
        "yanchor": "middle",
        "y": 0.5,
        "xanchor": "left",
        "x": 1.01,
        "font": {"size": 14},
    }
    if horizontal:
        # Tall figure: both legends on the right, in a larger font. Patterns
        # first (top), then the families, below with a small gap.
        right_large = {
            **on_right,
            "yanchor": "top",
            "font": {"size": 18},
            "itemsizing": "constant",
        }
        legends = {
            "legend2": {**right_large, "y": 0.82},
            "legend": {**right_large, "y": 0.70},
        }
    else:
        # Families on top, in columns of two read top to bottom then left to
        # right (BioNER above GLiNER, then GLiNER News above NuNER Zero...),
        # so they follow the bar order. One small vertical legend per column:
        # "legend3", "legend4"... (a horizontal legend fills row by row).
        n_columns = -(-data["generation_group"].nunique() // 2)
        legends = {
            f"legend{3 + column}": {
                **on_top,
                "orientation": "v",
                "xanchor": "left",
                "x": column / n_columns,
            }
            for column in range(n_columns)
        }
        legends["legend2"] = on_right
    if horizontal:
        figure.update_layout(
            hovermode=False,
            barmode="overlay",
            # Model names on the left; height grows with the number of models.
            width=1000,
            height=200 + 22 * len(data),
            margin={"l": 240, "r": 230, "t": 40, "b": 80},
            # Model axis reversed: first model (weakest family) at the top.
            yaxis={
                **model_axis,
                "title": None,
                "range": [len(data) - 0.5, -0.5],
                "tickfont": {"size": 18},
            },
            xaxis={**score_axis, "tickangle": 0},
            **legends,
        )
    else:
        figure.update_layout(
            hovermode=False,
            barmode="overlay",
            width=1000,
            height=550,
            margin={"l": 80, "r": 140, "t": 90, "b": 150},
            xaxis={**model_axis, "tickangle": -45, "range": [-0.5, len(data) - 0.5]},
            yaxis=score_axis,
            **legends,
        )


def add_family_legend(
    figure: go.Figure,
    data: pd.DataFrame,
    family_to_color: dict[str, str],
    proxy_position: dict,
    *,
    horizontal: bool,
) -> None:
    """Add one legend entry per model family, in bar order (empty proxy traces)."""
    for group_index, (group, matches) in enumerate(
        data.groupby("generation_group", sort=False)
    ):
        figure.add_trace(
            go.Scatter(
                **proxy_position,
                mode="markers",
                name=group,
                marker={
                    "size": 13,
                    "symbol": "square",
                    "color": get_family_legend_color(
                        group, family_to_color[matches.iloc[-1]["base_family"]]
                    ),
                },
                showlegend=True,
                # Vertical figure: two families per legend column, see
                # apply_benchmark_layout.
                legend="legend" if horizontal else f"legend{3 + group_index // 2}",
            )
        )
    # Odd number of families: the last column has one family; add an empty
    # entry under it, so that it stays on the first row like the others.
    n_groups = data["generation_group"].nunique()
    if not horizontal and n_groups % 2 == 1:
        figure.add_trace(
            go.Scatter(
                **proxy_position,
                mode="markers",
                name=" ",
                marker={"size": 13, "color": "rgba(0,0,0,0)"},
                showlegend=True,
                legend=f"legend{3 + n_groups // 2}",
            )
        )


def plot_benchmark_gliner_models(
    df: pd.DataFrame,
    human_iaa: float | None,
    metric: str = "f1",
    category: str = "OVERALL_MICRO",
    metadata_path: str | Path | None = None,
    orientation: str = "vertical",
    output_path: str | Path | None = None,
    models: list[str] | None = None,
) -> go.Figure:
    """Plot benchmark bar chart comparing base vs fine-tuned models.

    Fine-tuned models are cross-hatched in both diagonals (x), models
    prompted with short labels ("-short" suffix) are hatched (/); both take
    the color of their base model.

    With `metadata_path`, bars are labeled with the short model names of
    the metadata file instead of the checkpoint names.

    `orientation` is "vertical" (one column per model, scores on the y axis)
    or "horizontal" (one row per model, scores on the x axis).

    With `models`, only these models (checkpoint names, as in the "model"
    column of `df`) are plotted; all models otherwise.

    Returns
    -------
    go.Figure
        A Plotly figure object representing the benchmark comparison of GLiNER models

    Raises
    ------
    ValueError
        If `orientation` is neither "vertical" nor "horizontal".
    """
    if orientation not in ("vertical", "horizontal"):
        msg = f"orientation must be 'vertical' or 'horizontal', not {orientation!r}."
        raise ValueError(msg)
    horizontal = orientation == "horizontal"
    # Resolve mean and standard deviation column names
    metric_col = (
        metric.lower() if metric.lower().endswith("_mean") else f"{metric.lower()}_mean"
    )
    std_col = metric_col.replace("_mean", "_std")
    metric_title = metric.replace("_mean", "").capitalize()
    # Prefix the averaging mode of the F1 only, e.g. "OVERALL_MICRO" + "f1"
    # -> "Micro F1"; Precision and Recall keep their plain name.
    if category.startswith("OVERALL_") and metric_title == "F1":
        averaging = category.removeprefix("OVERALL_").capitalize()
        metric_title = f"{averaging} {metric_title}"
    # Filter category and extract model attributes
    data = df[df["category"] == category].copy()
    if models is not None:
        data = data[data["model"].isin(models)]
    data["base_family"] = data["model"].apply(get_base_family)
    data["generation_group"] = data["base_family"].apply(get_generation_group)
    data["is_finetuned"] = data["model"].str.contains("finetuned", case=False, na=False)
    data["is_short"] = data["model"].str.endswith("-short")
    # Hatched bars: models prompted with short labels, i.e. the "-short"
    # variants, and the NuNER Zero and BioNER models, always prompted with
    # short labels (they were trained on short type names).
    data["uses_short_labels"] = data["is_short"] | data["base_family"].str.startswith(
        ("nuner_", "bioner", "zeroshotbioner")
    )
    model_names = load_model_names(metadata_path) if metadata_path else {}
    data["x_axis_label"] = data["model"].apply(
        lambda s: get_model_display_name(s, model_names)
    )
    data[std_col] = data[std_col].fillna(0.0)
    # Order models from weakest to strongest family, following FAMILY_PALETTE:
    # BioNER, NuNER, GLiNER v1, GLiNER News, ModernGLiNER, GLiNER-BioMed,
    # GLiNER2, GLiNER2.5, OpenBioNER, then ReDefiNER.
    # Within a family: short labels, base, then fine-tuned (next to its base).
    family_order = list(FAMILY_PALETTE)
    family_rank = {fam: i for i, fam in enumerate(family_order)}
    data = (
        data.assign(order=data["base_family"].map(lambda f: family_rank.get(f, 99)))
        .sort_values(
            ["order", "is_finetuned", "is_short"], ascending=[True, True, False]
        )
        .reset_index(drop=True)
    )
    unique_families = list(dict.fromkeys(data["base_family"]))
    default_colors = generate_palette(len(unique_families))
    family_to_color = {
        fam: FAMILY_PALETTE.get(fam, default_colors[i])
        for i, fam in enumerate(unique_families)
    }
    # Bar position of each model: 0, 1, 2... on the model axis. Numbers (not
    # names) so that the bridge paths below can be drawn on this axis.
    data["position"] = range(len(data))
    figure = go.Figure()
    # Add metric bars with visible error bars and refined pattern solidity
    for _, row in data.iterrows():
        val, err = row[metric_col], row[std_col]
        marker = {
            "color": family_to_color[row["base_family"]],
            "line": {"color": "white", "width": 1.2},
            "pattern": {
                "shape": "x"
                if row["is_finetuned"]
                else ("/" if row["uses_short_labels"] else ""),
                "solidity": 0.22,
                "fgcolor": "white",
            },
        }
        add_score_bar(
            figure,
            row["position"],
            val,
            err,
            row["model"],
            marker,
            horizontal=horizontal,
        )
    # Empty legend proxies are placed on the first bar, with no value.
    proxy_position = {"x": [None], "y": [0]} if horizontal else {"x": [0], "y": [None]}
    add_family_legend(
        figure, data, family_to_color, proxy_position, horizontal=horizontal
    )
    # One legend entry per bar pattern present (empty gray proxy bars),
    # in a second legend, vertical on the right of the plot
    for flag, shape, label in (
        ("uses_short_labels", "/", "Short labels"),
        ("is_finetuned", "x", "Fine-tuned"),
    ):
        if data[flag].any():
            figure.add_bar(
                **proxy_position,
                orientation="h" if horizontal else "v",
                name=label,
                # White swatch with dark strokes and no outline; pattern size
                # 6 draws three strokes in the tiny legend swatch.
                marker={
                    "color": "white",
                    "line": {"width": 0},
                    "pattern": {
                        "shape": shape,
                        "size": 6,
                        "solidity": 0.4,
                        "fgcolor": "#1f2937",
                    },
                },
                showlegend=True,
                legend="legend2",
            )
    # Bridge from each base model to its fine-tuned version, with the gain
    for family in unique_families:
        subset = data[(data["base_family"] == family) & ~data["is_short"]].set_index(
            "is_finetuned"
        )
        if False in subset.index and True in subset.index:
            add_finetuning_bridge(
                figure,
                subset.loc[False],
                subset.loc[True],
                metric_col,
                std_col,
                horizontal=horizontal,
            )
    # Add human inter-annotator agreement baseline line with non-overlapping label
    if human_iaa is not None:
        add_human_iaa_line(figure, human_iaa, horizontal=horizontal)
    # Configure publication-ready theme and layout dimensions
    apply_benchmark_layout(figure, data, metric, metric_title, horizontal=horizontal)
    save_figure(figure, output_path)
    return figure


def format_mean_std(mean: pd.Series, std: pd.Series) -> pd.Series:
    """Format mean and standard deviation as mean ± standard deviation.

    Returns
    -------
    pd.Series
        A series of strings formatted as "mean ± std" with two decimal places,
        or only "mean" when the standard deviation is NaN (e.g. zero-shot models).
    """
    formatted = mean.map("{:.2f}".format)
    has_std = std.notna()
    formatted[has_std] += " ± " + std[has_std].map("{:.2f}".format)
    return formatted


def display_gliner_benchmark_table(
    cv_summary_df: pd.DataFrame,
    metadata_path: str | Path,
    sort_by: str = "Micro F1",
    *,
    is_ascending: bool = False,
) -> Styler:
    """Display the GLiNER benchmark table (micro and macro metrics) with model metadata.

    Returns
    -------
    Styler
        One row per model: size, release date, latency, mean ± std of
        micro recall / precision / F1 and macro F1 between folds, micro F1 std
        and micro ΔF1 vs base model, sorted on the `sort_by` column.
    """
    df = cv_summary_df.query("category == 'OVERALL_MICRO'")
    macro_df = cv_summary_df.query("category == 'OVERALL_MACRO'").set_index("model")
    # Metadata ids have an organization prefix ("fastino/gliner2-base-v1").
    meta_df = load_models_metadata(metadata_path)
    meta_df.index = meta_df.index.str.split("/").str[-1]
    model_names = load_model_names(metadata_path)
    # Short label ablation models share the metadata of their base model.
    base_model = df["model"].str.removesuffix("-short")
    std_format = "{:.3f}".format
    table = pd.DataFrame(
        {
            "Model": df["model"].map(lambda s: get_model_display_name(s, model_names)),
            "Size (B)": base_model.map(meta_df["Size (B)"]),
            "Release Date": base_model.map(meta_df["Release Date"]),
            "Latency by entity (s)": df["latency_by_entity_mean"],
            "Recall": format_mean_std(df["recall_mean"], df["recall_std"]),
            "Precision": format_mean_std(df["precision_mean"], df["precision_std"]),
            "Micro F1": format_mean_std(df["f1_mean"], df["f1_std"]),
            "Macro F1": format_mean_std(
                df["model"].map(macro_df["f1_mean"]),
                df["model"].map(macro_df["f1_std"]),
            ),
            "Micro F1 std between seeds": df["f1_std_seeds"].map(
                std_format, na_action="ignore"
            ),
            "Micro F1 std between folds": df["f1_std"].map(
                std_format, na_action="ignore"
            ),
            "ΔF1": df["delta_f1"].map("{:+.2f}".format, na_action="ignore"),
        }
    )

    def sort_key(column: pd.Series) -> pd.Series:
        # Sort "0.80 ± 0.02" on the mean; text columns (model, date) as they are.
        numbers = pd.to_numeric(
            column.astype(str).str.split(" ").str[0], errors="coerce"
        )
        return numbers if numbers.notna().any() else column

    table = table.sort_values(sort_by, ascending=is_ascending, key=sort_key)
    # Number rows from 1 in the sorted order (rank).
    table.index = range(1, len(table) + 1)
    return table.style.format(precision=2, na_rep="-")


def plot_confidence_score_distributions(
    df: pd.DataFrame,
    model_name: str,
    seed: str | int | None = None,
    *,
    log_y: bool = False,
    output_path: str | Path | None = None,
) -> go.Figure:
    """Plot the confidence score histograms of TP and FP for one model and seed.

    Parameters
    ----------
    df : pd.DataFrame
        Per text metrics, with "model", "seed", "tp_scores" and "fp_scores".
    model_name : str
        Model to plot, matched exactly on the "model" column.
    seed : str | int | None
        Training seed to plot. Ignored for zero-shot models, which have a
        single "none" seed.
    log_y : bool
        Log scale on the density axis.
    output_path : str | Path | None
        Image file to save the figure to (format given by the extension).

    Returns
    -------
    go.Figure
        Overlaid TP and FP histograms, one bar per 0.025 bin.
    """
    data = df[df["model"] == model_name]
    if seed is not None and (data["seed"].astype(str) != "none").any():
        data = data[data["seed"].astype(str) == str(seed)]
    bin_size = 0.025
    figure = go.Figure()
    for column, label, color in [
        ("fp_scores", "False Positives", "#e76f51"),
        ("tp_scores", "True Positives", "#2a9d8f"),
    ]:
        scores = np.array([s for group in data[column].dropna() for s in group], float)
        scores = scores[~np.isnan(scores)]
        figure.add_trace(
            go.Histogram(
                x=scores,
                name=f"{label} (N={len(scores):,})",
                histnorm="probability density",
                opacity=0.65,
                marker={"color": color, "line": {"color": "#1f2937", "width": 1}},
                # Bins centred on the ticks (0, 0.025, ..., 1).
                xbins={
                    "start": -bin_size / 2,
                    "end": 1 + bin_size / 2,
                    "size": bin_size,
                },
            )
        )
    axis = {"showline": True, "mirror": True, "linecolor": "black", "ticks": "outside"}
    figure.update_layout(
        template="simple_white",
        barmode="overlay",
        hovermode=False,
        width=1000,
        height=550,
        # Ticks every 0.1, in the middle of a bar.
        xaxis={
            **axis,
            "title": "Confidence Score",
            "range": [-bin_size / 2, 1 + bin_size / 2],
            "tick0": 0,
            "dtick": 0.1,
        },
        yaxis={
            **axis,
            "title": "Density (log scale)" if log_y else "Density",
            "type": "log" if log_y else "linear",
        },
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": 1.02,
            "yanchor": "bottom",
        },
    )
    save_figure(figure, output_path)
    return figure


def flatten_prediction_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the TP and FP score lists into one row per prediction.

    Returns
    -------
    pd.DataFrame
        Columns "model", "seed" ("none" for zero-shot models), "confidence"
        and "is_tp" (1 for a true positive, 0 for a false positive).
    """
    records = []
    for _, row in df.iterrows():
        model_name = row.get("model", row.get("model_name"))
        seed = str(row.get("seed", "none"))
        for column_name, is_tp in (("tp_scores", 1), ("fp_scores", 0)):
            raw = row[column_name]
            if raw is None:
                continue
            records.extend(
                {
                    "model": model_name,
                    "seed": seed,
                    "confidence": float(score),
                    "is_tp": is_tp,
                }
                for score in raw
            )
    return pd.DataFrame(records)


def plot_paper_roc_curves(
    df: pd.DataFrame,
    metadata_path: str | Path | None = None,
    models: list[str] | None = None,
    curve_seed: str | int = 42,
    output_path: str | Path | None = None,
) -> go.Figure:
    """Plot the ROC curves of the confidence scores, TP against FP.

    Parameters
    ----------
    df : pd.DataFrame
        Per text and category metrics, with "tp_scores" and "fp_scores".
    metadata_path : str | Path | None
        Metadata file giving the short model names used in the legend.
    models : list[str] | None
        Keep only these models (exact names of the "model" column).
    curve_seed : str | int
        Seed whose ROC curve is drawn for the fine-tuned models.
    output_path : str | Path | None
        Image file to save the figure to (format given by the extension).

    Returns
    -------
    go.Figure
        ROC curves sorted by AUC, with the perfect and random references.
    """
    preds_df = flatten_prediction_scores(df)
    if models is not None:
        preds_df = preds_df[preds_df["model"].isin(models)]
    curves = []
    for model_name, model_group in preds_df.groupby("model"):
        seeds = dict(list(model_group.groupby("seed")))
        auc = np.mean(
            [roc_auc_score(g["is_tp"], g["confidence"]) for g in seeds.values()]
        )
        # Zero-shot models have a single "none" seed.
        group = seeds.get(str(curve_seed), next(iter(seeds.values())))
        fpr, tpr, _ = roc_curve(group["is_tp"], group["confidence"])
        curves.append((auc, model_name, fpr, tpr))
    fig = go.Figure()
    # References in neutral gray: the palette colors belong to the model families.
    for x, y in (([0, 0, 1], [0, 1, 1]), ([0, 1], [0, 1])):
        fig.add_scatter(
            x=x,
            y=y,
            mode="lines",
            line={"color": "#9E9E9E", "width": 1.5},
            showlegend=False,
        )
    model_names = load_model_names(metadata_path) if metadata_path else {}
    for auc, model_name, fpr, tpr in sorted(
        curves, key=operator.itemgetter(0), reverse=True
    ):
        fig.add_scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"{get_model_display_name(model_name, model_names)} (AUC = {auc:.2f})",
            line={
                "color": FAMILY_PALETTE.get(get_base_family(model_name), "#424242"),
                "width": 2.5,
                "dash": "dash" if "-finetuned" in model_name else "solid",
            },
        )
    reference_font = {"color": "#757575", "size": 10, "family": "Arial"}
    fig.add_annotation(
        x=0.02,
        y=0.97,
        text="<b>PERFECT CLASSIFIER</b>",
        xanchor="left",
        showarrow=False,
        font=reference_font,
    )
    fig.add_annotation(
        x=0.52,
        y=0.48,
        text="<b>RANDOM CLASSIFIER</b>",
        textangle=-36,
        showarrow=False,
        font=reference_font,
    )
    axis = {
        "showgrid": True,
        "gridcolor": "#ECEFF1",
        "linecolor": "#37474F",
        "linewidth": 1,
        "zeroline": False,
    }
    fig.update_layout(
        hovermode=False,
        font_color="black",
        margin={"l": 55, "r": 20, "t": 20, "b": 55},
        xaxis={
            **axis,
            "title": "<b>False Positive Rate</b> (1 - Specificity)",
            "range": [-0.01, 1.01],
        },
        yaxis={
            **axis,
            "title": "<b>True Positive Rate</b> (Sensitivity)",
            "range": [-0.01, 1.02],
        },
        plot_bgcolor="#FFFFFF",
        width=700,
        height=560,
        legend={
            "x": 0.63,
            "y": 0.05,
            "bgcolor": "rgba(255, 255, 255, 0.9)",
            "bordercolor": "#CFD8DC",
            "borderwidth": 1,
            "font": {"size": 10, "family": "Arial"},
        },
    )
    save_figure(fig, output_path)
    return fig


def plot_threshold_impact_heatmap(
    comparison_dataframe: pd.DataFrame,
    metric: str = "f1",
    metadata_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> go.Figure:
    """Plot the metric change due to the confidence threshold, per model and category.

    Green cells: the threshold improves the metric; red cells: it lowers it.
    The color scale is fixed from -1 to 1, centered on 0.

    Parameters
    ----------
    comparison_dataframe : pd.DataFrame
        Output of `benchmark_confidence_threshold_impact`.
    metric : str
        "f1", "precision" or "recall".
    metadata_path : str | Path | None
        Metadata file giving the short model names of the y-axis.
    output_path : str | Path | None
        Image file to save the figure to (format given by the extension).

    Returns
    -------
    go.Figure
        Heatmap with models in rows, categories in columns and the signed
        change written in each cell.
    """
    category_labels = {"OVERALL_MICRO": "Micro avg", "OVERALL_MACRO": "Macro avg"}
    deltas = comparison_dataframe.pivot_table(
        index="model", columns="category", values=f"delta_{metric}"
    )
    # Overall scores first, then the entity categories; models sorted by
    # their micro F1 change (largest gain on top).
    # Alphabetical order, except MOL before FFM.
    entity_order = {"MOL": "0", "FFM": "1"}
    columns = [c for c in category_labels if c in deltas] + sorted(
        (c for c in deltas if c not in category_labels),
        key=lambda c: entity_order.get(c, c),
    )
    # Rows always follow the micro F1 change, whatever the metric, so that the
    # F1, precision and recall heatmaps share the same model order.
    micro = comparison_dataframe[comparison_dataframe["category"] == "OVERALL_MICRO"]
    deltas = deltas.loc[micro.sort_values("delta_f1")["model"], columns]
    model_names = load_model_names(metadata_path) if metadata_path else {}
    threshold = comparison_dataframe["threshold"].iloc[0]
    figure = go.Figure(
        go.Heatmap(
            z=deltas.to_numpy(),
            x=[category_labels.get(c, c) for c in columns],
            y=[get_model_display_name(m, model_names) for m in deltas.index],
            # Round before formatting so that tiny changes print "+0.00", not "-0.00".
            text=deltas.map(
                lambda v: "" if pd.isna(v) else f"{round(v, 2) + 0.0:+.2f}"
            ).to_numpy(),
            texttemplate="%{text}",
            textfont={"size": 10},
            colorscale=[[0.0, "#c0392b"], [0.5, "#ffffff"], [1.0, "#1e8449"]],
            zmid=0,
            # Fixed scale: a change of two scores in [0, 1] is always in
            # [-1, 1], so heatmaps of any metric or threshold are comparable.
            zmin=-1,
            zmax=1,
            xgap=1,
            ygap=1,
            colorbar={
                "title": {
                    "text": f"Δ {metric.capitalize()}<br>(score ≥ {threshold:.2f})"
                },
                "thickness": 12,
            },
        )
    )
    figure.update_layout(
        hovermode=False,
        plot_bgcolor="#e0e0e0",
        paper_bgcolor="white",
        width=900,
        height=max(400, 22 * len(deltas) + 120),
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        xaxis={"side": "top", "tickangle": 0, "tickfont": {"size": 11}},
        yaxis={"tickfont": {"size": 11}},
    )
    save_figure(figure, output_path)
    return figure
