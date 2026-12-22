"""Module for characterizing MDverse from the normalized model predictions.

Entities are DataFrames returned by collect_entities, one row per entity.
"""

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib_venn import venn2, venn2_circles, venn3, venn3_circles
from matplotlib_venn.layout.venn2 import DefaultLayoutAlgorithm as Venn2Layout
from matplotlib_venn.layout.venn3 import DefaultLayoutAlgorithm as Venn3Layout

from mdner_llm.annotations.categories import CATEGORIES
from mdner_llm.visualization.complementarity_analysis import compute_pairwise_agreement

PREDICTION_COLUMNS = ["json_file", "category", "entity_normalized"]
# Proteins, lipids, ions, carbohydrates and nucleic acids: colors of the figure of
# molecular compositions in MDverse files.
MOLECULE_COLORS = {
    "Protein": "#aa312f",
    "Small molecule": "#5fa8a0",
    "Lipid": "#eeae44",
    "Ion": "#cd93ba",
    "Material, polymer": "#9c8171",
    "Carbohydrate": "#61af58",
    "Nucleic acid": "#7a84a8",
    "PDB ID": "#e3a39c",
    "Gas, aerosol": "#a9d3e6",
    "Undefined": "#b5b5b5",
}


def get_predictions(entities: pd.DataFrame) -> set[tuple]:
    """Get the unique (text, category, normalized name) of a model.

    Returns
    -------
    set[tuple]
        Unique predictions.
    """
    return set(entities[PREDICTION_COLUMNS].itertuples(index=False, name=None))


def compute_models_agreement(
    models: dict[str, pd.DataFrame], category: str | None = None
) -> pd.DataFrame:
    """Compute the agreement (%) between the predictions of each pair of models.

    Returns
    -------
    pd.DataFrame
        Square matrix of intersection over union percentages, one row per model.
    """
    predictions = pd.Series(
        {
            name: get_predictions(
                entities
                if category is None
                else entities.query("category == @category")
            )
            for name, entities in models.items()
        }
    )
    return compute_pairwise_agreement(predictions, list(models))


def format_venn_count(count: int, total: int) -> str:
    """Format the count of a Venn region with its share of the total.

    Returns
    -------
    str
        Count and percentage, on two lines.
    """
    return f"{count:,}\n({count / total:.0%})"


def plot_venn(
    models: list[tuple[str, pd.DataFrame, str]], output_path: str | Path
) -> None:
    """Plot the predictions shared by 2 or 3 models, given as (name, entities, color).

    The size of the circles is fixed: only the counts are informative.
    """
    predictions = []
    names = []
    for name, entities, _ in models:
        predictions.append(get_predictions(entities))
        names.append(name)
    # Predictions found by at least one model: denominator of the percentages.
    total = len(set.union(*predictions))
    # All the regions get the same size, otherwise the circles are distorted.
    if len(models) == 2:
        venn, venn_circles = venn2, venn2_circles
        layout = Venn2Layout(fixed_subset_sizes=(1, 1, 1))
    else:
        venn, venn_circles = venn3, venn3_circles
        layout = Venn3Layout(fixed_subset_sizes=(1, 1, 1, 1, 1, 1, 1))
    fig, ax = plt.subplots(figsize=(7, 7))
    # Draw the regions with their counts, and the name of each model with its total.
    diagram = venn(
        predictions,
        set_labels=[
            f"{name}\n({len(found):,})"
            for name, found in zip(names, predictions, strict=True)
        ],
        subset_label_formatter=partial(format_venn_count, total=total),
        layout_algorithm=layout,
        ax=ax,
    )
    # The regions are drawn with blended colors: hide them and fill the circles
    # instead, so that the overlaps get darker.
    for region in diagram.patches:
        if region:
            region.set_visible(False)
    circles = venn_circles(predictions, layout_algorithm=layout, ax=ax)
    for circle, (_, _, color) in zip(circles, models, strict=True):
        circle.set(facecolor=color, edgecolor=color, alpha=0.45, linewidth=1)
    # Font sizes; centered names would overlap below the 2 circles.
    for label in diagram.set_labels:
        label.set_fontsize(14)
        if len(models) == 3:
            label.set_horizontalalignment("center")
    for label in diagram.subset_labels:
        if label:
            label.set_fontsize(13)
    ax.set_title(f"{total:,} unique predictions", fontsize=14)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")


def plot_agreement_by_category(
    groups: dict[str, list[pd.DataFrame]], colors: list[str], output_path: str | Path
) -> None:
    """Plot the share of predictions common to all the models of each group."""
    agreement = {}
    for group, models in groups.items():
        predictions = [get_predictions(entities) for entities in models]
        columns = {"columns": PREDICTION_COLUMNS}
        # Predictions found by all the models, and by at least one of them.
        shared = pd.DataFrame(set.intersection(*predictions), **columns)
        found = pd.DataFrame(set.union(*predictions), **columns)
        # Percentage per category: the two counts are aligned on the category names.
        agreement[group] = (
            100 * shared["category"].value_counts() / found["category"].value_counts()
        )
    # One row per category, in the order of CATEGORIES, one column per group.
    df = pd.DataFrame(agreement).reindex(list(CATEGORIES))
    ax = df.plot.bar(width=0.8, figsize=(8, 4.5), rot=0)
    # One set of bars per group: pale fill and colored outline, as in the Venn diagrams.
    for bars, color in zip(ax.containers, colors, strict=True):
        plt.setp(bars, facecolor=(color, 0.45), edgecolor=color)
        ax.bar_label(bars, fmt="%.0f", padding=2)
    ax.legend(frameon=False)
    ax.set(xlabel="", ylabel="Predictions common to all models (%)", ylim=(0, 100))
    ax.spines[["top", "right"]].set_visible(False)
    ax.figure.savefig(output_path, dpi=300, bbox_inches="tight")


def summarize_molecules(
    molecules: pd.DataFrame, type_column: str = "molecular_type"
) -> pd.DataFrame:
    """Count the MOL entities of each molecular type.

    Returns
    -------
    pd.DataFrame
        One row per molecular type, and a total row.
    """
    summary = molecules.groupby(type_column).agg(
        entities=("entity", "size"),
        unique_entities=("entity_normalized", "nunique"),
        unique_datasets=("json_file", "nunique"),
        examples=("entity", lambda names: ", ".join(names.value_counts().index[:3])),
    )
    summary.insert(1, "share_of_MOL", summary["entities"] / len(molecules))
    summary = summary.sort_values("entities", ascending=False)
    summary.loc["Total"] = [
        len(molecules),
        1.0,
        molecules["entity_normalized"].nunique(),
        molecules["json_file"].nunique(),
        "",
    ]
    return summary.reset_index()


def plot_combinations(
    entities: pd.DataFrame,
    output_path: str | Path,
    top_n: int = 15,
    type_column: str = "molecular_type",
    type_colors: dict[str, str] = MOLECULE_COLORS,
    order: list[str] | None = None,
) -> None:
    """Plot the types (of `type_column`) found together in the texts, as an UpSet plot.

    The colors of a bar are the types of the combination, not their proportions.
    The types are shown from top to bottom in `order`, by frequency if not given.
    """
    # One row per text, one column per type: True if the text mentions the type.
    found = pd.crosstab(entities["json_file"], entities[type_column]) > 0
    # Number of texts mentioning each type, from the rarest to the most frequent.
    totals = found.sum().sort_values()
    # The first row is drawn at the bottom: reverse the order to read it top-down.
    if order:
        totals = totals.reindex(order[::-1])
    types = totals.index.tolist()
    # Number of texts with exactly the same set of types, for the top combinations.
    combinations = found[types].value_counts().head(top_n)
    # Top: size of the combinations. Left: totals per type. Dots: types combined.
    fig, ((corner, top), (left, dots)) = plt.subplots(
        2, 2, figsize=(11, 7), width_ratios=[1, 4], height_ratios=[1, 1]
    )
    corner.axis("off")
    # One column per combination: its bar on top, its dots below.
    for x, (is_found, count) in enumerate(combinations.items()):
        # Rows (types) that belong to the combination.
        rows = [y for y, present in enumerate(is_found) if present]
        colors = [type_colors[types[y]] for y in rows]
        dots.scatter([x] * len(rows), rows, s=130, c=colors, edgecolor="k", zorder=3)
        # Gradient of the types, in the order of the dots (one type: same color twice).
        gradient = colors if len(colors) > 1 else colors * 2
        top.imshow(
            np.linspace(0, 1, 256)[:, None],
            cmap=LinearSegmentedColormap.from_list("types", gradient),
            extent=(x - 0.3, x + 0.3, 0, count),
            origin="lower",
            aspect="auto",
        )
        # Outline of the bar and number of texts, over the gradient.
        top.bar(x, count, fill=False, edgecolor="black", width=0.6)
        top.text(x, count, f"{count:,}", ha="center", va="bottom")
        # Grey dots for the absent types, and a line linking the types found.
        dots.scatter([x] * len(types), range(len(types)), s=130, color="lightgrey")
        dots.plot([x, x], [rows[0], rows[-1]], color="black", zorder=2)
    top.set(ylabel="Number of texts", xticks=[], xlim=(-0.6, len(combinations) - 0.4))
    top.set_ylim(0, combinations.max() * 1.05)
    # Total number of texts per type, with the bars growing to the left.
    bars = left.barh(types, totals, color=[type_colors[name] for name in types])
    left.bar_label(bars, fmt="{:,.0f}", padding=3)
    left.set(xlabel="Number of texts", yticks=[], ylim=(-0.6, len(types) - 0.4))
    left.margins(x=0.25)
    left.invert_xaxis()
    # The axis is inverted: move the labels to the left end of the bars.
    for bar_label in left.texts:
        bar_label.set(ha="right", position=(-3, 0))
    # Align the dots with the bars of the two other panels.
    dots.set(xticks=[], xlim=top.get_xlim(), ylim=left.get_ylim())
    dots.set_yticks(range(len(types)), types, fontsize=12)
    # Remove the frames and the ticks.
    for ax in (top, left, dots):
        ax.spines[["top", "right", "left"]].set_visible(False)
    dots.spines["bottom"].set_visible(False)
    dots.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")


def plot_category_cooccurrence(entities: pd.DataFrame, output_path: str | Path) -> None:
    """Plot, among the texts with the row category, the % with the column one."""
    found = (
        pd.crosstab(entities["json_file"], entities["category"])[list(CATEGORIES)] > 0
    )
    n_texts = found.sum()
    both = found.astype(int).T @ found.astype(int)
    percents = 100 * both.div(n_texts, axis=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(percents, cmap="Purples", vmin=0, vmax=100)
    for row in range(len(percents)):
        for column in range(len(percents)):
            value = percents.iloc[row, column]
            color = "white" if value > 60 else "black"
            ax.text(column, row, f"{value:.0f}", ha="center", va="center", color=color)
    labels = [f"{category} ({count:,})" for category, count in n_texts.items()]
    ax.set_xticks(range(len(percents)), percents.columns, rotation=30)
    ax.set_yticks(range(len(percents)), labels)
    ax.set(
        xlabel="... that also mention this category",
        ylabel="Texts mentioning this category (number)",
    )
    fig.colorbar(image, label="% of row texts")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
