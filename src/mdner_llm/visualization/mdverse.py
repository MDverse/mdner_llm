"""Module for characterizing MDverse from the normalized model predictions.

Entities are DataFrames returned by collect_entities, one row per entity.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from mdner_llm.visualization.colors import COLORS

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
# Venn diagram of 3 circles of radius 1: centers, then positions of the names.
VENN_CENTERS = [(-0.6, 0.5), (0.6, 0.5), (0, -0.5)]
VENN_NAMES = [(-0.9, 1.7), (0.9, 1.7), (0, -1.75)]
# Position of each count, keyed by the models that share the predictions.
VENN_REGIONS = {
    (0,): (-1.05, 0.75),
    (1,): (1.05, 0.75),
    (2,): (0, -1.05),
    (0, 1): (0, 0.95),
    (0, 2): (-0.65, -0.2),
    (1, 2): (0.65, -0.2),
    (0, 1, 2): (0, 0.17),
}


def get_predictions(entities: pd.DataFrame) -> set[tuple]:
    """Get the unique (text, category, normalized name) of a model.

    Returns
    -------
    set[tuple]
        Unique predictions.
    """
    return set(entities[PREDICTION_COLUMNS].itertuples(index=False, name=None))


def plot_venn(
    models: list[tuple[str, pd.DataFrame, str]], output_path: str | Path
) -> None:
    """Plot the predictions shared by 3 models, given as (name, entities, color).

    The size of the circles is fixed: only the counts are informative.
    """
    predictions = [get_predictions(entities) for _, entities, _ in models]
    total = len(set.union(*predictions))
    fig, ax = plt.subplots(figsize=(7, 7))
    for rank, (name, _, color) in enumerate(models):
        ax.add_patch(plt.Circle(VENN_CENTERS[rank], 1, color=color, alpha=0.45))
        label = f"{name}\n({len(predictions[rank]):,})"
        ax.text(*VENN_NAMES[rank], label, ha="center", va="center", fontsize=14)
    for region, position in VENN_REGIONS.items():
        shared = set.intersection(*[predictions[rank] for rank in region])
        others = [predictions[rank] for rank in range(3) if rank not in region]
        count = len(shared.difference(*others))
        label = f"{count:,}\n({count / total:.0%})"
        ax.text(*position, label, ha="center", va="center", fontsize=13)
    ax.set(xlim=(-1.9, 1.9), ylim=(-2, 2), aspect="equal")
    ax.axis("off")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")


def plot_agreement_by_category(
    groups: dict[str, list[pd.DataFrame]], colors: list[str], output_path: str | Path
) -> None:
    """Plot the share of predictions common to all the models of each group."""
    agreement = {}
    for group, models in groups.items():
        predictions = [get_predictions(entities) for entities in models]
        columns = {"columns": PREDICTION_COLUMNS}
        shared = pd.DataFrame(set.intersection(*predictions), **columns)
        found = pd.DataFrame(set.union(*predictions), **columns)
        agreement[group] = (
            100 * shared["category"].value_counts() / found["category"].value_counts()
        )
    df = pd.DataFrame(agreement).sort_values(list(groups)[-1], ascending=False)
    ax = df.plot.bar(width=0.8, figsize=(8, 4.5), rot=0)
    # Pale fill and coloured outline, as in the Venn diagrams.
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


def plot_molecule_combinations(
    molecules: pd.DataFrame, output_path: str | Path, top_n: int = 15
) -> None:
    """Plot the molecular types found together in the texts, as an UpSet plot.

    The colors of a bar are the types of the combination, not their proportions.
    """
    found = pd.crosstab(molecules["json_file"], molecules["molecular_type"]) > 0
    totals = found.sum().sort_values()
    types = totals.index.tolist()
    combinations = found[types].value_counts().head(top_n)
    fig, ((corner, top), (left, dots)) = plt.subplots(
        2, 2, figsize=(11, 7), width_ratios=[1, 4], height_ratios=[1, 1]
    )
    corner.axis("off")
    for x, (is_found, count) in enumerate(combinations.items()):
        rows = [y for y, present in enumerate(is_found) if present]
        colors = [MOLECULE_COLORS[types[y]] for y in rows]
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
        top.bar(x, count, fill=False, edgecolor="black", width=0.6)
        top.text(x, count, f"{count:,}", ha="center", va="bottom")
        dots.scatter([x] * len(types), range(len(types)), s=130, color="lightgrey")
        dots.plot([x, x], [rows[0], rows[-1]], color="black", zorder=2)
    top.set(ylabel="Number of texts", xticks=[], xlim=(-0.6, len(combinations) - 0.4))
    top.set_ylim(0, combinations.max() * 1.05)
    bars = left.barh(types, totals, color=[MOLECULE_COLORS[name] for name in types])
    left.bar_label(bars, fmt="{:,.0f}", padding=3)
    left.set(xlabel="Number of texts", yticks=[], ylim=(-0.6, len(types) - 0.4))
    left.margins(x=0.25)
    left.invert_xaxis()
    for bar_label in left.texts:
        bar_label.set(ha="right", position=(-3, 0))
    dots.set(xticks=[], xlim=top.get_xlim(), ylim=left.get_ylim())
    dots.set_yticks(range(len(types)), types, fontsize=12)
    for ax in (top, left, dots):
        ax.spines[["top", "right", "left"]].set_visible(False)
    dots.spines["bottom"].set_visible(False)
    dots.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")


def plot_category_cooccurrence(entities: pd.DataFrame, output_path: str | Path) -> None:
    """Plot, among the texts with the row category, the % with the column one."""
    found = pd.crosstab(entities["json_file"], entities["category"])[list(COLORS)] > 0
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
    ax.set(xlabel="Also mentions", ylabel="Texts mentioning (number of texts)")
    fig.colorbar(image, label="Texts (%)")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
