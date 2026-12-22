"""Module for characterizing and visualizing ground truth entity annotations."""

import textwrap
from pathlib import Path
from typing import Literal

import loguru
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import umap
from matplotlib.ticker import FuncFormatter, MaxNLocator
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from mdner_llm.annotations.categories import CATEGORIES, CATEGORY_TITLES
from mdner_llm.annotations.create_embeddings import get_or_create_embeddings
from mdner_llm.visualization.colors import COLORS

# Compact panels with large fonts, readable once three are placed side by side.
PANEL_FIGSIZE = (5, 4)
PANEL_RC = {
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
}
# Fixed axes box (fractions of the figure) so that every panel has the same
# plot area and the same image size; save these panels without bbox="tight".
PANEL_MARGINS = {"left": 0.16, "right": 0.97, "bottom": 0.16, "top": 0.84}
STATS_BOX = {
    "boxstyle": "round,pad=0.4",
    "facecolor": "whitesmoke",
    "edgecolor": "lightgrey",
    "alpha": 0.8,
}


def plot_entity_counts_by_category(
    df: pd.DataFrame,
    output_path: Path | None = None,
    *,
    show_title: bool = True,
) -> plt.Figure:
    """Plot a bar chart showing the total number of entities per category.

    Returns
    -------
    plt.Figure
        The matplotlib figure object containing the category distribution plot.
    """
    total_texts = df["json_file"].nunique()
    summary = df["category"].value_counts().sort_values(ascending=False)
    categories = summary.index.tolist()
    counts = summary.to_numpy()
    # Non-redundant counts: unique entity text (case-insensitive) per category.
    unique_per_cat = df.groupby("category")["entity_normalized"].nunique()
    unique_counts = unique_per_cat.reindex(categories, fill_value=0).to_numpy()
    colors = [COLORS.get(cat, "#cccccc") for cat in categories]
    # Plot distribution with total counts and non-redundant counts.
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(categories))
    bars = ax.bar(x, counts, color=colors, edgecolor="dimgrey")
    ax.bar(
        x,
        unique_counts,
        color=colors,
        edgecolor="dimgrey",
        hatch="///",
        alpha=0.7,
    )
    # Annotate bars with total and non-redundant counts.
    for bar, total, unique in zip(bars, counts, unique_counts, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            total,
            f"{total:,.0f}\n({unique:,.0f})",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    # Set title, labels, and legend.
    total_entities = counts.sum()
    if show_title:
        ax.set_title(
            "Entity counts by category "
            f"({total_texts:,} texts / {total_entities:,} entities)",
            fontsize=15,
        )
    ax.set_ylabel("Entity count", fontsize=13)
    ax.set_ylim(0, max(counts) * 1.2)
    ax.yaxis.set_major_formatter(FuncFormatter("{:,.0f}".format))
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontweight="bold")
    ax.legend(
        handles=[
            mpatches.Patch(
                facecolor="white",
                edgecolor="dimgrey",
                hatch="///",
                label="Non-redundant entities",
            )
        ],
        loc="upper right",
        fontsize=9,
    )
    if output_path:
        # Save the plot.
        fig.savefig(output_path, bbox_inches="tight", dpi=300)
    return fig


def plot_top_entities_per_category(
    df: pd.DataFrame,
    top_n: int = 10,
    output_path: Path | None = None,
) -> plt.Figure:
    """Plot the most frequent names of each category, counted in texts.

    Returns
    -------
    plt.Figure
        Figure with one horizontal bar chart per category.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, (category, title) in zip(axes.T.flat, CATEGORY_TITLES.items(), strict=True):
        # Number of texts mentioning each name.
        counts = (
            df[df["category"] == category]
            .groupby("entity_normalized")["json_file"]
            .nunique()
            .nlargest(top_n)
        )
        bars = ax.barh(counts.index, counts, color=COLORS[category], edgecolor="black")
        ax.bar_label(bars, padding=3, fontsize=13)
        ax.tick_params(axis="y", labelsize=15)
        ax.invert_yaxis()
        ax.margins(x=0.1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontweight="bold", fontsize=16)
        ax.set_xlabel("Number of texts", fontsize=13)
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_per_doc_entity_counts(
    df: pd.DataFrame,
    *,
    non_redundant: bool = False,
    show_labels: bool = True,
    output_path: Path | None = None,
) -> plt.Figure:
    """Plot per-document entity count distributions by category.

    Set show_labels to False to hide the count written above each bar.

    Returns
    -------
    plt.Figure
        Figure containing one histogram per category.
    """
    # Count entities per document and category.
    counts = (
        (
            df.groupby(["category", "json_file"])["entity_normalized"].nunique()
            if non_redundant
            else df.groupby(["category", "json_file"]).size()
        )
        .rename("count")
        .reset_index()
    )
    # Add missing document/category combinations with zero counts.
    # Categories follow CATEGORIES, two per row (MOL and FFM on the first one).
    categories = list(CATEGORIES)
    files = df["json_file"].unique()
    index = pd.MultiIndex.from_product(
        [categories, files],
        names=["category", "json_file"],
    )
    counts = (
        counts.set_index(["category", "json_file"])
        .reindex(index, fill_value=0)
        .reset_index()
    )
    fig, axes = plt.subplots(3, 2, figsize=(18, 15), constrained_layout=True)
    global_max = int(counts["count"].max())
    # Plot one integer-valued histogram per category.
    for axis, (category, group) in zip(
        axes.flat, counts.groupby("category", sort=False), strict=False
    ):
        values = group["count"].astype(int)
        max_val, min_val = values.max(), values.min()
        bars = axis.hist(
            values,
            bins=np.arange(global_max + 2) - 0.5,
            color=COLORS.get(category, "#cccccc"),
            edgecolor="black",
            hatch="//" if non_redundant else None,
        )[2]
        # Label non-zero bars and use integer y-axis ticks.
        if show_labels:
            axis.bar_label(
                bars,
                labels=[f"{int(v):,}" if v else "" for v in bars.datavalues],
                padding=2,
            )
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.xaxis.set_major_formatter(FuncFormatter("{:,.0f}".format))
        axis.yaxis.set_major_formatter(FuncFormatter("{:,.0f}".format))
        axis.set(
            xlabel="Number of entities",
            ylabel="Number of documents",
            xlim=(-0.5, global_max + 0.5),
            xticks=range(0, global_max + 1, 1 if global_max <= 60 else 10),
            title=f"Category {category}\nmin: {min_val:,} max: {max_val:,}",
        )
        axis.title.set_fontweight("bold")
    # Configure overall figure title.
    fig.suptitle(
        "Per-document non-redundant entity counts"
        if non_redundant
        else "Per-document entity counts",
        fontsize=16,
        fontweight="bold",
    )
    # Save the plot.
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, bbox_inches="tight", dpi=300)
    return fig


@plt.rc_context(PANEL_RC)
def plot_categories_per_text_distribution(
    df: pd.DataFrame,
    output_path: Path | None = None,
    logger: "loguru.Logger" = loguru.logger,
    *,
    show_title: bool = True,
) -> plt.Figure:
    """Plot distribution of unique entity categories per text.

    Returns
    -------
    plt.Figure
        Figure containing a stacked bar chart of category diversity distribution.
    """
    # Extract unique text-category pairs,
    # to avoid counting duplicate annotations in the same text.
    unique_pairs = df[["json_file", "category"]].drop_duplicates()
    # Compute the number of unique categories per text file.
    cat_per_file = unique_pairs.groupby("json_file")["category"].nunique()
    n_texts = len(cat_per_file)
    # Keep the order defined in CATEGORIES (unknown categories appended at the end).
    present = set(df["category"])
    all_categories = [cat for cat in CATEGORIES if cat in present] + sorted(
        present - CATEGORIES.keys()
    )
    n_cats = len(all_categories)
    # Warn about texts with low category coverage.
    for fn, count in cat_per_file[cat_per_file <= 1].items():
        logger.warning(f"Text with low category coverage ({count}) in '{fn}'")
    # Assign equal fractional weight to each category present in a text.
    unique_pairs["n_cats"] = unique_pairs["json_file"].map(cat_per_file)
    unique_pairs["weight"] = 1.0 / unique_pairs["n_cats"]
    # Build cross-tabulation of category proportions across distinct category counts.
    # Example:
    # category   MOL   SOFTNAME   FFM
    # n_cats
    # 1         11.0       1.0   0.0  <- Total: 12 docs
    # 2          0.5       0.0   0.5  <- Total: 1 doc
    # 3         0.33      0.33  0.33  <- Total: 1 doc
    pivot = (
        pd.crosstab(
            index=unique_pairs["n_cats"],
            columns=unique_pairs["category"],
            values=unique_pairs["weight"],
            aggfunc="sum",
        )
        .reindex(index=range(1, n_cats + 1), columns=all_categories)
        .fillna(0)
    )
    # Render stacked bar chart showing category compositions per text diversity tier.
    fig, ax = plt.subplots(figsize=PANEL_FIGSIZE)
    fig.subplots_adjust(**PANEL_MARGINS)
    pivot.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=[COLORS.get(color, "#cccccc") for color in pivot.columns],
        edgecolor="black",
        width=0.8,
    )
    # Label each bar with total text count at the top.
    totals = cat_per_file.value_counts().reindex(range(1, n_cats + 1), fill_value=0)
    for idx, total in enumerate(totals):
        if total > 0:
            ax.text(idx, total + 0.2, f"{total:,}", ha="center", va="bottom")
    # Configure plot labels and layout attributes.
    if show_title:
        ax.set_title(
            "Category diversity per document\n"
            f"({n_texts:,} texts / {n_cats} categories)"
        )
    ax.set(
        xlabel="Distinct categories per document",
        ylabel="Number of documents",
    )
    ax.tick_params(axis="x", rotation=0)
    ax.yaxis.set_major_formatter(FuncFormatter("{:,.0f}".format))
    # Two-column legend, above the bars and away from the highest one.
    # Matplotlib fills the legend column by column: reorder the entries so that
    # it reads row by row in the CATEGORIES order (MOL and FFM on the first row).
    handles, labels = ax.get_legend_handles_labels()
    order = [*range(0, len(labels), 2), *range(1, len(labels), 2)]
    legend_side = "left" if totals[1] < totals.max() else "right"
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc=f"upper {legend_side}",
        ncol=2,
        columnspacing=0.8,
        handlelength=1.2,
    )
    ax.set_ylim(top=ax.get_ylim()[1] * 1.25)
    # Save the plot.
    if output_path:
        fig.savefig(output_path, dpi=350)
    # Closed so that Jupyter only shows the returned figure, once.
    plt.close(fig)
    return fig


@plt.rc_context(PANEL_RC)
def plot_text_length_distribution(
    texts_dict: dict[str, str],
    output_path: Path | None = None,
    logger: "loguru.Logger" = loguru.logger,
) -> plt.Figure:
    """Plot histogram of text word lengths.

    Returns
    -------
    plt.Figure
        Figure containing a histogram of text lengths in words.
    """
    # Compute word counts for all texts.
    counts = pd.Series(
        {
            doc_name: len(text_content.split())
            for doc_name, text_content in texts_dict.items()
        }
    )
    # Log warning for length outliers.
    for doc_name, word_count in counts[(counts < 10) | (counts > 500)].items():
        logger.warning(f"Outlier text length in '{doc_name}': {word_count} words")
    # Initialize and populate histogram plot.
    fig, axis = plt.subplots(figsize=PANEL_FIGSIZE)
    fig.subplots_adjust(**PANEL_MARGINS)
    axis.hist(counts, bins=20, color="#4C6EF5", edgecolor="black")
    axis.set(
        title=f"Text length distribution\n({len(counts)} texts / "
        f"{counts.sum():,} words)",
        xlabel="Word count",
        ylabel="Number of documents",
    )
    # Add summary statistics box.
    stats = f"Median: {int(counts.median())}\nMin: {counts.min()}\nMax: {counts.max()}"
    axis.text(
        0.96,
        0.95,
        stats,
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=PANEL_RC["legend.fontsize"],
        bbox=STATS_BOX,
    )
    # Save the plot.
    if output_path:
        fig.savefig(output_path, dpi=350)
    plt.close(fig)
    return fig


@plt.rc_context(PANEL_RC)
def plot_text_similarity_distribution(
    texts_dict: dict[str, str],
    embedding_model: str,
    output_path: Path | None = None,
    logger: "loguru.Logger" = loguru.logger,
) -> plt.Figure:
    """Plot histogram of pairwise cosine similarities between texts based on embeddings.

    Returns
    -------
    plt.Figure
        Figure containing a histogram of pairwise cosine similarities between texts.
    """
    # Compute or load embeddings for the provided texts.
    filenames, norm_embeds = get_or_create_embeddings(
        texts_dict=texts_dict,
        embedding_model=embedding_model,
        embedding_path=Path("../data/groundtruth/embeddings.npz"),
    )
    # Extract pairwise upper-triangle cosine similarities.
    row_indices, col_indices = np.triu_indices(len(filenames), k=1)
    similarities = (norm_embeds @ norm_embeds.T)[row_indices, col_indices]
    # Identify representative pair indices for extremes and median.
    min_pair_idx = int(np.argmin(similarities))
    max_pair_idx = int(np.argmax(similarities))
    med_pair_idx = int(np.abs(similarities - np.median(similarities)).argmin())
    # Log representative similarity examples.
    pair_reports = (
        ("Most dissimilar", min_pair_idx),
        ("Median similarity", med_pair_idx),
        ("Most similar", max_pair_idx),
    )
    for label, pair_index in pair_reports:
        first_doc = filenames[row_indices[pair_index]]
        second_doc = filenames[col_indices[pair_index]]
        score = similarities[pair_index]
        logger.info(f"{label} pair ({score:.3f}): '{first_doc}' and '{second_doc}'")
    # Log alerts for near-duplicate texts.
    for row_idx, col_idx, sim_score in zip(
        row_indices, col_indices, similarities, strict=False
    ):
        if sim_score >= 0.98:
            logger.warning(
                f"Near-duplicate text pair ({sim_score:.3f}): '{filenames[row_idx]}' "
                f"and '{filenames[col_idx]}'"
            )
    # Initialize and populate histogram.
    fig, axis = plt.subplots(figsize=PANEL_FIGSIZE)
    fig.subplots_adjust(**PANEL_MARGINS)
    axis.hist(similarities, bins=25, color="#7048E8", edgecolor="black")
    axis.set(
        xlim=(0, 1),
        title=f"Text similarity distribution\n({len(filenames)} texts / "
        f"{len(similarities):,} pairs)",
        xlabel="Cosine similarity",
        ylabel="Number of document pairs",
    )
    # Add summary statistics text box.
    stats = f"Median: {np.median(similarities):.2f}\nMin: {similarities.min():.2f}"
    stats += f"\nMax: {similarities.max():.2f}"
    axis.text(
        0.96,
        0.95,
        stats,
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=PANEL_RC["legend.fontsize"],
        bbox=STATS_BOX,
    )
    # Save the plot.
    if output_path:
        fig.savefig(output_path, dpi=350)
    plt.close(fig)
    return fig


def plot_embeddings_projection(
    texts_dict: dict[str, str],
    embedding_path: Path = Path("../data/groundtruth/embeddings.npz"),
    embedding_model: str = "openai/text-embedding-3-large",
    method: Literal["tsne", "pca", "umap"] = "tsne",
    output_html_path: Path | None = None,
    max_text_hover_len: int = 2000,
    random_state: int = 42,
    logger: "loguru.Logger" = loguru.logger,
) -> go.Figure:
    """Project embeddings in 2D and plot an interactive scatter plot with hover info.

    Returns
    -------
    go.Figure
        Interactive Plotly figure.

    Raises
    ------
    ValueError
        If an unsupported method is provided.
    """
    # Load or compute embeddings.
    filenames, embeddings = get_or_create_embeddings(
        texts_dict=texts_dict,
        embedding_path=embedding_path,
        embedding_model=embedding_model,
        logger=logger,
    )
    # Reduce dimensions to 2D.
    method_lower = method.lower()
    if method_lower == "pca":
        reducer = PCA(n_components=2, random_state=random_state)
        coords_2d = reducer.fit_transform(embeddings)
        axis_labels = {
            "x": f"PC 1 ({reducer.explained_variance_ratio_[0]:.1%})",
            "y": f"PC 2 ({reducer.explained_variance_ratio_[1]:.1%})",
        }
        method_title = "PCA"
    elif method_lower == "tsne":
        reducer = TSNE(n_components=2, random_state=random_state)
        coords_2d = reducer.fit_transform(embeddings)
        axis_labels = {"x": "t-SNE 1", "y": "t-SNE 2"}
        method_title = "t-SNE"
    elif method_lower == "umap":
        reducer = umap.UMAP(n_components=2, random_state=random_state)
        coords_2d = reducer.fit_transform(embeddings)
        axis_labels = {"x": "UMAP 1", "y": "UMAP 2"}
        method_title = "UMAP"
    else:
        msg = f"Unsupported method '{method}'. Choose from: 'tsne', 'pca', 'umap'."
        raise ValueError(msg)
    # Prepare data & format preview text for tooltip.
    hover_texts = [
        "<br>".join(
            textwrap.wrap(
                textwrap.shorten(
                    texts_dict[fn], width=max_text_hover_len, placeholder="..."
                ),
                width=100,
            )
        )
        for fn in filenames
    ]
    df = pd.DataFrame(
        {
            "filename": filenames,
            "x": coords_2d[:, 0],
            "y": coords_2d[:, 1],
            "preview": hover_texts,
        }
    )
    # Build interactive scatter plot.
    fig = px.scatter(
        df,
        x="x",
        y="y",
        hover_name="filename",
        custom_data=["preview"],
        title=(
            "2D Projection of Document Embeddings "
            f"({method_title}) - {len(filenames)} docs"
        ),
        labels=axis_labels,
        template="plotly_white",
    )
    # Configure hover template.
    fig.update_traces(
        marker={
            "size": 9,
            "color": "#7048E8",
            "opacity": 0.85,
            "line": {"width": 1, "color": "black"},
        },
        hovertemplate="<b>%{hovertext}</b><br><br>%{customdata[0]}<extra></extra>",
    )
    fig.update_layout(width=900, height=650)
    # Save plot as HTML.
    if output_html_path:
        out_p = Path(output_html_path)
        final_path = out_p.with_name(f"{out_p.stem}_{method_lower}{out_p.suffix}")
        final_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(final_path))

    return fig
