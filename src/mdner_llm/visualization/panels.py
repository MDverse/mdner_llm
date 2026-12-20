"""Assemble exported images into one multi-panel figure."""

import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Light grey image drawn in place of a missing file.
MISSING_IMAGE = np.full((300, 400, 3), 0.85)


def assemble_panels(
    rows: list[list[Path]],
    output_path: Path,
    width: float = 16,
) -> plt.Figure:
    """Assemble images into one figure, labelled A, B, C... row by row.

    Each row fills the figure width, its images side by side with the same
    height. A missing image is drawn as a grey box with its file name.
    For example, rows=[[screenshot], [plot_1, plot_2, plot_3]] gives panel A
    on top at full width, and panels B, C and D below it.

    Parameters
    ----------
    rows : list[list[Path]]
        Image paths, one list per row, from left to right.
    output_path : Path
        Output image path (PNG, PDF or SVG).
    width : float
        Figure width in inches; the height follows from the images.

    Returns
    -------
    plt.Figure
        The assembled figure.
    """
    images = [
        [plt.imread(path) if Path(path).exists() else MISSING_IMAGE for path in row]
        for row in rows
    ]
    # Row height that fits its images at full width, so no blank gap is left.
    row_heights = [
        width / sum(image.shape[1] / image.shape[0] for image in row_images)
        for row_images in images
    ]
    fig = plt.figure(figsize=(width, sum(row_heights) * 1.05))
    grid = fig.add_gridspec(len(rows), 1, height_ratios=row_heights, hspace=0.05)
    labels = iter(string.ascii_uppercase)
    for row_index, (row_paths, row_images) in enumerate(zip(rows, images, strict=True)):
        aspects = [image.shape[1] / image.shape[0] for image in row_images]
        row_grid = grid[row_index].subgridspec(
            1, len(row_paths), wspace=0, width_ratios=aspects
        )
        for col_index, (path, image) in enumerate(
            zip(row_paths, row_images, strict=True)
        ):
            ax = fig.add_subplot(row_grid[col_index])
            ax.set_axis_off()
            # Align the tops of panels whose aspects differ slightly.
            ax.set_anchor("N")
            ax.imshow(image)
            if not Path(path).exists():
                ax.text(
                    0.5,
                    0.5,
                    f"Missing:\n{Path(path).name}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
            # Inside the top-left corner, so it never spills over a neighbour.
            ax.text(
                0,
                1,
                next(labels),
                transform=ax.transAxes,
                fontsize=20,
                fontweight="bold",
                ha="left",
                va="top",
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig
