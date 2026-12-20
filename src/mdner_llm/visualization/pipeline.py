"""Draw the overview figure: (A) the pipeline and (B) the MetaMD web app.

The screenshot of the web app (figures/webapp/metamd_screenshot.png) was taken
after extracting the third example of webapp/config_app.toml.

Layout is computed in inches, so the PDF and PNG outputs are identical.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle

from mdner_llm.visualization.prompt import (
    EDGE_COLOR,
    MUTED_COLOR,
    TEXT_COLOR,
    draw_box,
    line_height,
)

FIG_WIDTH = 7.2
MARGIN = 0.15
TITLE_SIZE = 7.6
TEXT_SIZE = 6.6
LABEL_SIZE = 6.2
# Same palette as the prompt figure.
INPUT_COLOR = "#eef2f7"
PIPELINE_COLOR = "#f7f9fb"
NER_COLOR = "#fdf3e1"
NORMALIZATION_COLOR = "#e9f5ec"
APP_COLOR = "#f3e9f7"
DATABASE_COLOR = "#e6f0fa"
# Height of the diagram above the screenshot (inches).
DIAGRAM_HEIGHT = 2.15


def draw_lines(
    ax: plt.Axes,
    x: float,
    y: float,
    lines: list[str],
    size: float = TEXT_SIZE,
    weight: str = "normal",
) -> float:
    """Draw centered lines from the top position y, one text item per line.

    Returns
    -------
    float
        The y position below the last line.
    """
    for line in lines:
        ax.text(
            x,
            y,
            line,
            fontsize=size,
            fontweight=weight,
            color=TEXT_COLOR,
            ha="center",
            va="top",
            zorder=3,
        )
        y -= line_height(size)
    return y


def draw_card(
    ax: plt.Axes,
    box: tuple[float, float, float, float],
    color: str,
    title: str,
    lines: list[str],
) -> None:
    """Draw a box (x, bottom, width, height) with a bold title and centered lines."""
    x, bottom, width, height = box
    draw_box(ax, x, bottom, width, bottom + height, color, zorder=1)
    title_lines = title.split("\n")
    text_height = (
        line_height(TITLE_SIZE) * len(title_lines)
        + (0.04 if lines else 0)
        + line_height(TEXT_SIZE) * len(lines)
    )
    y = bottom + (height + text_height) / 2
    y = (
        draw_lines(ax, x + width / 2, y, title_lines, size=TITLE_SIZE, weight="bold")
        - 0.04
    )
    draw_lines(ax, x + width / 2, y, lines)


def draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    linestyle: str = "-",
    label_offset: tuple[float, float] = (0, 0.07),
) -> None:
    """Draw an arrow with an optional label at its middle."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            color=EDGE_COLOR,
            linewidth=1.0,
            linestyle=linestyle,
            zorder=2,
        )
    )
    if label:
        ax.text(
            (start[0] + end[0]) / 2 + label_offset[0],
            (start[1] + end[1]) / 2 + label_offset[1],
            label,
            fontsize=LABEL_SIZE,
            style="italic",
            color=MUTED_COLOR,
            ha="center",
            va="center",
            zorder=3,
        )


def draw_database(
    ax: plt.Axes, x: float, bottom: float, width: float, height: float
) -> None:
    """Draw the MDverse database as a cylinder."""
    lid = 0.16
    ax.add_patch(
        Rectangle(
            (x, bottom + lid / 2),
            width,
            height - lid,
            facecolor=DATABASE_COLOR,
            edgecolor="none",
            zorder=1,
        )
    )
    for y in (bottom + lid / 2, bottom + height - lid / 2):
        ax.add_patch(
            Ellipse(
                (x + width / 2, y),
                width,
                lid,
                facecolor=DATABASE_COLOR,
                edgecolor=EDGE_COLOR,
                linewidth=1.0,
                zorder=1,
            )
        )
    for side in (x, x + width):
        ax.plot(
            [side, side],
            [bottom + lid / 2, bottom + height - lid / 2],
            color=EDGE_COLOR,
            linewidth=1.0,
            zorder=1,
        )
    y = bottom + height / 2 + 0.16
    y = (
        draw_lines(ax, x + width / 2, y, ["MDverse"], size=TITLE_SIZE, weight="bold")
        - 0.03
    )
    draw_lines(ax, x + width / 2, y, ["4,870 annotated", "datasets"])


def draw_diagram(ax: plt.Axes, top: float) -> tuple[float, float, float]:
    """Draw the pipeline (A), the database and the web app (B).

    Returns
    -------
    tuple[float, float, float]
        Left, right and bottom of the web app box, for the zoom lines.
    """
    row_a_height = 1.05
    row_a_mid = top - 0.2 - (row_a_height - 0.2) / 2
    row_b_height = 0.62
    row_b_bottom = top - DIAGRAM_HEIGHT + 0.05

    # (A) Pipeline: NER, then normalization.
    pipeline_left, pipeline_width = 1.8, 3.7
    draw_box(
        ax,
        pipeline_left,
        top - row_a_height,
        pipeline_width,
        top,
        PIPELINE_COLOR,
        zorder=0,
    )
    ax.text(
        pipeline_left + pipeline_width / 2,
        top - 0.07,
        "(A)  Extraction and normalization pipeline",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        color=TEXT_COLOR,
        ha="center",
        va="top",
    )
    step_width, step_height = 1.55, 0.66
    step_bottom = row_a_mid - step_height / 2 - 0.02
    ner_box = (pipeline_left + 0.15, step_bottom, step_width, step_height)
    norm_box = (
        pipeline_left + pipeline_width - 0.15 - step_width,
        step_bottom,
        step_width,
        step_height,
    )
    draw_card(
        ax, ner_box, NER_COLOR, "1. NER", ["Fine-tuned NER models", "or harnessed LLMs"]
    )
    draw_card(
        ax,
        norm_box,
        NORMALIZATION_COLOR,
        "2. Normalization",
        ["Hallucination filtering", "Units, names, IDs"],
    )
    step_mid = step_bottom + step_height / 2
    draw_arrow(ax, (ner_box[0] + step_width, step_mid), (norm_box[0], step_mid))

    # MDverse database.
    database_left = pipeline_left + pipeline_width + 0.45
    draw_database(
        ax, database_left, row_a_mid - 0.48, FIG_WIDTH - MARGIN - database_left, 0.96
    )
    draw_arrow(
        ax,
        (pipeline_left + pipeline_width, row_a_mid),
        (database_left, row_a_mid),
        "Populate",
    )

    # (B) Web app.
    app_width = 2.3
    app_left = pipeline_left + (pipeline_width - app_width) / 2
    draw_card(
        ax,
        (app_left, row_b_bottom, app_width, row_b_height),
        APP_COLOR,
        "(B)  MetaMD web app",
        ["Highlights MD parameters", "Flags missing ones"],
    )

    # Input: the dataset descriptions, on the row of the pipeline.
    input_width, input_height = 1.0, 0.46
    input_bottom = row_a_mid - input_height / 2
    draw_card(
        ax,
        (MARGIN, input_bottom, input_width, input_height),
        INPUT_COLOR,
        "Dataset\ndescriptions",
        [],
    )
    input_center = MARGIN + input_width / 2
    draw_arrow(
        ax,
        (MARGIN + input_width, row_a_mid),
        (pipeline_left, row_a_mid),
        "Text input",
        label_offset=(0, 0.08),
    )
    # User input: down from the input box, then right to the web app.
    app_mid = row_b_bottom + row_b_height / 2
    ax.plot(
        [input_center, input_center],
        [input_bottom, app_mid],
        color=EDGE_COLOR,
        linewidth=1.0,
        linestyle="--",
        zorder=2,
    )
    draw_arrow(
        ax,
        (input_center, app_mid),
        (app_left, app_mid),
        "User input",
        linestyle="--",
        label_offset=(0, 0.08),
    )
    # The pipeline is the annotation engine of the web app.
    engine_x = app_left + app_width / 2
    draw_arrow(
        ax,
        (engine_x, top - row_a_height),
        (engine_x, row_b_bottom + row_b_height),
        "Annotation engine",
        linestyle=":",
        label_offset=(0.5, 0),
    )
    return app_left, app_left + app_width, row_b_bottom


def plot_pipeline_figure(
    output_path: str | Path,
    screenshot_path: str | Path = "figures/webapp/metamd_screenshot.png",
) -> None:
    """Draw the pipeline above the web app screenshot and save PDF and PNG."""
    screenshot = plt.imread(str(screenshot_path))
    image_height_px, image_width_px = screenshot.shape[:2]
    image_width = FIG_WIDTH - 2 * MARGIN
    image_height = image_width * image_height_px / image_width_px
    zoom_gap = 0.3
    height = MARGIN + DIAGRAM_HEIGHT + zoom_gap + image_height + MARGIN
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig = plt.figure(figsize=(FIG_WIDTH, height))
        ax = fig.add_axes((0, 0, 1, 1))

        app_left, app_right, app_bottom = draw_diagram(ax, height - MARGIN)

        # Screenshot, framed, with zoom lines from the web app box.
        image_left = (FIG_WIDTH - image_width) / 2
        image_top = app_bottom - zoom_gap
        ax.imshow(
            screenshot,
            extent=(
                image_left,
                image_left + image_width,
                image_top - image_height,
                image_top,
            ),
            interpolation="lanczos",
            zorder=1,
        )
        ax.add_patch(
            Rectangle(
                (image_left, image_top - image_height),
                image_width,
                image_height,
                fill=False,
                edgecolor=EDGE_COLOR,
                linewidth=0.8,
                zorder=2,
            )
        )
        for start, end in (
            (app_left, image_left),
            (app_right, image_left + image_width),
        ):
            ax.plot(
                [start, end],
                [app_bottom, image_top],
                color=EDGE_COLOR,
                linewidth=0.7,
                linestyle="--",
                zorder=0,
            )

        ax.set_xlim(0, FIG_WIDTH)
        ax.set_ylim(0, height)
        ax.axis("off")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path.with_suffix(".pdf"), dpi=300)
        fig.savefig(output_path.with_suffix(".png"), dpi=300)
        plt.close(fig)
