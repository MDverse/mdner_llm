"""Draw the structure of the prompt given to the LLMs.

The excerpts below are shortened versions of the prompt files:
docs/prompt_template.md, docs/annotation_rules.md,
docs/minimal_annotation_rules.md and docs/few_shot_examples.md.

Layout is computed in inches with a fixed line pitch, so the PDF and PNG
outputs are identical.
"""

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from mdner_llm.visualization.colors import COLORS

# Figure width and margins (inches).
FIG_WIDTH = 7.2
MARGIN = 0.2
INNER_PAD = 0.14
BLOCK_GAP = 0.1
# Fonts: monospace advance width of DejaVu Sans Mono.
MONO = "DejaVu Sans Mono"
MONO_ADVANCE = 0.62  # 0.602 em, rounded up to keep a right margin
LINE_SPACING = 1.4
BODY_SIZE = 7.0
SMALL_SIZE = 6.6
TITLE_SIZE = 9.5
SUBTITLE_SIZE = 8.5
TEXT_COLOR = "#1f2933"
BODY_COLOR = "#323f4b"
MUTED_COLOR = "#7b8794"
EDGE_COLOR = "#5b6573"
BLOCK_COLORS = {
    "role": "#eef2f7",
    "rules": "#fdf3e1",
    "format": "#eef2f7",
    "examples": "#e9f5ec",
    "task": "#f3e9f7",
}

ROLE_TEXT = (
    "You are a highly specialized Named Entity Recognition (NER) engine "
    "dedicated to extracting entities from Molecular Dynamics (MD) simulation "
    "dataset descriptions or research articles. Your SOLE function is to "
    "analyze the input text and output a valid JSON object containing only "
    "the extracted entities and their categories."
)
FULL_GUIDELINES = (
    "### Molecule: MOL\n"
    "Definition: molecular compounds, including simple molecules, ions, "
    "nucleic acids, proteins, lipids, sugars, polymers and complexes.\n"
    "Rules:\n"
    "1. Exclude whitespace and punctuation around entities\n"
    "7. Exclude generic terms like protein, lipid, water...\n"
    "9. Annotate components of a complex separately\n"
    "Good examples: sodium chloride, 2RH1, POPC\n"
    "Bad examples: lipids (Rule 7)\n"
    "### Force field and model: FFM ...\n"
    "### Software name: SOFTNAME ...\n"
    "(+ SOFTVERS, STIME, STEMP)"
)
MINIMAL_GUIDELINES = (
    "Entity categories (the ONLY allowed):\n"
    "- SOFTNAME: software used (e.g., Gromacs)\n"
    "- SOFTVERS: software version (e.g., 5.0.3)\n"
    "- MOL: molecules, proteins, lipids, ions (e.g., DPPC, GTP)\n"
    "- STIME: duration of the simulation (e.g., 50 ns)\n"
    "- STEMP: temperature (e.g., 300 K)\n"
    "- FFM: force fields or models (e.g., CHARMM36, TIP3P)\n"
    "Strict extraction rules:\n"
    "- Verbatim extraction\n"
    "- Precision & minimalism\n"
    "- No punctuation\n"
    "- No invention"
)
OUTPUT_FORMAT_TEXT = (
    "ABSOLUTELY DO NOT output any text, explanation, reasoning, or markdown. "
    "The output MUST be a valid JSON object:\n"
    '{"entities": [{"category": "MOL", "text": "cholesterol"}, '
    '{"category": "FFM", "text": "MARTINI"}, ...]}'
)
EXAMPLE_INPUT = (
    "Short molecular dynamics of a peptide inside a pure DMPC membrane. "
    "1 ns of molecular dynamics simulation of a 19-residue peptide inside a "
    "pure DMPC membrane, performed at the NPT ensemble - 1 atm at 310K [...] "
    "Both the peptide and DMPC were parameterized using the GROMOS 54A7, "
    "while SPC was used for water. [...]"
)
EXAMPLE_OUTPUT = (
    '{"entities": [{"category": "MOL", "text": "DMPC"}, '
    '{"category": "STIME", "text": "1 ns"}, '
    '{"category": "STEMP", "text": "310K"}, '
    '{"category": "FFM", "text": "GROMOS 54A7"}, '
    '{"category": "FFM", "text": "SPC"}, ...]}'
)
TASK_TEXT = (
    "Identify and extract Molecular Dynamics simulation entities in the following text:"
)


def line_height(size: float) -> float:
    """Return the height of one text line (inches) for a font size (points).

    Returns
    -------
    float
        The line pitch in inches.
    """
    return size * LINE_SPACING / 72


def chars_per_line(width: float, size: float) -> int:
    """Return how many monospace characters fit in a width (inches).

    Returns
    -------
    int
        The maximum number of characters per line.
    """
    return int(width / (MONO_ADVANCE * size / 72))


def wrap_text(text: str, width: float, size: float) -> list[str]:
    """Wrap a text, keeping its line breaks, to fit a width (inches).

    Returns
    -------
    list[str]
        The wrapped lines.
    """
    max_chars = chars_per_line(width, size)
    lines = []
    for paragraph in text.split("\n"):
        lines += textwrap.wrap(paragraph, max_chars) or [""]
    return lines


def draw_lines(
    ax: plt.Axes,
    x: float,
    y: float,
    lines: list[str],
    size: float = BODY_SIZE,
    color: str = BODY_COLOR,
) -> float:
    """Draw monospace lines from the top position y, one text item per line.

    Returns
    -------
    float
        The y position below the last line.
    """
    for line in lines:
        ax.text(x, y, line, fontsize=size, family=MONO, color=color, va="top")
        y -= line_height(size)
    return y


def draw_label(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    size: float,
    style: str = "normal",
    weight: str = "bold",
    color: str = TEXT_COLOR,
) -> float:
    """Draw a one-line label from the top position y.

    Returns
    -------
    float
        The y position below the label.
    """
    ax.text(
        x, y, text, fontsize=size, fontweight=weight, style=style, color=color, va="top"
    )
    return y - line_height(size)


def draw_box(
    ax: plt.Axes,
    x: float,
    bottom: float,
    width: float,
    top: float,
    face: str,
    linestyle: str = "-",
    linewidth: float = 1.0,
    edge: str = EDGE_COLOR,
    zorder: int = 0,
) -> None:
    """Draw a rounded box behind the text, between bottom and top."""
    ax.add_patch(
        FancyBboxPatch(
            (x, bottom),
            width,
            top - bottom,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor=face,
            edgecolor=edge,
            linewidth=linewidth,
            linestyle=linestyle,
            zorder=zorder,
        )
    )


def draw_block_header(
    ax: plt.Axes, top: float, number: str, title: str, tag: str | None = None
) -> float:
    """Draw the number and title of a block, and its template variable.

    Returns
    -------
    float
        The y position below the header.
    """
    y = top - INNER_PAD
    if tag:
        ax.text(
            FIG_WIDTH - MARGIN - INNER_PAD,
            y,
            tag,
            fontsize=7.5,
            family=MONO,
            color=MUTED_COLOR,
            va="top",
            ha="right",
        )
    return (
        draw_label(ax, MARGIN + INNER_PAD, y, f"{number}  {title}", TITLE_SIZE) - 0.05
    )


def draw_guidelines_column(
    ax: plt.Axes,
    x: float,
    top: float,
    width: float,
    title: str,
    subtitle: str,
    body: str,
) -> float:
    """Draw the text of one guidelines variant.

    Returns
    -------
    float
        The y position below its text.
    """
    y = draw_label(ax, x + INNER_PAD, top - INNER_PAD, title, SUBTITLE_SIZE)
    y = (
        draw_label(
            ax,
            x + INNER_PAD,
            y,
            subtitle,
            7,
            style="italic",
            weight="normal",
            color=MUTED_COLOR,
        )
        - 0.05
    )
    lines = wrap_text(body, width - 2 * INNER_PAD, SMALL_SIZE)
    return draw_lines(ax, x + INNER_PAD, y, lines, size=SMALL_SIZE)


def draw_rules_block(ax: plt.Axes, top: float) -> float:
    """Draw block 2 with the full and minimal guidelines side by side.

    Returns
    -------
    float
        The y position of the bottom of the block.
    """
    y = draw_block_header(ax, top, "2", "Annotation rules", "{{ guidelines }}")
    gap = 0.3
    inner_width = FIG_WIDTH - 2 * (MARGIN + INNER_PAD)
    column_width = (inner_width - gap) / 2
    left = MARGIN + INNER_PAD
    right = left + column_width + gap
    bottom = (
        min(
            draw_guidelines_column(
                ax,
                left,
                y,
                column_width,
                "Full guidelines",
                "~190 lines, one section per category",
                FULL_GUIDELINES,
            ),
            draw_guidelines_column(
                ax,
                right,
                y,
                column_width,
                "Minimal guidelines",
                "~20 lines",
                MINIMAL_GUIDELINES,
            ),
        )
        - INNER_PAD
        + 0.05
    )
    for x in (left, right):
        draw_box(
            ax,
            x,
            bottom,
            column_width,
            y,
            "white",
            linestyle="--",
            linewidth=0.8,
            zorder=1,
        )
    ax.text(
        FIG_WIDTH / 2,
        (y + bottom) / 2,
        "or",
        fontsize=SUBTITLE_SIZE,
        style="italic",
        color=MUTED_COLOR,
        ha="center",
        va="center",
    )
    draw_box(
        ax,
        MARGIN,
        bottom - INNER_PAD,
        FIG_WIDTH - 2 * MARGIN,
        top,
        BLOCK_COLORS["rules"],
    )
    return bottom - INNER_PAD


def draw_text_block(
    ax: plt.Axes,
    top: float,
    number: str,
    title: str,
    color: str,
    text: str,
    tag: str | None = None,
) -> float:
    """Draw a block made of a header and a paragraph, with its box.

    Returns
    -------
    float
        The y position of the bottom of the block.
    """
    y = draw_block_header(ax, top, number, title, tag)
    lines = wrap_text(text, FIG_WIDTH - 2 * (MARGIN + INNER_PAD), BODY_SIZE)
    bottom = draw_lines(ax, MARGIN + INNER_PAD, y, lines) - INNER_PAD + 0.04
    draw_box(ax, MARGIN, bottom, FIG_WIDTH - 2 * MARGIN, top, color)
    return bottom


def draw_examples_block(ax: plt.Axes, top: float) -> float:
    """Draw block 4 with the first few-shot example.

    Returns
    -------
    float
        The y position of the bottom of the block.
    """
    x = MARGIN + INNER_PAD
    width = FIG_WIDTH - 2 * x
    y = draw_block_header(ax, top, "4", "Few-shot examples (3 texts)", "{{ examples }}")
    y = draw_label(ax, x, y, "Example 1: input text", 7.5) - 0.03
    y = draw_lines(ax, x, y, wrap_text(EXAMPLE_INPUT, width, BODY_SIZE)) - 0.06
    y = draw_label(ax, x, y, "Example 1: output", 7.5) - 0.03
    y = draw_lines(ax, x, y, wrap_text(EXAMPLE_OUTPUT, width, BODY_SIZE)) - 0.06
    y = draw_label(
        ax,
        x,
        y,
        "Examples 2 and 3 ...",
        7.2,
        style="italic",
        weight="normal",
        color=MUTED_COLOR,
    )
    bottom = y - INNER_PAD + 0.04
    draw_box(ax, MARGIN, bottom, FIG_WIDTH - 2 * MARGIN, top, BLOCK_COLORS["examples"])
    return bottom


def draw_task_block(ax: plt.Axes, top: float, input_text: str) -> float:
    """Draw block 5 with the task and the text to annotate.

    Returns
    -------
    float
        The y position of the bottom of the block.
    """
    x = MARGIN + INNER_PAD
    width = FIG_WIDTH - 2 * x
    y = draw_block_header(ax, top, "5", "Task to execute", "+ input text")
    y = draw_lines(ax, x, y, wrap_text(TASK_TEXT, width, BODY_SIZE)) - 0.06
    y = draw_lines(ax, x, y, wrap_text(input_text, width, BODY_SIZE), color=TEXT_COLOR)
    bottom = y - INNER_PAD + 0.04
    draw_box(ax, MARGIN, bottom, FIG_WIDTH - 2 * MARGIN, top, BLOCK_COLORS["task"])
    return bottom


def draw_entity_chip(
    ax: plt.Axes, x: float, y: float, category: str, text: str
) -> float:
    """Draw one entity as a chip colored by category, centered on y.

    Returns
    -------
    float
        The x position of the right edge of the chip.
    """
    label = f"{category}: {text}"
    size = 7.0
    width = len(label) * MONO_ADVANCE * size / 72 + 0.16
    height = 0.2
    draw_box(
        ax,
        x,
        y - height / 2,
        width,
        y + height / 2,
        COLORS[category],
        linewidth=0.6,
        edge="#9aa5b1",
        zorder=1,
    )
    ax.text(
        x + width / 2,
        y,
        label,
        fontsize=size,
        family=MONO,
        color=TEXT_COLOR,
        ha="center",
        va="center",
    )
    return x + width


def draw_output_block(
    ax: plt.Axes, top: float, entities: list[tuple[str, str]]
) -> float:
    """Draw the arrow from the prompt and the expected entities.

    Returns
    -------
    float
        The y position of the bottom of the block.
    """
    arrow_length = 0.32
    ax.add_patch(
        FancyArrowPatch(
            (FIG_WIDTH / 2, top - 0.04),
            (FIG_WIDTH / 2, top - arrow_length),
            arrowstyle="-|>",
            mutation_scale=12,
            color=EDGE_COLOR,
            linewidth=1.2,
        )
    )
    ax.text(
        FIG_WIDTH / 2 + 0.1,
        top - arrow_length / 2,
        "LLM",
        fontsize=SUBTITLE_SIZE,
        fontweight="bold",
        color=EDGE_COLOR,
        va="center",
    )
    box_top = top - arrow_length - 0.04
    y = (
        draw_label(
            ax,
            MARGIN + INNER_PAD,
            box_top - INNER_PAD,
            "Expected entities (JSON)",
            TITLE_SIZE,
        )
        - 0.16
    )
    x = MARGIN + INNER_PAD
    for category, text in entities:
        x = draw_entity_chip(ax, x, y, category, text) + 0.08
    bottom = y - 0.1 - INNER_PAD
    draw_box(ax, MARGIN, bottom, FIG_WIDTH - 2 * MARGIN, box_top, "white")
    return bottom


def load_example_text(annotation_path: Path) -> tuple[str, list[tuple[str, str]]]:
    """Load a ground-truth text and its unique (category, text) entities.

    Returns
    -------
    tuple[str, list[tuple[str, str]]]
        The raw text and its entities, without duplicates, in order.
    """
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    entities = [
        (entity["category"], entity["text"]) for entity in annotation["entities"]
    ]
    return annotation["raw_text"].strip(), list(dict.fromkeys(entities))


def plot_prompt_structure(
    output_path: str | Path,
    annotation_path: str | Path = "data/groundtruth/zenodo_13287.json",
) -> None:
    """Draw the structure of the LLM prompt and save it (PDF and PNG).

    The text of block 5 and the expected entities are read from a
    ground-truth annotation file.
    """
    input_text, entities = load_example_text(Path(annotation_path))
    height = 14.0  # Drawing canvas; the saved figure is cropped to content.
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig = plt.figure(figsize=(FIG_WIDTH, height))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, FIG_WIDTH)
        ax.set_ylim(0, height)
        ax.axis("off")

        top = height - MARGIN
        top = (
            draw_text_block(
                ax, top, "1", "Role definition", BLOCK_COLORS["role"], ROLE_TEXT
            )
            - BLOCK_GAP
        )
        top = draw_rules_block(ax, top) - BLOCK_GAP
        top = draw_text_block(
            ax,
            top,
            "3",
            "Output format (mandatory)",
            BLOCK_COLORS["format"],
            OUTPUT_FORMAT_TEXT,
        )
        top = draw_examples_block(ax, top - BLOCK_GAP) - BLOCK_GAP
        top = draw_task_block(ax, top, input_text)
        bottom = draw_output_block(ax, top, entities)

        # Crop the canvas to the drawn content.
        ax.set_ylim(bottom - MARGIN, height)
        fig.set_size_inches(FIG_WIDTH, height - bottom + MARGIN)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path.with_suffix(".pdf"))
        fig.savefig(output_path.with_suffix(".png"), dpi=300)
        plt.close(fig)
