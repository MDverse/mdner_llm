"""Module for saving figures to disk."""

from pathlib import Path

import plotly.graph_objects as go


def save_figure(fig: go.Figure, output_path: str | Path | None) -> None:
    """Save a figure (format given by the extension), if a path is given."""
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(output_path, scale=3)
