"""Export the LLM benchmark table (one row per model) as a zipped HTML page."""

import zipfile
from datetime import UTC, datetime
from pathlib import Path

import click
import pandas as pd
from itables import to_html_datatable

from mdner_llm.common import ensure_dir
from mdner_llm.visualization.llm import display_benchmark_table


@click.command()
@click.option(
    "--benchmark-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Benchmark table of the LLMs (benchmark_models.csv).",
)
@click.option(
    "--metadata-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Model metadata (data/models_metadata.json).",
)
@click.option(
    "--target-nb-texts",
    type=click.IntRange(min=1),
    required=True,
    help="Number of MDverse texts used to extrapolate time and cost.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    callback=ensure_dir,
    required=True,
    help="Directory of the HTML page and of the zip file.",
)
def run_main_from_cli(
    benchmark_path: Path,
    metadata_path: Path,
    target_nb_texts: int,
    output_dir: Path,
) -> None:
    """Write benchmark_models.html and benchmark_models_<YYYY-MM-DD>.zip."""
    # Same table as in the notebook.
    table = display_benchmark_table(
        pd.read_csv(benchmark_path),
        category="OVERALL_MICRO",
        sort_by="Micro F1",
        target_nb_texts=target_nb_texts,
        metadata_path=metadata_path,
    )
    # Export the table as an HTML page, with interactive sorting and filtering.
    table_html = to_html_datatable(table, connected=True, allow_html=True)
    html_path = output_dir / "benchmark_models.html"
    html_path.write_text(
        "<!DOCTYPE html>\n<html><head><meta charset='utf-8'>"
        "<title>LLM benchmark</title></head>"
        f"<body>{table_html}</body></html>\n",
        encoding="utf-8",
    )
    # Zip with the date of the export, e.g. benchmark_models_2026-12-23.zip.
    today = datetime.now(UTC).date().isoformat()
    zip_path = output_dir / f"benchmark_models_{today}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(html_path, arcname=html_path.name)


if __name__ == "__main__":
    run_main_from_cli()
