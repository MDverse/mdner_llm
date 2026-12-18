"""Compare two molecule databases classified by two tools."""

from pathlib import Path

import click
import pandas as pd

from mdner_llm.logger import create_logger


@click.command()
@click.option(
    "--tool1-db-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to the JSON database created by tool1.",
)
@click.option(
    "--tool1-name",
    type=str,
    required=True,
    help="Name of tool1, for instance: jev, qwen...",
)
@click.option(
    "--tool2-db-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to the JSON database created by tool2.",
)
@click.option(
    "--tool2-name",
    type=str,
    required=True,
    help="Name of tool2, for instance: jev, qwen...",
)
def run_main_from_cli(
    tool1_db_path: Path, tool1_name: str, tool2_db_path: Path, tool2_name: str
) -> None:
    """Log the overlap, the category stats and the differences of two databases."""
    log_path = (
        f"logs/molecule_classification/{tool1_db_path.stem}_vs_{tool2_db_path.stem}.log"
    )
    logger = create_logger(log_path)
    # Read the JSON databases.
    tool1 = pd.read_json(tool1_db_path).set_index("name")["category"]
    tool2 = pd.read_json(tool2_db_path).set_index("name")["category"]
    # Overlap: molecule names in both databases.
    common = tool1.index.intersection(tool2.index)
    for label, db, other in ((tool1_name, tool1, tool2), (tool2_name, tool2, tool1)):
        only = db.index.difference(other.index)
        logger.info(f"{label}: {len(db)} molecules, {len(only)} only in {label}.")
        for name in only:
            logger.warning(f"'{name}' only in {label} ({db[name]}).")
    # Stats per category, for each tool.
    stats = pd.DataFrame(
        {tool1_name: tool1.value_counts(), tool2_name: tool2.value_counts()}
    )
    logger.info(f"Molecules per category:\n{stats.fillna(0).astype(int)}")
    # Agreement and differences on the common molecules.
    same = tool1[common] == tool2[common]
    logger.info(
        f"Common: {len(common)} molecules, same category: {same.sum()} "
        f"({same.mean():.1%})."
    )
    for name in common[~same]:
        logger.warning(
            f"'{name}': {tool1_name}={tool1[name]}, {tool2_name}={tool2[name]}."
        )
    confusion = pd.crosstab(tool1[common], tool2[common]).to_string()
    logger.info(f"{tool1_name} (rows) vs {tool2_name} (columns):\n{confusion}")


if __name__ == "__main__":
    run_main_from_cli()
