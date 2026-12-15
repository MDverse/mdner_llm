"""Compare two molecule databases classified by an LLM and by Jev."""

from pathlib import Path

import click
import pandas as pd

from mdner_llm.logger import create_logger


@click.command()
@click.option(
    "--llm-db",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="JSON database classified by an LLM.",
)
@click.option(
    "--jev-db",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="JSON database classified by Jev.",
)
def run_main_from_cli(llm_db: Path, jev_db: Path) -> None:
    """Log the overlap, the category stats and the differences of two databases."""
    log_path = f"logs/molecule_classification/{llm_db.stem}_vs_{jev_db.stem}.log"
    logger = create_logger(log_path)
    llm = pd.read_json(llm_db).set_index("name")["category"]
    jev = pd.read_json(jev_db).set_index("name")["category"]
    # Overlap: molecule names in both databases.
    common = llm.index.intersection(jev.index)
    for label, db, other in (("LLM", llm, jev), ("Jev", jev, llm)):
        only = db.index.difference(other.index)
        logger.info(f"{label}: {len(db)} molecules, {len(only)} only in {label}.")
        for name in only:
            logger.warning(f"'{name}' only in {label} ({db[name]}).")
    # Stats per category, for each method.
    stats = pd.DataFrame({"LLM": llm.value_counts(), "Jev": jev.value_counts()})
    logger.info(f"Molecules per category:\n{stats.fillna(0).astype(int)}")
    # Agreement and differences on the common molecules.
    same = llm[common] == jev[common]
    logger.info(
        f"Common: {len(common)} molecules, same category: {same.sum()} "
        f"({same.mean():.1%})."
    )
    for name in common[~same]:
        logger.warning(f"'{name}': LLM={llm[name]}, Jev={jev[name]}.")
    confusion = pd.crosstab(llm[common], jev[common]).to_string()
    logger.info(f"LLM (rows) vs Jev (columns):\n{confusion}")


if __name__ == "__main__":
    run_main_from_cli()
