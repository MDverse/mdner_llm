"""Build a vocabulary of named entities from JSON annotation files.

This script scans a directory of JSON annotation files, aggregates named
entities by class, normalizes entity text (lowercase, ASCII dashes and
quotes, collapsed whitespace), counts total
occurrences across all files, and generates one vocabulary file per entity class.

Each output file contains:
- A header reporting the number of unique entities for that class.
- One normalized entity per line with its total occurrence count.
"""

import json
from pathlib import Path

import click
import loguru
import pandas as pd

from mdner_llm.common import get_raw_entities
from mdner_llm.logger import create_logger
from mdner_llm.normalization.normalize_entities import normalize_entity


def collect_entities(
    texts_path: Path,
    logger: "loguru.Logger" = loguru.logger,
    ffm_db_path: Path | None = None,
    softname_db_path: Path | None = None,
    model_name: str | None = None,
    api_key: str | None = None,
) -> pd.DataFrame:
    """
    Collect normalized entity counts per class from annotation files.

    Files of normalize-extracted-entities are already normalized: their names
    and molecular types are read as they are, without the hallucinated entities.

    Returns
    -------
    pd.DataFrame
        DataFrame of entities.
    """
    logger.info(f"Collecting entities from {texts_path}.")
    entities_list = []
    # Scan the directory for JSON files.
    json_files = list(texts_path.glob("*.json"))
    logger.info(f"Found {len(json_files)} JSON files.")
    # Handle relative paths.
    if str(texts_path).startswith("../../"):
        json_files = [Path("../../") / json_file for json_file in json_files]
    # Read the raw entities of every JSON file first, to know the total count.
    raw_entities = []
    for json_file in json_files:
        try:
            with json_file.open(encoding="utf-8") as handle:
                data = json.load(handle)
        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse JSON file {json_file.name}: {exc}")
            continue
        if "normalized_entities" in data:
            entities_list += [
                {
                    "entity": entity["text"],
                    "entity_normalized": entity["text_normalized"],
                    "category": entity["category"],
                    # Name of the annotated text, the same for every model.
                    "json_file": Path(data["input_json_path"]).name,
                    "molecular_type": entity.get("molecular_type"),
                }
                for entity in (data["normalized_entities"] or {}).get("entities", [])
                if not entity["is_hallucinated"]
            ]
            continue
        raw_entities += [(json_file, entity) for entity in get_raw_entities(data)]
    # Normalize each entity and log the progress.
    total = len(raw_entities)
    for index, (json_file, entity) in enumerate(raw_entities, start=1):
        category = entity.get("category")
        text = entity.get("text")
        # e.g. "n-Octacosane" with a non-breaking hyphen -> "n-octacosane".
        normalized_results = normalize_entity(
            text,
            category,
            ffm_db_path,
            softname_db_path,
            model_name,
            api_key,
        )
        entities_list += [
            {
                "entity": text,
                "entity_normalized": result["text_normalized"],
                "category": category,
                "json_file": Path(json_file).name,
            }
            for result in normalized_results
        ]
        logger.info(f"Processed {index}/{total} entities ({index / total * 100:.0f}%)")
        logger.debug(f"Entity: {text} -> Normalized: {normalized_results}")
    logger.success(f"Collected {len(entities_list)} entities successfully.")
    return pd.DataFrame(entities_list)


@click.command()
@click.option(
    "--annotations-path",
    type=click.Path(exists=True, dir_okay=True, path_type=Path),
    required=True,
    help="Folder containing the list of JSON files with annotations.",
)
@click.option(
    "--out-path",
    type=click.Path(file_okay=True, path_type=Path),
    required=True,
    help="Path of the TSV file with the entities.",
)
@click.option(
    "--ffm-db-path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Force field database used to normalize FFM entities.",
)
@click.option(
    "--softname-db-path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Software database used to normalize SOFTNAME entities.",
)
@click.option(
    "--model-name",
    type=str,
    default=None,
    help="LLM used to normalize simulation time (STIME) entities.",
)
def run_cli(
    annotations_path: Path,
    out_path: Path,
    ffm_db_path: Path | None,
    softname_db_path: Path | None,
    model_name: str | None,
) -> None:
    """Run the QC entity inventory process."""
    logger = create_logger("logs/build_entity_inventory.log")
    logger.info("Starting entity inventory.")
    df_entities = collect_entities(
        annotations_path,
        logger=logger,
        ffm_db_path=ffm_db_path,
        softname_db_path=softname_db_path,
        model_name=model_name,
    )
    # Write to TSV.
    df_entities.to_csv(out_path, sep="\t", index=False)
    logger.success(f"Saved entity inventory in: {out_path}")


if __name__ == "__main__":
    run_cli()
