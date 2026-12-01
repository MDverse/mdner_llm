"""
Validate, clean, and sort JSON annotations for named entities.

This script performs a comprehensive quality control on a single JSON
annotation file or a directory of annotation files. Specifically, it:

- Checks for overlapping entities (where start/end indices overlap).
- Verifies span length consistency (end - start == len(text)).
- Confirms that entity text matches the corresponding substring in raw_text.
- Detects invalid entity boundaries (entities starting or ending with
  spaces, punctuation, or parentheses).
- Removes unwanted entities based on a predefined list (e.g., 'water',
  'protein', 'lipid') with case-insensitive matching.
- Sorts entities in order of their appearance in the text (by start index).
- When validating a directory, checks annotation consistency across files:
  every occurrence in a raw text of an annotation found in any file must be
  annotated as an entity.
- Logs all warnings and actions, including removed entities, using loguru.
- Persists the cleaned and sorted annotations back to the original JSON
  file.
"""

import json
import operator
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click
import loguru

from mdner_llm.annotations.categories import BLACKLIST
from mdner_llm.logger import create_logger

# Categories and minimal text length considered for the consistency check
CONSISTENCY_CATEGORIES = {"MOL", "SOFTNAME", "FFM"}
CONSISTENCY_MIN_LENGTH = 3


def remove_unwanted_entities(
    entities: list[dict[str, Any]],
    blacklist: dict[str, dict[str, set[str]]],
    logger: "loguru.Logger" = loguru.logger,
) -> tuple[list[dict[str, Any]], int]:
    """Remove entities based on per-category blacklists.

    Matching is case-insensitive.

    Returns
    -------
    list of dict
        Filtered entities.
    int
        Number of removed entities.
    """
    filtered_entities = []
    count_removed = 0

    for ent in entities:
        category = ent.get("category")
        text_lower = ent.get("text", "").lower()
        # Get the blacklist for this category from the blacklist (case-insensitive)
        category_blacklist = blacklist.get(category, set())
        # Check if the entity text is in the blacklist
        if text_lower in category_blacklist:
            count_removed += 1
            logger.debug(
                f"Removed entity '{ent.get('text')}' "
                f"[{ent.get('start')}, {ent.get('end')}] "
                f"(category={category})"
            )
        else:
            # Keep the entity if it's not in the blacklist
            filtered_entities.append(ent)

    return filtered_entities, count_removed


def has_invalid_boundaries(text: str) -> bool:
    """Check if an entity has invalid leading or trailing characters.

    Parameters
    ----------
    text : str
        The entity text to check.

    Returns
    -------
    bool
        True if the text has invalid leading or trailing characters, False otherwise.
    """
    invalid_chars = {" ", ".", ",", ";"}
    return len(text) > 0 and (text[0] in invalid_chars or text[-1] in invalid_chars)


def fix_text_mismatch_local(
    ent: dict,
    raw_text: str,
    window: int = 10,
) -> dict | None:
    """Fix entity span using local search around original indices.

    Parameters
    ----------
    ent : dict
        Entity dictionary with 'text', 'start', 'end'.
    raw_text : str
        Full raw text.
    window : int, optional
        Number of characters before and after to include in search window.

    Returns
    -------
    dict | None
        Updated entity if a unique match is found, otherwise None.
    """
    text = ent["text"]
    start = ent["start"]
    end = ent["end"]

    # Define local search window
    left = max(0, start - window)
    right = min(len(raw_text), end + window)
    local_text = raw_text[left:right]

    matches = []
    search_start = 0

    while True:
        idx = local_text.find(text, search_start)
        if idx == -1:
            break
        global_start = left + idx
        global_end = global_start + len(text)
        matches.append((global_start, global_end))
        search_start = idx + 1

    # Unique match → safe correction
    if len(matches) == 1:
        new_start, new_end = matches[0]
        ent["start"] = new_start
        ent["end"] = new_end
        return ent

    # No match or ambiguous → do nothing
    return None


def validate_annotations(
    json_path: str,
    logger: "loguru.Logger" = loguru.logger,
) -> dict[str, int]:
    """Validate named entity annotations in a JSON file.

    Returns
    -------
    dict[str, int]
        Dictionary containing validation statistics:
        - text_mismatches
        - span_mismatches
        - overlaps
        - invalid_boundaries
        - removed
        - unknown_categories
    """
    # Load JSON data
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    # Extract entities
    entities = data.get("entities", [])
    # Extract raw text
    raw_text = data.get("raw_text", "")
    # Remove unwanted entities
    entities, count_removed = remove_unwanted_entities(entities, BLACKLIST, logger)

    count_unknown_categories = 0
    count_text_mismatches = 0
    count_span_mismatches = 0
    count_invalid_boundaries = 0
    for ent in entities:
        start = ent.get("start")
        end = ent.get("end")
        text = ent.get("text", "")
        category = ent.get("category")
        # Check if category is valid according to config
        valid_categories = set(BLACKLIST.keys())
        if category not in valid_categories:
            count_unknown_categories += 1
            logger.warning(
                f"Unknown category '{category}' for entity '{ent.get('text')}' "
                f"[{ent.get('start')}, {ent.get('end')}] ({path})"
            )
        # Check if the text matches the span in raw_text
        if raw_text[start:end] != text:
            count_text_mismatches += 1
            logger.warning(
                f"Text mismatch: '{text}' != raw_text[{start}:{end}]="
                f"'{raw_text[start:end]}' ({path})"
            )
            # Try to fix it using local search
            fixed = fix_text_mismatch_local(ent, raw_text)
            if fixed:
                logger.info(
                    f"Fixed span: '{text}' [{start},{end}] -> "
                    f"[{fixed['start']},{fixed['end']}] ({path})"
                )
                ent = fixed
            else:
                logger.warning(
                    f"Unresolved mismatch: '{text}' [{start},{end}] "
                    f"vs '{raw_text[start:end]}' ({path})"
                )
        # Check span length consistency
        if end - start != len(text):
            count_span_mismatches += 1
            logger.warning(
                f"Span length mismatch: '{text}' [{start}, {end}] len(text)={len(text)}"
                f" ({path})"
            )
        # Check for invalid leading/trailing characters in entity text
        if has_invalid_boundaries(text):
            count_invalid_boundaries += 1
            logger.warning(
                f"Invalid entity boundaries: '{text}' [{start}, {end}] ({path})"
            )

    # Check for overlapping entities
    count_overlaps = 0
    sorted_entities = sorted(entities, key=operator.itemgetter("start"))
    for i in range(1, len(sorted_entities)):
        prev = sorted_entities[i - 1]
        curr = sorted_entities[i]
        if curr["start"] < prev["end"]:
            count_overlaps += 1
            logger.warning(
                f"Overlapping entities: '{prev['text']}' "
                f"[{prev['start']},{prev['end']}] "
                f"and '{curr['text']}' [{curr['start']},{curr['end']}]"
                f" ({path})"
            )

    # Sort entities in text order (by start index)
    data["entities"] = sorted_entities
    # Save the JSON file with sorted entities
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    return {
        "text_mismatches": count_text_mismatches,
        "span_mismatches": count_span_mismatches,
        "overlaps": count_overlaps,
        "invalid_boundaries": count_invalid_boundaries,
        "removed": count_removed,
        "unknown_categories": count_unknown_categories,
    }


def check_annotations_consistency(
    annotation_files: list[Path],
    logger: "loguru.Logger" = loguru.logger,
) -> int:
    """Check that known annotations are annotated everywhere they appear.

    Entities from all files are gathered into a set of unique annotations
    (entity texts). Only entities of categories MOL, SOFTNAME and FFM with
    at least 3 characters are considered. Then, for each file, every occurrence of a
    unique annotation in the raw text must correspond to an annotated entity.

    Matching is case-insensitive and restricted to whole words: an occurrence
    must not be directly preceded or followed by a word character.

    Parameters
    ----------
    annotation_files : list[Path]
        JSON annotation files to check.
    logger : loguru.Logger, optional
        Logger used to report missing annotations.

    Returns
    -------
    int
        Number of occurrences of known annotations that are not annotated.
    """
    # Load all JSON files
    all_data = {}
    for json_name in annotation_files:
        with open(json_name, "r", encoding="utf-8") as f:
            json_content = json.load(f)
            all_data[json_name] = {
                "raw_text": json_content.get("raw_text", ""),
                "entities": json_content.get("entities", []),
            }
    # Get unique annotations, with the categories they were annotated with
    unique_entities = set()
    for data in all_data.values():
        for entities in data.get("entities", []):
            entity_text = entities.get("text", "")
            entity_category = entities.get("category")
            if (
                entity_category in CONSISTENCY_CATEGORIES
                and len(entity_text) >= CONSISTENCY_MIN_LENGTH
            ):
                unique_entities.add(entity_text.casefold())
    logger.info(
        f"Found {len(unique_entities)} unique entities "
        f"in {len(all_data)} files that will be checked for consistency."
    )
    # Compile one whole-word regex per unique annotation
    patterns = {
        text.casefold(): re.compile(rf"(?<!\w){re.escape(text)}(?!\w)", re.IGNORECASE)
        for text in unique_entities
    }

    count_missing = 0
    for json_file, data in all_data.items():
        raw_text = data.get("raw_text", "")
        unique_entities_in_file = {entity["text"].casefold() for entity in data.get("entities", [])}
        for entity_text, entity_pattern in patterns.items():
            for _ in entity_pattern.finditer(raw_text):
                if not any(entity_text for unique_entity in unique_entities_in_file if entity_text.casefold() in unique_entity):
                    count_missing += 1
                    logger.error(
                        f"Missing annotation: '{entity_text}' in {json_file}"
                        f"(annotated elsewhere as)"
                    )
    return count_missing


def validate_all_annotations_from_dir(
    annotations_dir: str, log_path: str | None = None
):
    """Validate all JSON annotation files in a directory."""
    logger = create_logger(log_path)
    logger.info(f"Validating all annotations in directory: {annotations_dir}.")
    # Find all JSON files in the directory
    annotation_files = list(Path(annotations_dir).glob("*.json"))
    logger.info(f"Found {len(annotation_files)} JSON files to validate.")
    # Initialize counters
    total_text_mismatches = 0
    total_span_mismatches = 0
    total_overlaps = 0
    total_invalid_boundaries = 0
    total_removed = 0
    total_unknown_categories = 0

    # Validate each file and accumulate counts
    for json_file in annotation_files:
        count_errors = validate_annotations(str(json_file), logger)
        total_text_mismatches += count_errors["text_mismatches"]
        total_span_mismatches += count_errors["span_mismatches"]
        total_overlaps += count_errors["overlaps"]
        total_invalid_boundaries += count_errors["invalid_boundaries"]
        total_removed += count_errors["removed"]
        total_unknown_categories += count_errors["unknown_categories"]
    # Check annotation consistency across all files
    total_missing = check_annotations_consistency(annotation_files, logger)
    # Log summary
    logger.info(f"Total text mismatches: {total_text_mismatches}")
    logger.info(f"Total span mismatches: {total_span_mismatches}")
    logger.info(f"Total overlapping entities: {total_overlaps}")
    logger.info(f"Total removed entities: {total_removed}")
    logger.info(f"Total entities with invalid boundaries: {total_invalid_boundaries}")
    logger.info(f"Total unknown categories: {total_unknown_categories}")
    logger.info(f"Total missing annotations: {total_missing}")
    logger.success("Validation completed successfully!")


@click.command()
@click.option("--json-path", type=click.Path(exists=True))
@click.option("--inferences-dir", type=click.Path(exists=True))
def run_main_from_cli(json_path: str | None, inferences_dir: str | None):
    """Run the annotation validation from the command line."""
    if json_path:
        # Initialize logger
        logger = create_logger()
        logger.info(f"Validating annotations in {json_path}...")
        validate_annotations(json_path, logger)
        logger.success(f"Sorted entities saved to {json_path} successfully.")
    if inferences_dir:
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        log_path = f"logs/validate_annotations_{timestamp}.log"
        validate_all_annotations_from_dir(inferences_dir, log_path=log_path)


if __name__ == "__main__":
    run_main_from_cli()
