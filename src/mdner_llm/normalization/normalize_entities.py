"""Normalize extracted entities from JSON inferences."""

import json
import os
import re
from functools import cache
from json import JSONDecodeError
from pathlib import Path
from typing import Any

import click
import instructor
import loguru
from dotenv import load_dotenv
from instructor.core import IncompleteOutputException, InstructorRetryException
from loguru import logger
from openai import OpenAI
from pydantic import ValidationError

from mdner_llm.common import clean_text
from mdner_llm.logger import create_logger
from mdner_llm.models.entities import ListOfEntities
from mdner_llm.models.entities_normalized import ListOfEntitiesNormalized
from mdner_llm.models.simulation_time import SimulationTime, SimulationTimes
from mdner_llm.normalization.classify_molecules import (
    find_in_database,
    identify_molecule,
    load_database,
    normalize_molecule_name,
)

STIME_RE = re.compile(r"([0-9]+)(\.?[0-9]+)? *(ps|ns|μs|ms|s)", re.IGNORECASE)
NS_PER_UNIT = {"ps": 1e-3, "ns": 1, "μs": 1e3, "ms": 1e6, "s": 1e9}
STEMP_RE = re.compile(r"([0-9]+)(\.?[0-9]+)?( *˚? *[a-z]*)?", re.IGNORECASE)
# Integer part, decimal part, then unit with an optional degree sign.
# "\u030a" is the ring of "˚" after Unicode normalization (NFKC).
TEMPERATURE_RE = re.compile(r"([0-9]+)(\.?[0-9]+)?( *[°˚\u030a]? *[a-z]*)?")
NAMED_TEMPERATURES = {"room temperature": "293 K", "human body temperature": "310 K"}
LATEX_SUBSCRIPT_RE = re.compile(r"_([0-9]+[+-]?)")
# A unit alone, without value: "microsecond", "microseconds", "μs" (µ: micro sign).
MICROSECOND_ALONE_RE = re.compile(r"^(micro[ -]?seconds?|[μµ]s)$", re.IGNORECASE)

STIME_PROMPT = """
You are a unit normalization assistant for molecular dynamics simulation times.
Your tasks:
- Convert all time units to standard time abbreviations (ps, ns, μs, ms, s)
- Separate numerical values from time units

Rules:
- No markdown, no explanation
- Use only standard time units: ps (picoseconds), ns (nanoseconds), \
μs (microseconds), ms (milliseconds), s (seconds)
- Always separate value and unit (e.g. "500ns" → value: 500, unit: "ns")
- Take in consideration values written in letter (e.g. "one hundred"), \
and convert it to numeric value
- If the simulation time is an interval or contains multiple values, \
separate each simulation time.
- If the unit is missing or the unit is not a time unit, \
output the normalized unit to "None"
- If the numerical value is missing, output the normalized value to "None"

Examples:
- Input: "0.03 and 3 μs" → Extract multiple outputs: \
[{value: 0.03, unit: "μs"}, {value: 3.0, unit: "μs"}]
"""


def check_numeric_pattern(
    predicted_entity: str, source_text: str, pattern: re.Pattern
) -> bool:
    """Check if the numeric part of an entity exists in the source text.

    Needed for the intervals: for "60 to 200 ns", a model predicts "60 ns" and
    "200 ns". "60 ns" is not written in the source, but "60" is: the entity is not
    a hallucination.

    Returns
    -------
        bool: True if the numeric part is found in the source text, False otherwise.
    """
    match = pattern.match(predicted_entity)
    if match:
        numeric_part = match.group(1) + (match.group(2) or "")
        return numeric_part in source_text
    return False


def check_hallucination(
    predicted_entity: str, category: str, source_text: str, source_file: str, url: str
) -> bool:
    """Determine if an entity is hallucinated.

    Returns
    -------
        bool: True if the entity is hallucinated, False otherwise.
    """
    # 1. Direct exact match check
    if predicted_entity in source_text:
        return False
    # 2. Category-specific regex decomposition
    if category in ("STIME", "STEMP"):
        pattern = STIME_RE if category == "STIME" else STEMP_RE
        if check_numeric_pattern(predicted_entity, source_text, pattern):
            return False
    elif category == "MOL":
        # Handle LaTeX-style subscripts from predictions (e.g., "cacl_2" -> "cacl2")
        # This aligns LaTeX notations with cleaned raw text formats
        clean_mol = LATEX_SUBSCRIPT_RE.sub(r"\1", predicted_entity)
        if clean_mol in LATEX_SUBSCRIPT_RE.sub(r"\1", source_text):
            return False
    # 3. Multi-word proximity check
    words = predicted_entity.split()
    if len(words) > 1:
        tokens = source_text.split()
        # Allows 5 words before and 5 words after
        window_size = len(words) + 10
        for i in range(len(tokens) - len(words) + 1):
            sub_window = " ".join(tokens[i : i + window_size])
            if all(word in sub_window for word in words):
                return False
    logger.warning(f"Entity '{predicted_entity}' ({category}) is hallucinated.")
    logger.warning(f"File: {source_file}.")
    logger.warning(f"URL: {url}.")
    return True


# Cached: the JSON database is not read again for a name already seen.
@cache
def norm_from_db(db_path: Path, category: str, entity_name: str) -> str:
    """Normalize a force field or a software with its JSON database.

    Returns
    -------
    str
        Official name in the database, else `entity_name` in lowercase.
    """
    # The search ignores the case: "Gromacs" and "GROMACS" are the same software.
    entity_name = entity_name.lower()
    # Without a usable database, keep the name instead of stopping the run.
    if not db_path.exists():
        logger.warning(f"{category}: Database file not found at {db_path}.")
        return entity_name
    try:
        data = json.loads(db_path.read_text(encoding="utf-8"))
        # The entries are under a single key:
        # e.g. {"force_fields": [...]} or {"software_names": [...]}
        db_entries = next(iter(data.values()))
    except (JSONDecodeError, StopIteration, OSError) as e:
        logger.error(f"{category}: Failed to read database {db_path.name}: {e}")
        return entity_name
    # Return the official name of the first entry having this name or alias,
    # e.g. "amber03" -> "AMBER ff03".
    for db_entry in db_entries:
        official_name = db_entry.get("name", "")
        known_names = [official_name, *db_entry.get("aliases", [])]
        if entity_name in [
            known_name.lower().strip() for known_name in known_names if known_name
        ]:
            return official_name or entity_name
    # Unknown name: the warning helps to find the aliases missing in the database.
    logger.warning(f"{category}: No match found for '{entity_name}'.")
    return entity_name


def norm_temp(temperature: str) -> dict[str, Any]:
    """Normalize a temperature in kelvin, e.g. "37 °C" -> "310.15 K".

    Returns
    -------
    dict[str, Any]
        Normalized text, value and unit. Only the text, unchanged, without number.
    """
    text = temperature.lower()
    match = TEMPERATURE_RE.search(NAMED_TEMPERATURES.get(text, text))
    if match is None:
        logger.warning(f"STEMP: Could not extract temperature from '{temperature}'.")
        return {"text_normalized": temperature}
    integer_part, decimal_part, unit = match.groups()
    value = float(integer_part + (decimal_part or ""))
    unit = unit.strip(" °˚\u030a")
    # Celsius: "°C", "celsius", or "degrees" alone.
    is_celsius = "c" in unit or unit.startswith("degree")
    # No unit: kelvin, except values below 150 that can only be Celsius
    # in MD simulations, e.g. "at 25 and 60 °C" annotated as "25".
    if is_celsius or (not unit and value < 150):
        value, unit = round(value + 273.15, 2), "K"
    elif not unit or unit.startswith("k"):
        unit = "K"
    else:
        unit = unit.upper()
    # ":g" writes 310.0 as "310".
    return {"text_normalized": f"{value:g} {unit}", "value": value, "unit": unit}


def get_longest_time(
    simulation_time: str, times: list[SimulationTime]
) -> dict[str, Any]:
    """Keep one time per entity, the longest, and write it in ns.

    - One time: we want the length of the simulation, and an interval is not two
      simulations. Its end is the closest to this length, whether it is a part of a
      trajectory ("500-1000 ns") or a range over replicas ("0.6-1.6 μs per replica").
    - In ns: "1 μs" and "1000 ns" are the same time and must be counted together.

    Returns
    -------
    dict[str, Any]
        Text in ns, with the original value and unit: "1 μs" -> "1000 ns", 1, "μs".
        Only the text, unchanged, if the value ("nanoseconds") or the unit ("148")
        is missing.
    """
    complete_times = [time for time in times if time.value is not None and time.unit]
    # The LLM sometimes invents a unit for a number alone: check the text itself.
    has_unit = any(char.isalpha() for char in simulation_time)
    if not complete_times or not has_unit:
        return {"text_normalized": simulation_time}
    longest = max(complete_times, key=lambda time: time.value * NS_PER_UNIT[time.unit])
    value_in_ns = longest.value * NS_PER_UNIT[longest.unit]
    return {
        "value": longest.value,
        "unit": longest.unit,
        # .10g: up to 10 digits, without useless zeros (1000.0 -> "1000") nor
        # scientific notation from 1 ms, unlike :g (2000000.0 -> "2e+06").
        "text_normalized": f"{value_in_ns:.10g} ns",
    }


# Cached: the LLM is called (and paid) once per distinct time, e.g. "100 ns".
# Failures are cached too, until the end of the program (or the webapp restart).
@cache
def norm_stime(
    simulation_time: str, stime_model_name: str, api_key: str | None = None
) -> list[dict[str, Any]]:
    """Normalize a simulation time with an LLM, see `get_longest_time`.

    e.g. "100-200 ns" -> [{"value": 200.0, "unit": "ns", "text_normalized": "200 ns"}].

    Returns
    -------
    list[dict[str, Any]]
        Normalized text, value and unit of the longest time. Only the text,
        unchanged, if there is no value (e.g. "nanoseconds") or if the LLM fails.
        Empty for "0 ns": a starting point, not a simulation time.
        "microsecond" alone (no value) is read as 1 μs, without calling the LLM.
    """
    if MICROSECOND_ALONE_RE.match(simulation_time.strip()):
        return [{"value": 1.0, "unit": "μs", "text_normalized": "1000 ns"}]
    load_dotenv()
    client = instructor.from_openai(
        OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        )
    )
    try:
        answer = client.chat.completions.create(
            model=stime_model_name,
            max_retries=3,
            response_model=SimulationTimes,
            messages=[
                {"role": "system", "content": STIME_PROMPT},
                {"role": "user", "content": simulation_time},
            ],
        )
    # IncompleteOutputException: the answer is cut by the token limit. Instructor does
    # not retry it, and it would stop the whole run.
    except (
        InstructorRetryException,
        IncompleteOutputException,
        ValidationError,
    ) as exc:
        logger.error(f"STIME: LLM failed for '{simulation_time}': {exc}")
        return [{"text_normalized": simulation_time}]
    # "0 ns" is a starting point, not a simulation time: the entity is removed.
    if answer.output and all(time.value == 0 for time in answer.output):
        return []
    return [get_longest_time(simulation_time, answer.output)]


def norm_stime_regex(simulation_time: str) -> tuple[float | None, str | None]:
    """Normalize a simulation time with a regex, e.g. "100ns" -> (100.0, "ns").

    Not called by the pipeline, which uses `norm_stime` (LLM): the regex only finds
    the first time, and not the units in full ("10 nanoseconds").

    Returns
    -------
    tuple[float | None, str | None]
        Value and unit, (None, None) if no time is found.
    """
    match = STIME_RE.search(clean_text(simulation_time))
    if match is None:
        logger.warning(f"STIME: No regex match found for '{simulation_time}'.")
        return None, None
    integer_part, decimal_part, unit = match.groups()
    return float(integer_part + (decimal_part or "")), unit.lower()


def norm_mol(
    name: str,
    source_text: str = "",
    molecules: dict[str, dict] | None = None,
    mol_model_name: str | None = None,
) -> dict[str, Any]:
    """Normalize a molecule name, and find its type and its ChEBI or PubChem ID.

    Without `molecules` (the content of the database), only the name is normalized.
    A molecule that is not in the database is classified with Jev and added to
    `molecules`, in memory only: the database file is never changed here.

    Returns
    -------
    dict[str, Any]
        Normalized name, with the type and the IDs if the molecule is identified.
    """
    name = normalize_molecule_name(name)
    if molecules is None:
        return {"text_normalized": name}
    molecule = find_in_database(name, molecules)
    if molecule is None and mol_model_name:
        try:
            molecule = identify_molecule(name, [source_text], mol_model_name)
        except RuntimeError:
            # PDB or UniProt is unreachable (error logged): keep only the name.
            molecule = None
        if molecule:
            molecules[name] = molecule
    if molecule is None:
        return {"text_normalized": name}
    return {
        "text_normalized": name,
        "molecular_type": molecule["category"],
        "chebi_id": molecule.get("chebi_id"),
        "pubchem_id": molecule.get("pubchem_id"),
    }


def normalize_entity(
    name: str,
    category: str,
    ffm_db_path: Path | None = None,
    softname_db_path: Path | None = None,
    stime_model_name: str | None = None,
    api_key: str | None = None,
    source_text: str = "",
    molecules: dict[str, dict] | None = None,
    mol_model_name: str | None = None,
) -> list[dict[str, Any]]:
    """Normalize an entity according to its category.

    - MOL: "Cholesterol" -> "cholesterol", but "POPC" and "CaCl2" are kept.
      With its type and IDs if `molecules` is given (see `norm_mol`).
    - STEMP: "37 °C" -> "310.15 K".
    - FFM / SOFTNAME: canonical name from the database, if a path is given.
    - STIME: longest time found by the LLM, in ns, if a model is given.
    - Other categories are only cleaned.

    Returns
    -------
    list[dict[str, Any]]
        Normalized fields: "text_normalized", with "value" and "unit" for STEMP and
        STIME, or "molecular_type", "chebi_id" and "pubchem_id" for MOL.
        Empty for a STIME of 0, which is then removed.
    """
    name = clean_text(name)
    if category == "STEMP":
        return [norm_temp(name)]
    if category == "STIME" and stime_model_name:
        return norm_stime(name.lower(), stime_model_name, api_key)
    if category == "MOL":
        return [norm_mol(name, source_text, molecules, mol_model_name)]
    if category == "FFM" and ffm_db_path:
        name = norm_from_db(ffm_db_path, "FFM", name)
    elif category == "SOFTNAME" and softname_db_path:
        name = norm_from_db(softname_db_path, "SOFTNAME", name)
    return [{"text_normalized": name}]


def normalize_json_content(
    data: dict[str, Any],
    ffm_db_path: Path,
    softname_db_path: Path,
    stime_model_name: str,
    logger: "loguru.Logger" = loguru.logger,
    api_key: str | None = None,
    *,
    hallucination_only: bool = False,
    molecules: dict[str, dict] | None = None,
    mol_model_name: str | None = None,
) -> dict[str, Any] | None:
    """Normalize entities in the JSON content and check for hallucinations.

    The molecules are only identified (type, ChEBI and PubChem IDs) if `molecules`,
    the content of the molecule database, is given. See `norm_mol`.

    Returns
    -------
        dict[str, Any] | None: The updated data with normalized entities
        or None if validation fails.
    """
    source_text = clean_text(data.get("text", "").lower())
    # Parse the original entities using the Pydantic model
    try:
        original_list = ListOfEntities.model_validate(
            data.get("formatted_response", {})
        )
    except ValidationError as e:
        logger.error(f"Pydantic validation failed for input data: {e}")
        return None
    # Normalize entities and compute hallucination flags
    normalized_entities = []
    for entity in original_list.entities:
        ent_dict = entity.model_dump()
        predicted_entity_cleaned = clean_text(entity.text.lower())
        ent_dict["text_normalized"] = predicted_entity_cleaned
        ent_dict["is_hallucinated"] = check_hallucination(
            predicted_entity_cleaned,
            entity.category,
            source_text,
            data.get("input_json_path", "NA"),
            data.get("url", "NA"),
        )
        if hallucination_only:
            normalized_results = [{}]
        else:
            normalized_results = normalize_entity(
                entity.text,
                entity.category,
                ffm_db_path,
                softname_db_path,
                stime_model_name,
                api_key,
                source_text=data.get("text", ""),
                # A hallucinated molecule is not searched in the databases.
                molecules=None if ent_dict["is_hallucinated"] else molecules,
                mol_model_name=mol_model_name,
            )
        normalized_entities.extend(
            {**ent_dict, **result} for result in normalized_results
        )
    # Create a new ListOfEntitiesNormalized instance and validate it
    try:
        normalized_list = ListOfEntitiesNormalized.model_validate(
            {"entities": normalized_entities}
        )
        data["normalized_entities"] = normalized_list.model_dump()
        return data
    except ValidationError as e:
        logger.error(f"Pydantic validation failed for normalized output: {e}")
        return None


def save_json_data(
    data: dict[str, Any], output_path: Path, logger: "loguru.Logger" = loguru.logger
) -> bool:
    """
    Safely save the updated dictionary to a destination path.

    Returns
    -------
        bool: True if saving succeeded, False otherwise.
    """
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        return True
    except OSError as e:
        logger.error(f"Failed to write file {output_path.name}: {e}")
        return False


def main(
    inferences_dir: Path,
    ffm_db_path: Path,
    softname_db_path: Path,
    stime_model_name: str,
    output_dir: Path,
    *,
    hallucination_only: bool = False,
    mol_db_path: Path | None = None,
    mol_model_name: str | None = None,
) -> None:
    """Load JSON files, normalize their entities, and save the updated data."""
    logger = create_logger(f"logs/normalize_{inferences_dir.name}.log")
    # Create the output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    # Load all JSON files from the input directory
    json_files = list(inferences_dir.glob("*.json"))
    total_files = len(json_files)
    if total_files == 0:
        logger.warning(f"No JSON files found in {inferences_dir}")
        return
    logger.info(f"Found {total_files} JSON file(s) to process from {inferences_dir}.")
    # Loaded once: the molecules identified during the run are added in memory.
    molecules = load_database(mol_db_path) if mol_db_path else None
    processed_count = 0
    for file_path in json_files:
        # Load the json inference file
        try:
            with open(file_path, encoding="utf-8") as json_file:
                data = json.load(json_file)
        except (FileNotFoundError, JSONDecodeError) as error:
            logger.error(f"Failed to read or parse JSON file {file_path.name}: {error}")
            continue
        # Normalize the entities in the JSON content
        updated_data = normalize_json_content(
            data,
            ffm_db_path,
            softname_db_path,
            stime_model_name,
            logger,
            hallucination_only=hallucination_only,
            molecules=molecules,
            mol_model_name=mol_model_name,
        )
        if updated_data is None:
            continue
        # Save the updated data to the output directory
        output_path = output_dir / f"normalized_{file_path.name}"
        if save_json_data(updated_data, output_path, logger):
            processed_count += 1
            # Log progress
            percent_done = (processed_count / total_files) * 100
            logger.info(
                f"Processed {processed_count}/{total_files} files ({percent_done:.1f}%)"
            )
    logger.success(f"Normalization processing complete and saved to {output_dir}.")


@click.command()
@click.option(
    "--inferences-path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory containing the input inference JSON files.",
)
@click.option(
    "--ffm-db-path",
    type=click.Path(exists=True, file_okay=True, path_type=Path),
    help="Path to the force field database JSON file.",
)
@click.option(
    "--softname-db-path",
    type=click.Path(exists=True, file_okay=True, path_type=Path),
    help="Path to the software name database JSON file.",
)
@click.option(
    "--mol-db-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help=(
        "JSON database of the molecules (never changed), to add their type and IDs. "
        "Without it, the molecule names are only cleaned."
    ),
)
@click.option(
    "--stime-model-name",
    type=str,
    help="Name of the LLM model to use for simulation time normalization.",
)
@click.option(
    "--mol-model-name",
    type=str,
    help=(
        "Jev model (e.g. typesafe/jev-1.16) used to classify the molecules that are "
        "not in --mol-db-path. Without it, their names are only cleaned."
    ),
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory where normalized JSON files will be saved.",
)
@click.option(
    "--hallucination-only",
    is_flag=True,
    help="Only run the hallucination check (no API calls, no normalization).",
)
def run_main_from_cli(
    inferences_path: Path,
    ffm_db_path: Path | None,
    softname_db_path: Path | None,
    stime_model_name: str | None,
    mol_db_path: Path | None,
    mol_model_name: str | None,
    output_dir: Path,
    *,
    hallucination_only: bool,
) -> None:
    """Run the normalization process from the command line."""
    main(
        inferences_path,
        ffm_db_path,
        softname_db_path,
        stime_model_name,
        output_dir,
        hallucination_only=hallucination_only,
        mol_db_path=mol_db_path,
        mol_model_name=mol_model_name,
    )


if __name__ == "__main__":
    run_main_from_cli()
