"""Classify the molecule entities (`MOL`) of JSON annotations into categories."""

import json
import os
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import click
import httpx
import instructor
import loguru
import pandas as pd
from dotenv import load_dotenv
from instructor.core import InstructorError
from jinja2 import Template
from openai import OpenAI, OpenAIError

from mdner_llm.annotations.build_entity_inventory import collect_entities
from mdner_llm.common import clean_text, normalize_name
from mdner_llm.logger import create_logger
from mdner_llm.models.molecule_category import (
    CATEGORY_DEFINITIONS,
    MoleculeCategory,
)

# Sort order of the MOL database ("PDB ID" is only found by regex).
CATEGORIES = (*CATEGORY_DEFINITIONS, "PDB ID")
# One client for all the requests: the connections are reused (faster).
HTTP_CLIENT = httpx.Client(timeout=60, follow_redirects=True)
API_PDB = "https://data.rcsb.org/rest/v1/core/entry"
API_UNIPROT = "https://rest.uniprot.org/uniprotkb"
API_OLS = "https://www.ebi.ac.uk/ols4/api"
API_PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
# Identifiers from PDB and Uniprot.
# The PDB regex accepts the 4-character ID (e.g. 6LU7) and the extended ID
# ("pdb_" + 8 characters, e.g. pdb_00006lu7), used alone from July 2027:
# https://www.wwpdb.org/documentation/new-format-for-pdb-ids
PDB_REGEX = re.compile(r"[1-9][a-z0-9]{3}|pdb_[a-z0-9]{8}", flags=re.IGNORECASE)
# The UniProt regex accepts the isoform suffix (e.g. P01116-2,
# isoform 2 of K-Ras4B, from https://figshare.com/articles/dataset/13135976).
UNIPROT_REGEX = re.compile(
    r"([opq][0-9][a-z0-9]{3}[0-9]|[a-nr-z][0-9]([a-z][a-z0-9]{2}[0-9]){1,2})(-\d+)?",
    flags=re.IGNORECASE,
)
# Sequences: nucleic acids are tested first, as "ACGT" are also amino acids.
SEQUENCE_REGEXES = {
    # 5'-GGTTGG-3', repeated motif [UG]12, or 9+ nucleotides (case ignored).
    "Nucleic acid": re.compile(
        r"5'-[ACGTU]+-3'|[\[(][ACGTU]{2,}[\])]\d+|[ACGTU]{9,}", flags=re.IGNORECASE
    ),
    # 9+ amino acids with an optional amidation (e.g. RKIRRKFKK-NH2 in https://zenodo.org/records/18207146)
    # or repeated motif (e.g. (GVPGV)7 in https://figshare.com/articles/dataset/5532214)
    "Protein": re.compile(
        r"[ACDEFGHIKLMNPQRSTVWY]{9,}(-NH2)?|[\[(][ACDEFGHIKLMNPQRSTVWY]{2,}[\])]\d+"
    ),
}


def load_database(path: Path) -> pd.DataFrame:
    """Load the JSON database of the molecules.

    Returns
    -------
    pd.DataFrame
        One row per molecule (empty if the file does not exist yet).
    """
    if not path.exists():
        return pd.DataFrame(columns=["name", "category"])
    # Keep all the values as text, as written in the JSON:
    # dtype=False: else the PubChem IDs become floats ("5793" -> 5793.0).
    # convert_dates=False: else the dates become timestamps, saved with a
    # space instead of the "T" ("2026-11-30T19:29:14" -> "2026-11-30 19:29:14").
    return pd.read_json(path, dtype=False, convert_dates=False)


def find_in_database(name: str, database: pd.DataFrame) -> str | None:
    """Find the category of a molecule in the database.

    The molecule is found if its name is a name of the database, or its plural.
    e.g. "lysozymes" is found with "lysozyme".

    Returns
    -------
    str | None
        Category of the molecule, or None if it is not in the database.
    """
    for name_in_db, category in zip(
        database["name"], database["category"], strict=True
    ):
        # Same name, or its plural: "lysozymes" is found with "lysozyme".
        if name in (name_in_db, name_in_db + "s"):
            return category
    return None


def get_json(
    url: str,
    params: dict | None = None,
    logger: "loguru.Logger" = loguru.logger,
) -> dict | None:
    """GET a JSON resource, retrying on rate limits and server errors.

    Returns
    -------
    dict | None
        Decoded JSON, or None when the resource does not exist.

    Raises
    ------
    RuntimeError
        If the database is still unreachable after all retries.
    """
    for attempt in range(5):
        # PubChem allows 5 requests per second.
        if url.startswith(API_PUBCHEM):
            time.sleep(0.25)
        try:
            response = HTTP_CLIENT.get(url, params=params)
        except httpx.HTTPError:
            response = None
        if response is not None and response.status_code == 200:
            return response.json()
        # Network error, rate limit or server error: wait longer each time.
        if response is None or response.status_code in {429, 500, 502, 503, 504}:
            time.sleep(2**attempt)
            continue
        # Any other status (404...): the resource does not exist.
        return None
    msg = f"Database unreachable: {url}"
    logger.error(msg)
    raise RuntimeError(msg)


def is_pdb_id(name: str, logger: "loguru.Logger" = loguru.logger) -> bool:
    """Check that the name is a PDB ID that exists in the RCSB PDB (e.g. 6LU7).

    Returns
    -------
    bool
        True if the name is an existing PDB ID.
    """
    return bool(
        PDB_REGEX.fullmatch(name)
        # A PDB ID has a letter: "1000" is a number.
        and not name.isdigit()
        and get_json(f"{API_PDB}/{name.upper()}", logger=logger)
    )


def is_uniprot_id(name: str, logger: "loguru.Logger" = loguru.logger) -> bool:
    """Check that the name is a UniProt ID that exists in UniProt (e.g. P01116).

    Returns
    -------
    bool
        True if the name is an existing UniProt ID.
    """
    # Search the accession without its isoform suffix (P01116-2 -> P01116).
    accession = name.upper().split("-")[0]
    return bool(
        UNIPROT_REGEX.fullmatch(name)
        and get_json(f"{API_UNIPROT}/{accession}", {"fields": "accession"}, logger)
    )


def get_sequence_category(name: str) -> str | None:
    """Find if the name is a nucleotide or an amino acid sequence.

    Returns
    -------
    str | None
        "Nucleic acid", "Protein", or None if the name is not a sequence.
    """
    for category, regex in SEQUENCE_REGEXES.items():
        if regex.fullmatch(name):
            return category
    return None


def read_dataset_texts(files: list) -> list[str]:
    """Read the text of the datasets mentioning a molecule (context of the model).

    Only the first 5 datasets are read, to keep the request short.

    Returns
    -------
    list[str]
        Raw text of each dataset (e.g. ["MD simulation of a POPC bilayer..."]).
    """
    return [
        json.loads(Path(file).read_text(encoding="utf-8")).get("raw_text", "")
        for file in files[:5]
    ]


def ask_jev(
    name: str,
    files: list,
    model: str,
    logger: "loguru.Logger" = loguru.logger,
) -> str | None:
    """Ask a Jev decision model (e.g. typesafe/jev-1.14) for the category of a molecule.

    Jev is not a chat model: it answers a `choice` question through the OpenRouter
    Decisions API, with the probability of each category.
    Docs: https://openrouter.ai/docs/guides/features/decisions

    Example of answer (`answers.category`):
        {"type": "choice", "choice": "Lipid", "confidence": 1,
         "probabilities": {"Protein": 0, "Lipid": 1, "Ion": 0, ...}}

    Returns
    -------
    str | None
        Category with the highest probability, None if the call fails or Jev refuses.
    """
    load_dotenv()
    request = {
        "model": model,
        "state": {"entity": name, "dataset_descriptions": read_dataset_texts(files)},
        "questions": {
            "category": {
                "type": "choice",
                "instructions": (
                    "Category of the molecular entity, as mentioned in these "
                    "molecular dynamics datasets. Choose 'Undefined' if it is not a "
                    "molecule, if the context is not enough, or if it is an acronym "
                    "with several meanings."
                ),
                # Option keys are the category names, values their definitions.
                "criteria": CATEGORY_DEFINITIONS,
            }
        },
    }
    try:
        response = HTTP_CLIENT.post(
            "https://openrouter.ai/api/alpha/decisions",
            headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}"},
            json=request,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.error(f"Jev failed for '{name}': {exc}")
        # Return None: the molecule is not saved and is classified again next time.
        return None
    answer = response.json().get("answers", {}).get("category", {})
    # A refusal (or a missing answer) has no "choice": not answered, not a verdict.
    if answer.get("type") != "choice":
        logger.error(f"Jev did not answer for '{name}': {answer}")
        return None
    # The probabilities are only kept in the logs, like the LLM justification.
    logger.debug(f"Probabilities: {answer['probabilities']}")
    # Jev hesitates between categories (e.g. lipopolysaccharide: Lipid 0.63,
    # Small molecule 0.13, Carbohydrate 0.10): the choice is saved but checked by hand.
    # `confidence` is optional in the API: no warning if it is missing.
    if answer.get("confidence", 1) < 0.6:
        logger.warning(
            f"'{name}' -> {answer['choice']} with low confidence "
            f"({answer['confidence']}): requires manual review."
        )
    return answer["choice"]


def ask_llm(
    name: str,
    files: list,
    model: str,
    prompt_path: Path,
    logger: "loguru.Logger" = loguru.logger,
) -> str | None:
    """Ask an LLM for the category of a molecule.

    Returns
    -------
    str | None
        Category chosen by the LLM, None if the LLM call fails.
    """
    # Build prompt.
    # Retrieve the definitions of the categories.
    categories = "\n".join(
        f"- **{category}**: {definition}"
        for category, definition in CATEGORY_DEFINITIONS.items()
    )
    # Retrieve the text of the datasets mentioning the molecule.
    dataset_descriptions = "\n\n---\n\n".join(read_dataset_texts(files))
    # Fill the prompt template with the categories, the molecule name and the datasets.
    prompt = Template(prompt_path.read_text(encoding="utf-8")).render(
        categories=categories,
        entity=name,
        # Text of 5 datasets at most, to keep the prompt short.
        dataset_descriptions=dataset_descriptions,
    )
    # Load the OpenRouter API key from the .env file.
    load_dotenv()
    # Create Instructor client.
    # It ensure that the LLM answer is a JSON object,
    # that can be parsed into MoleculeCategory.
    client = instructor.from_openai(
        OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        ),
        mode=instructor.Mode.JSON,
    )
    try:
        answer = client.chat.completions.create(
            model=model,
            response_model=MoleculeCategory,
            max_retries=3,
            temperature=0,  # try to get the same answer each time
            messages=[{"role": "user", "content": prompt}],
        )
    except (InstructorError, OpenAIError) as exc:
        logger.error(f"The LLM failed for '{name}': {exc}")
        # Return None: the molecule is not saved and is classified again next time.
        return None
    # The justification is only kept in the logs.
    logger.debug(f"Justification: {answer.justification}")
    return answer.category


def classify_molecule(
    name: str,
    db_path: Path,
    dataset_paths: list,
    model: str,
    prompt_path: Path,
    logger: "loguru.Logger" = loguru.logger,
) -> str:
    """Classify a molecule and save it in the database if it is new.

    Parameters
    ----------
    name : str
        Name of the molecule.
    db_path : Path
        JSON database path of the molecules.
    dataset_paths : list
        Dataset JSON file paths mentioning the molecule (read only for the LLM).
    model : str
        OpenRouter model identifier: an LLM (e.g. google/gemma-4-31b-it)
        or a Jev decision model (e.g. typesafe/jev-1.14).
        Docs: https://openrouter.ai/models
    prompt_path : Path
        Prompt markdown template of the LLM (not used by Jev).
    logger : loguru.Logger
        Loguru logger to log the classification process.

    Returns
    -------
    str
        Category of the molecule.
    """
    # Normalize the molecule name.
    # e.g. "Cholesterol" -> "cholesterol" but "POPC" and "CaCl2" are kept.
    name_normalized = normalize_name(clean_text(name))
    # Load the JSON database.
    database = load_database(db_path)
    # Molecule already in the database: keep its category.
    category = find_in_database(name_normalized, database)
    if category:
        logger.debug(f"'{name_normalized}' is already in the database.")
        return category
    # Regex: PDB ID or UniProt ID, checked with the API.
    if is_pdb_id(name_normalized, logger):
        category, source = "PDB ID", "PDB"
    elif is_uniprot_id(name_normalized, logger):
        category, source = "Protein", "Uniprot"
    # Else, ask Jev (decision model) or the LLM with the datasets mentioning it.
    else:
        if model.startswith("typesafe/jev"):
            category = ask_jev(name_normalized, dataset_paths, model, logger)
            source = "Jev"
        else:
            category = ask_llm(
                name_normalized, dataset_paths, model, prompt_path, logger
            )
            source = "LLM"
        # Model call failed: not saved, so that it is classified again next time.
        if category is None:
            return "Undefined"
        # A sequence must keep the category found by its regex.
        sequence_category = get_sequence_category(name_normalized)
        if sequence_category and category != sequence_category:
            # Protein <-> Nucleic acid: the regex may be wrong (e.g. "ACGT"), warning.
            # Any other category is impossible for a sequence: error.
            level = "WARNING" if category in ("Protein", "Nucleic acid") else "ERROR"
            logger.log(
                level,
                f"{name_normalized}: {sequence_category} sequence classified as "
                f"{category} by {source} (requires manual review)",
            )
    # Undefined molecules are saved too, but require manual review.
    if category == "Undefined":
        logger.warning(f"'{name_normalized}' is Undefined: requires manual review.")
        if dataset_paths:
            dataset = json.loads(dataset_paths[0].read_text(encoding="utf-8"))
            logger.debug(f"URL: {dataset.get('url')}")
    # Build its entry: curation, ChEBI or PubChem ID, date.
    molecule = make_molecule(name_normalized, category, source, model, logger)
    # Save it now, so that nothing is lost.
    save_database(pd.DataFrame([*database.to_dict("records"), molecule]), db_path)
    return category


def search_in_chebi(name: str, logger: "loguru.Logger" = loguru.logger) -> str | None:
    """Find a ChEBI term whose label or a synonym is exactly `name`.

    Returns
    -------
    str | None
        ChEBI ID (e.g. CHEBI:16113), or None.
    """
    # ChEBI API (OLS): https://www.ebi.ac.uk/ols4/api
    params = {
        "q": name,
        "ontology": "chebi",
        "exact": "true",
        "rows": 10,
        "fieldList": "obo_id,label,synonym",
    }
    try:
        data = get_json(f"{API_OLS}/search", params, logger) or {}
    except RuntimeError:
        # ChEBI is unreachable: no ID (the error is logged in get_json).
        return None
    # Example of answer:
    # https://www.ebi.ac.uk/ols4/api/search?q=cholesterol&ontology=chebi&exact=true&rows=10&fieldList=obo_id,label,synonym
    for term in data.get("response", {}).get("docs", []):
        chebi_id = term.get("obo_id", "")
        # The search also searches in the synonyms.
        if chebi_id.startswith("CHEBI:") and name in [
            term.get("label"),
            *term.get("synonym", []),
        ]:
            return chebi_id
    return None


def search_in_pubchem(
    name: str, logger: "loguru.Logger" = loguru.logger
) -> tuple[str | None, str | None]:
    """Find a PubChem compound with `name` as synonym, and its ChEBI ID.

    Returns
    -------
    tuple[str | None, str | None]
        PubChem CID (e.g. "5997") and ChEBI ID linked to it (e.g. "CHEBI:16113"),
        each None if not found.
    """
    # PubChem API (PUG REST): https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest
    try:
        # Example of answer: https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/cids/JSON?name=cholesterol
        data = get_json(
            f"{API_PUBCHEM}/compound/name/cids/JSON", {"name": name}, logger
        )
        if not data:
            return None, None
        cid = str(data["IdentifierList"]["CID"][0])
        # We try to find a ChEBI ID linked to the PubChem compound.
        # Example of answer: https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/5997/xrefs/RegistryID/JSON
        xrefs = get_json(
            f"{API_PUBCHEM}/compound/cid/{cid}/xrefs/RegistryID/JSON", logger=logger
        )
    except RuntimeError:
        # PubChem is unreachable: no ID (the error is logged in get_json).
        return None, None
    if not xrefs:
        return cid, None
    chebi_id = None
    for registry_id in xrefs["InformationList"]["Information"][0]["RegistryID"]:
        if registry_id.startswith("CHEBI:"):
            # Several ChEBI IDs (e.g. a compound and its isotopologue): too ambiguous.
            if chebi_id:
                return cid, None
            chebi_id = registry_id
    return cid, chebi_id


def make_molecule(
    name_normalized: str,
    category: str,
    source: str,
    model: str,
    logger: "loguru.Logger" = loguru.logger,
) -> dict:
    """Build the database entry of a new molecule, and identify it.

    `source` is "PDB", "Uniprot", "LLM" or "Jev".

    Returns
    -------
    dict
        Example: {"name": "cholesterol", "category": "Lipid",
        "curation": ["LLM", "Chebi"], "model_name": "...",
        "chebi_id": "CHEBI:16113", "date": "2026-11-30T19:29:14"}.
    """
    # Build the molecule entry with its name and category.
    molecule = {"name": name_normalized, "category": category}
    # Add PDB ID and Uniprot ID.
    if source in ("PDB", "Uniprot"):
        molecule["curation"] = [source]
    # Add the sequences categorized as "Protein" or "Nucleic acid".
    elif get_sequence_category(name_normalized):
        molecule["curation"] = ["REGEX", source]
        molecule["model_name"] = model
    else:
        molecule["curation"] = [source]
        molecule["model_name"] = model
        # Identification: ChEBI first, else PubChem.
        # Not for the proteins/nucleic acid sequences or undefined molecules,
        # because its not reliable for them.
        if category not in ("Protein", "Nucleic acid", "Undefined"):
            chebi_id = search_in_chebi(name_normalized, logger)
            if chebi_id:
                molecule["chebi_id"] = chebi_id
                molecule["curation"].append("Chebi")
            else:
                pubchem_id, chebi_id = search_in_pubchem(name_normalized, logger)
                if pubchem_id:
                    molecule["pubchem_id"] = pubchem_id
                    molecule["curation"].append("Pubchem")
                if chebi_id:
                    molecule["chebi_id"] = chebi_id
    molecule["date"] = datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S")
    return molecule


def save_database(database: pd.DataFrame, path: Path) -> None:
    """Write the JSON database, sorted by category then name, without empty fields."""
    molecules = [row.dropna().to_dict() for _, row in database.iterrows()]
    # An unknown category raises a ValueError instead of being lost.
    molecules.sort(key=lambda mol: (CATEGORIES.index(mol["category"]), mol["name"]))
    text = json.dumps(molecules, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def log_database_stats(
    database: pd.DataFrame, logger: "loguru.Logger" = loguru.logger
) -> None:
    """Log statistics on the whole molecules database.

    Missing values are counted (`dropna=False`), so molecules
    without a category or a model name are not hidden.
    """
    logger.info(f"Molecules in database: {len(database)}")
    if database.empty:
        return
    # Number of empty fields per column, e.g. no "model_name" for PDB IDs.
    logger.info(f"Missing values per column:\n{database.isna().sum().to_string()}")
    # Number of molecules per category.
    categories = database["category"].value_counts(dropna=False)
    logger.info(f"Molecules per category:\n{categories.to_string()}")
    # Number of molecules per classification source (first curation step):
    # LLM, Jev, PDB, Uniprot or REGEX.
    sources = database["curation"].str[0].value_counts(dropna=False)
    logger.info(f"Molecules per source:\n{sources.to_string()}")
    # Number of molecules per LLM used to classify them.
    models = database["model_name"].value_counts(dropna=False)
    logger.info(f"Molecules per model:\n{models.to_string()}")


def create_molecules_database(
    annotations_path: Path,
    db_path: Path,
    model: str,
    prompt_path: Path,
    logger: "loguru.Logger" = loguru.logger,
) -> pd.DataFrame:
    """Classify the new MOL entities of the annotations and add them to the database.

    The molecules already in the database are not changed.

    Returns
    -------
    pd.DataFrame
        Database, one row per molecule.
    """
    start_time = time.perf_counter()
    # Number of unique molecules already classified.
    names_before = set(load_database(db_path)["name"])
    logger.info(f"Loaded molecules database from {db_path}.")
    logger.info(f"{len(names_before)} molecules already classified.")
    # Collect entities from the JSON annotations.
    entities_df = collect_entities(annotations_path, logger)
    # Only keep the molecules.
    molecules_df = entities_df[entities_df["category"] == "MOL"].copy()
    # Get annotation files mentioning each molecule.
    # e.g. {"cholesterol": ["zenodo_573274.json", "zenodo_573275.json"]}.
    files_per_molecule = molecules_df.groupby("entity_normalized")["json_file"].unique()
    logger.info(f"Found {len(files_per_molecule)} unique MOL entities.")
    # Classify each molecule and add it to the database if it is new.
    total = len(files_per_molecule)
    for i, (molecule, file_names) in enumerate(files_per_molecule.items(), start=1):
        dataset_paths = [annotations_path / file_name for file_name in file_names]
        try:
            category = classify_molecule(
                molecule, db_path, dataset_paths, model, prompt_path, logger
            )
        except RuntimeError:
            # PDB or UniProt is unreachable: an ID must not go to the LLM.
            logger.warning(f"'{molecule}' is skipped: it will be classified next time.")
            continue
        logger.info(f"[{i}/{total}] {molecule} -> {category}")

    database = load_database(db_path)
    new = database[~database["name"].isin(names_before)]
    logger.success(f"Added {len(new)}/{total} molecules to {db_path}.")
    log_database_stats(database, logger)
    elapsed_time = int(time.perf_counter() - start_time)
    logger.success(f"Classification duration: {timedelta(seconds=elapsed_time)}")
    return database


@click.command()
@click.option(
    "--annotations-path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="Folder containing the JSON annotation files.",
)
@click.option(
    "--db",
    "db_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="JSON database of the molecules (created or updated).",
)
@click.option(
    "--model",
    required=True,
    help=(
        "OpenRouter model: an LLM (e.g. google/gemma-4-31b-it) "
        "or a Jev decision model (e.g. typesafe/jev-1.14). "
        "Available models: https://openrouter.ai/models"
    ),
)
@click.option(
    "--prompt-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Prompt template of the LLM (not used by Jev).",
)
def run_main_from_cli(
    annotations_path: Path, db_path: Path, model: str, prompt_path: Path
) -> None:
    """Classify the MOL entities of JSON annotations into molecular categories."""
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    logger = create_logger(
        logpath=f"logs/molecule_classification/{annotations_path.name}_{date}.log"
    )
    create_molecules_database(annotations_path, db_path, model, prompt_path, logger)


if __name__ == "__main__":
    run_main_from_cli()
