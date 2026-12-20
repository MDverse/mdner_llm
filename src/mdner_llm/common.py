"""Common utility functions used across the project."""

import glob
import os
import re
import unicodedata
from pathlib import Path

from dotenv import load_dotenv

# Characters replaced by their ASCII equivalent, or removed.
SPECIAL_CHARACTERS = str.maketrans(
    {
        "\u2010": "-",  # hyphen (NFKC also turns the non-breaking hyphen into it)
        "\u2212": "-",  # minus sign, e.g. in "U(VI)-complex"
        "\u2013": "-",  # en dash, often used for charges
        "\u2014": "-",  # em dash, e.g. in "protein-ligand"
        "\u2019": "'",  # curly apostrophe, e.g. in "glycol's"
        "\xad": None,  # soft (invisible) hyphen
    }
)


def ensure_dir(ctx, param, value: Path) -> Path:
    """
    Create the directory if it does not already exist.

    Callback for Click options to ensure the provided path
    is a valid directory. Behaves like `mkdir -p`.

    Parameters
    ----------
    ctx : click.Context
        The Click context for the current command invocation.
        (Required by Click callbacks but unused in this function.)
    param : click.Parameter
        The Click parameter associated with this callback.
        (Required by Click callbacks but unused in this function.)
    value : Path
        The directory path provided by the user, already converted
        into a `pathlib.Path` object by Click.

    Returns
    -------
    Path
        The same path, after ensuring the directory exists.
    """
    value.mkdir(parents=True, exist_ok=True)
    return value


def sanitize_filename(s: str) -> str:
    """Replace unsafe characters for filenames.

    Returns
    -------
    str
        A sanitized string safe for use as a filename.
    """
    return re.sub(r"[^\w\-_.]", "_", s)


def has_annotation(output_dir: Path, text_path: Path) -> bool:
    """Tell if a text already has an output JSON, e.g. "zenodo_123_<...>.json".

    Returns
    -------
    bool
        True if output_dir contains a JSON file starting with the text name.
    """
    prefixes = {text_path.stem, sanitize_filename(text_path.stem)}
    return any(
        any(output_dir.glob(f"{glob.escape(prefix)}_*.json")) for prefix in prefixes
    )


def load_api_key(key: str) -> str:
    """
    Load an API key from .env file or environment variables.

    Returns
    -------
    str
        The API key string.

    Raises
    ------
    ValueError
        If the API key is not found in the environment variables.
    """
    # Load all environment variables from .env file (if it exists)
    load_dotenv()
    # to ensure we can access them via os.getenv
    api_key = os.getenv(key)
    # If the key is not found in environment variables
    if api_key is None:
        msg = f"{key} must be set in the environment."
        # raise an error to prevent further execution without a valid API key
        raise ValueError(msg)
    return api_key


def clean_text(text: str) -> str:
    """Put special characters in ASCII and collapse the spaces.

    Returns
    -------
    str
        Cleaned text with the same case, e.g. "CaCl₂ " -> "CaCl2".
    """
    text = unicodedata.normalize("NFKC", text).translate(SPECIAL_CHARACTERS)
    return " ".join(text.split())


def get_raw_entities(data: dict) -> list[dict]:
    """Get the entity list from an annotation payload.

    Returns
    -------
    list[dict]
        Raw entities of the payload.
    """
    formatted_response = data.get("formatted_response") or []
    # Nested format: {"formatted_response": {"entities": [...]}}
    if isinstance(formatted_response, dict):
        formatted_response = formatted_response.get("entities", [])
    # Flat formats: top-level entities or formatted_response as a list
    return data.get("entities") or formatted_response
