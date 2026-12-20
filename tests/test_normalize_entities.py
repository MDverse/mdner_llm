"""Tests of normalize_entities.py: normalization and hallucination check."""

from pathlib import Path

import pytest

from mdner_llm.normalization.normalize_entities import (
    check_hallucination,
    normalize_entity,
)

DATABASES_DIR = Path("data/normalization")
TEXT = "popc bilayer simulated with gromacs for 60 to 200 ns"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("300K", "300 K"),
        ("300 kelvin", "300 K"),
        ("37 °C", "310.15 K"),
        ("room temperature", "293 K"),
    ],
)
def test_temperatures_are_converted_to_kelvin(text: str, expected: str) -> None:
    """Every way of writing a temperature gives a value in kelvin."""
    assert normalize_entity(text, "STEMP")[0]["text_normalized"] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Cholesterol", "cholesterol"),
        ("POPC", "POPC"),
        ("CaCl₂", "CaCl2"),
        ("β-Amylase", "beta-amylase"),
    ],
)
def test_molecule_names_are_cleaned(text: str, expected: str) -> None:
    """Common names are in lowercase, but acronyms and formulas are kept."""
    assert normalize_entity(text, "MOL")[0]["text_normalized"] == expected


@pytest.mark.parametrize("text", ["GROMACS", "Gromacs", "gromacs"])
def test_software_names_use_the_official_name(text: str) -> None:
    """All the spellings of a software give its name in the database."""
    database = DATABASES_DIR / "software_names_registry.json"
    result = normalize_entity(text, "SOFTNAME", softname_db_path=database)
    assert result[0]["text_normalized"] == "GROMACS"


@pytest.mark.parametrize("text", ["CHARMM36", "Charmm36", "Charmm 36"])
def test_force_fields_use_the_official_name(text: str) -> None:
    """All the spellings of a force field give its name in the database."""
    database = DATABASES_DIR / "md_forcefields_registry.json"
    result = normalize_entity(text, "FFM", ffm_db_path=database)
    assert result[0]["text_normalized"] == "CHARMM36"


@pytest.mark.parametrize(
    ("entity", "category", "is_hallucinated"),
    [
        ("popc", "MOL", False),
        ("dppc", "MOL", True),
        ("gromacs", "SOFTNAME", False),
        ("namd", "SOFTNAME", True),
        ("200 ns", "STIME", False),
        # Start of the interval "60 to 200 ns".
        ("60 ns", "STIME", False),
        ("500 ns", "STIME", True),
    ],
)
def test_entities_absent_from_the_text_are_hallucinated(
    entity: str, category: str, *, is_hallucinated: bool
) -> None:
    """An entity is a hallucination if it is not in the text."""
    result = check_hallucination(entity, category, TEXT, "file.json", "url")
    assert result == is_hallucinated
