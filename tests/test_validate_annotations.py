"""Tests of validate_annotations.py: annotations of the ground truth."""

import json
from pathlib import Path

import pytest

from mdner_llm.annotations.categories import CATEGORIES
from mdner_llm.annotations.validate_annotations import validate_annotations

GROUNDTRUTH_DIR = Path("data/groundtruth")
GROUNDTRUTH_FILES = sorted(GROUNDTRUTH_DIR.glob("*.json"))


def test_ground_truth_is_not_empty() -> None:
    """The annotated texts are found."""
    assert GROUNDTRUTH_FILES


@pytest.mark.parametrize("json_path", GROUNDTRUTH_FILES, ids=lambda path: path.stem)
def test_entities_match_the_text(json_path: Path) -> None:
    """Each entity has a known category and is at the right place in the text."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for entity in data["entities"]:
        assert entity["category"] in CATEGORIES
        assert data["raw_text"][entity["start"] : entity["end"]] == entity["text"]


@pytest.mark.parametrize(
    ("entities", "expected_error"),
    [
        (
            [{"text": "DPPC", "start": 0, "end": 4, "category": "MOL"}],
            "text_mismatches",
        ),
        (
            [{"text": "POPC", "start": 0, "end": 4, "category": "LIPID"}],
            "unknown_categories",
        ),
        (
            [
                {"text": "POPC bilayer", "start": 0, "end": 12, "category": "MOL"},
                {"text": "bilayer", "start": 5, "end": 12, "category": "MOL"},
            ],
            "overlaps",
        ),
    ],
)
def test_annotation_errors_are_detected(
    tmp_path: Path, entities: list[dict], expected_error: str
) -> None:
    """Wrong text, unknown category and overlapping entities are reported."""
    json_path = tmp_path / "annotation.json"
    data = {"raw_text": "POPC bilayer", "entities": entities}
    json_path.write_text(json.dumps(data), encoding="utf-8")
    assert validate_annotations(str(json_path))[expected_error] == 1
