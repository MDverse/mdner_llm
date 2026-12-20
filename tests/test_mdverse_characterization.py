"""Tests of the MDverse characterization: normalized files and shared predictions."""

import json
from pathlib import Path

from mdner_llm.annotations.build_entity_inventory import collect_entities
from mdner_llm.visualization.mdverse import get_predictions


def test_normalized_names_are_read_without_hallucinations(tmp_path: Path) -> None:
    """Names are read as they are, and can be compared between models."""
    entity = {"category": "MOL", "text": "popc", "text_normalized": "POPC"}
    entities = [
        {**entity, "is_hallucinated": False, "molecular_type": "Lipid"},
        {**entity, "is_hallucinated": False, "molecular_type": "Lipid"},
        {**entity, "is_hallucinated": True, "text_normalized": "DPPC"},
    ]
    data = {
        "input_json_path": "data/mdverse/zenodo_1.json",
        "normalized_entities": {"entities": entities},
    }
    (tmp_path / "normalized_model.json").write_text(json.dumps(data))
    df = collect_entities(tmp_path)
    assert df["molecular_type"].tolist() == ["Lipid", "Lipid"]
    assert get_predictions(df) == {("zenodo_1.json", "MOL", "POPC")}
