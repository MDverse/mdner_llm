"""Tests of aggregate_consensus_entities.py: vote between several models."""

import pytest

from mdner_llm.core.aggregate_consensus_entities import (
    build_consensus_output,
    compute_consensus,
)
from mdner_llm.models.entities import ListOfEntities

POPC = {"text": "POPC", "category": "MOL"}
GROMACS = {"text": "GROMACS", "category": "SOFTNAME"}


def make_annotation(model_name: str, entities: list[dict]) -> dict:
    """Create the annotation of a text by a model.

    Returns
    -------
    dict
        Annotation with the fields needed by the consensus.
    """
    return {
        "model_name": model_name,
        "temperature": [1.0],
        "timestamp": "2026-01-01T00:00:00",
        "status": ["ok"],
        "formatted_response": ListOfEntities.model_validate({"entities": entities}),
    }


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        # One model out of two is enough.
        (0.5, ["POPC", "GROMACS"]),
        # Both models must agree.
        (1.0, ["POPC"]),
    ],
)
def test_consensus_keeps_entities_with_enough_votes(
    threshold: float, expected: list[str]
) -> None:
    """POPC is found by both models, GROMACS by only one."""
    annotations = [
        make_annotation("model_1", [POPC, GROMACS]),
        make_annotation("model_2", [POPC]),
    ]
    consensus, entity_objects = compute_consensus(annotations)
    output = build_consensus_output(annotations, consensus, entity_objects, threshold)
    entities = output["formatted_response"]["entities"]
    assert [entity["text"] for entity in entities] == expected
