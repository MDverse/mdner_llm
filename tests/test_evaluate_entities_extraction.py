"""Tests of evaluate_entities_extraction.py: scores of the predictions."""

import pandas as pd
import pytest

from mdner_llm.core.evaluate_entities_extraction import (
    compute_confusion_metrics_by_row,
    compute_scores,
    normalize_text,
)
from mdner_llm.models.entities import ListOfEntities


def test_predictions_are_compared_with_the_ground_truth() -> None:
    """Found, invented and missed entities are counted separately."""
    row = {
        "groundtruth_by_category": {"popc", "cholesterol"},
        "prediction_by_category": {"popc", "water"},
        "formatted_response": ListOfEntities(entities=[]),
    }
    result = compute_confusion_metrics_by_row(row)
    assert result["tp_entities"] == ["popc"]
    assert result["fp_entities"] == ["water"]
    assert result["fn_entities"] == ["cholesterol"]


def test_case_and_spaces_are_ignored() -> None:
    """Two entities that only differ by case or spaces are the same."""
    assert normalize_text(" Villin  Headpiece ") == normalize_text("villin headpiece")


@pytest.mark.parametrize(
    ("found", "invented", "missed", "precision", "recall", "f1"),
    [
        # Perfect predictions.
        (10, 0, 0, 1.0, 1.0, 1.0),
        # Half of the predictions are wrong, but nothing is missed.
        (5, 5, 0, 0.5, 1.0, 2 / 3),
        # Nothing is found: the scores are 0, not missing values.
        (0, 0, 5, 0.0, 0.0, 0.0),
    ],
)
def test_precision_recall_and_f1(
    found: int,
    invented: int,
    missed: int,
    precision: float,
    recall: float,
    f1: float,
) -> None:
    """The scores are the expected ones on simple examples."""
    invented_counts = pd.Series([invented])
    scores = compute_scores(
        pd.Series([found]), invented_counts, pd.Series([missed]), invented_counts
    )
    assert scores["precision"][0] == pytest.approx(precision)
    assert scores["recall"][0] == pytest.approx(recall)
    assert scores["f1"][0] == pytest.approx(f1)
