"""Module to evaluate the effect of confidence score thresholding across models."""

from pathlib import Path

import pandas as pd

from mdner_llm.core.evaluate_entities_extraction import (
    add_quality_columns,
    build_category_level_dataframe,
    compute_confusion_metrics_by_row,
    compute_grouped_stats,
    load_json_annotations_as_dataframe,
)


def evaluate_inferences_with_threshold(
    inferences_directory: Path | str,
    confidence_threshold: float | None = None,
) -> pd.DataFrame:
    """Evaluate the inferences in the specified directory with a confidence threshold.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the aggregated evaluation statistics
        for each model and category.

    Raises
    ------
    ValueError
        If no valid JSON annotations are found in the specified directory.
    """
    # Load the JSON annotations as a DataFrame.
    annotations_dataframe = load_json_annotations_as_dataframe(
        Path(inferences_directory)
    )
    # Check if the DataFrame is empty and raise an error if so.
    if annotations_dataframe.empty:
        msg = f"No valid JSON annotations found in {inferences_directory}."
        raise ValueError(msg)
    # Add quality columns based on the confidence threshold.
    quality_dataframe = add_quality_columns(
        annotations_dataframe, confidence_threshold=confidence_threshold
    )
    # Build a category-level DataFrame to compute confusion metrics.
    category_dataframe = build_category_level_dataframe(
        quality_dataframe, confidence_threshold=confidence_threshold
    )
    # Compute confusion metrics for each category.
    confusion_metrics = category_dataframe.apply(
        compute_confusion_metrics_by_row, axis=1
    )
    # Combine the category-level DataFrame with the confusion metrics.
    annotated_categories_dataframe = pd.concat(
        [category_dataframe, confusion_metrics], axis=1
    )
    # Compute grouped statistics for each model and category.
    grouped_statistics = compute_grouped_stats(
        quality_dataframe, annotated_categories_dataframe
    )
    # Add the confidence threshold to the grouped statistics DataFrame.
    grouped_statistics["threshold"] = confidence_threshold
    return grouped_statistics


def benchmark_confidence_threshold_impact(
    inferences_dir: Path | str,
    baseline_metrics: pd.DataFrame | Path | str,
    confidence_threshold: float = 0.8,
) -> pd.DataFrame:
    """Compare model performance before and after applying a confidence threshold.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the comparison of metrics before and after thresholding,
        including precision, recall, and F1 score for each model and category.
    """
    inferences_directory = Path(inferences_dir)
    baseline_dataframe = (
        pd.read_parquet(baseline_metrics)
        if isinstance(baseline_metrics, (Path, str))
        else baseline_metrics
    )
    # Filter out any baseline entries that are irrelevant to the models being evaluated.
    comparison_records = []
    # One directory per model (fine-tuned ones hold seed_*/fold_* subdirectories).
    model_directories = [
        path for path in sorted(inferences_directory.iterdir()) if path.is_dir()
    ]

    # Evaluate each model directory and compare metrics before and after thresholding.
    for model_directory in model_directories:
        if not any(model_directory.rglob("*.json")):
            continue
        filtered_statistics = evaluate_inferences_with_threshold(
            inferences_directory=model_directory,
            confidence_threshold=confidence_threshold,
        )
        display_model_name = model_directory.name
        # Exact match on the run name: a substring of the checkpoint name would
        # mix the zero-shot, short-label and fine-tuned runs of a model.
        baseline_matches = baseline_dataframe[
            baseline_dataframe["model"] == model_directory.name
        ]
        # Aggregate across folds for each category.
        for current_category, group in filtered_statistics.groupby("category"):
            cat_baseline = baseline_matches[
                baseline_matches["category"] == current_category
            ]
            precision_before = cat_baseline["precision"].mean()
            recall_before = cat_baseline["recall"].mean()
            f1_before = cat_baseline["f1"].mean()
            # Mean post-threshold metrics across all folds of this model.
            precision_after = group["precision"].mean()
            recall_after = group["recall"].mean()
            f1_after = group["f1"].mean()
            comparison_records.append(
                {
                    "model": display_model_name,
                    "category": current_category,
                    "threshold": confidence_threshold,
                    "precision_before": precision_before,
                    "precision_after": precision_after,
                    "delta_precision": precision_after - precision_before,
                    "recall_before": recall_before,
                    "recall_after": recall_after,
                    "delta_recall": recall_after - recall_before,
                    "f1_before": f1_before,
                    "f1_after": f1_after,
                    "delta_f1": f1_after - f1_before,
                }
            )

    return (
        pd.DataFrame(comparison_records)
        .sort_values(by=["category", "f1_after"], ascending=[True, False])
        .reset_index(drop=True)
    )
