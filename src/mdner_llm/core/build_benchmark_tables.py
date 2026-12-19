"""Gather the LLM benchmark evaluations in the tables read by the notebook."""

from pathlib import Path

import pandas as pd


def load_evaluations(eval_dir: Path, file_name: str) -> pd.DataFrame:
    """Concatenate one file of every evaluation, with its scenario and combo.

    Returns
    -------
    pd.DataFrame
        Rows of every evaluation.
    """
    frames = []
    # One folder per evaluation, e.g. "benchmark_models/<strategy>/<model>/<file_name>".
    for path in sorted(eval_dir.glob(f"*/**/{file_name}")):
        # The folder names tell which evaluation it is.
        scenario, *parts = path.parent.relative_to(eval_dir).parts
        df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
        if scenario == "consensus":
            # Name used in the plots, e.g. "consensus_gpt_qwen_th_0.5".
            group, _, threshold = parts
            combo, model_safe = f"consensus_{group}_{threshold}", group
            if path.suffix == ".csv":
                df["model_name"] = combo
        else:
            combo, model_safe = parts
        # Keep the origin of each row once all the tables are stacked.
        frames.append(df.assign(scenario=scenario, combo=combo, model_safe=model_safe))
    return pd.concat(frames, ignore_index=True)


def average_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Average the runs of each model and add std and number_of_runs columns.

    Returns
    -------
    pd.DataFrame
        One row per model and category.
    """
    # Every numeric column is a metric, except the number of texts.
    metrics = df.select_dtypes("number").columns.drop("number_of_texts_with_category")
    # The runs of a model are grouped together: run 1 is in "benchmark_models",
    # the others in "determinism" (sorting puts run 1 first).
    grouped = df.sort_values("scenario").groupby(["name", "category"], sort=False)
    # Mean of every run for the metrics, first run (scenario 2) for the rest.
    averaged = grouped.first()
    averaged[metrics] = grouped[metrics].mean()
    # Standard deviation between runs, empty for the models with a single run.
    averaged = averaged.join(grouped[metrics].std().add_suffix("_std"))
    return averaged.assign(number_of_runs=grouped.size()).reset_index()


def build_benchmark_tables(eval_dir: Path) -> None:
    """Write the three tables of the notebook from every evaluation in eval_dir."""
    # 1. Details: one row per model, text and category (entities found, missed...).
    details_df = load_evaluations(
        eval_dir, "per_text_and_category_confusion_metrics.parquet"
    )
    details_df.to_parquet(
        eval_dir / "all_per_text_and_category_confusion_metrics.parquet", index=False
    )

    # Scores: one row per model and category, with the column names of the plots.
    df = load_evaluations(eval_dir, "grouped_evaluation_metrics.csv")
    df = df.rename(
        columns={
            "model_name": "name",
            "framework_name": "framework",
            "nb_texts_with_category": "number_of_texts_with_category",
            "pct_correct_format": "correct_format_(%)",
            "pct_hallucinations": "hallucinations_(%)",
            "precision_no_hallucination": "precision_with_no_hallucination",
            "f1_no_hallucination": "f1_with_no_hallucination",
            "fbeta_0.5_no_hallucination": "fbeta_0.5_with_no_hallucination",
            "nb_predicted_entities": "number_of_predicted_entities",
            "total_cost_usd": "cost_total_($)",
            "total_inference_time_sec": "inference_time_total_(s)",
        }
    )
    # Cost and time per predicted entity (empty if the model predicted nothing).
    nb_entities = df["nb_predicted_entities_raw"].replace(0, pd.NA)
    df["cost_by_entity_($)"] = df["cost_total_($)"] / nb_entities
    df["inference_time_by_entity_(s)"] = df["inference_time_total_(s)"] / nb_entities

    # 2. Scenario 1: comparison of the prompting strategies.
    is_strategy = df["scenario"] == "benchmark_strategies"
    strategies_df = df[is_strategy].assign(
        with_guideline=df["combo"].str.contains("with_guidelines")
    )
    strategies_df.to_csv(eval_dir / "benchmark_strategies.csv", index=False)

    # 3. Scenarios 2 to 4: comparison of the models, averaged over their runs.
    models_df = average_runs(df[~is_strategy])
    models_df.to_csv(eval_dir / "benchmark_models.csv", index=False)
