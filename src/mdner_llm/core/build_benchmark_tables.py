"""Gather the LLM benchmark evaluations in the tables read by the notebook."""

import re
from collections import defaultdict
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


def read_prompt_examples(prompt_path: Path) -> dict[tuple[str, str], set[str]]:
    """Read the good and bad examples of each category in a saved prompt.

    Returns
    -------
    dict[tuple[str, str], set[str]]
        Lowercase examples, e.g. {("MOL", "Good examples"): {"popc", "2rh1"}}.
    """
    prompt = prompt_path.read_text(encoding="utf-8")
    # Only keep the rules, not the text to annotate at the end of the prompt.
    rules = prompt.split("## Output format")[0]
    examples = defaultdict(set)
    category = section = ""
    for line in rules.splitlines():
        # Category title, e.g. "### Molecule: MOL".
        if line.startswith("### "):
            category = line.split(": ")[-1]
        # Section title, e.g. "#### Good examples".
        elif line.startswith("#### "):
            section = line.removeprefix("#### ")
        # Example, e.g. "- `DNA` (Rule 7)": keep the text between backticks.
        elif line.startswith("- ") and section in {"Good examples", "Bad examples"}:
            example = line.split("`")[1]
            examples[category, section].add(example.lower())
    return examples


def compare_with_prompt_examples(
    details_df: pd.DataFrame, raw_dir: Path
) -> pd.DataFrame:
    """Compare the entities of each run with the examples given in its prompt.

    Returns
    -------
    pd.DataFrame
        One row per run, to add to its OVERALL_MICRO scores.
    """
    counts = []
    for row in details_df.itertuples():
        # Examples given to the model in the prompt of this text.
        prompt_name = f"{Path(row.input_json_path).stem}_prompt.txt"
        examples = read_prompt_examples(
            raw_dir / row.combo / row.model_safe / prompt_name
        )
        good = examples[row.category, "Good examples"]
        # Bad examples that the model could have extracted (whole words only).
        bad_in_text = {
            example
            for example in examples[row.category, "Bad examples"]
            if re.search(rf"(?<!\w){re.escape(example)}(?!\w)", row.text.lower())
        }
        # Counts for one text and one category.
        counts.append(
            {
                "scenario": row.scenario,
                "combo": row.combo,
                "model_safe": row.model_safe,
                "correct": len(row.tp_entities),
                "to_find": len(row.groundtruth_by_category),
                "seen_correct": len(good.intersection(row.tp_entities)),
                "seen_to_find": len(good.intersection(row.groundtruth_by_category)),
                "bad_in_text": len(bad_in_text),
                "bad_extracted": len(
                    bad_in_text.intersection(row.prediction_by_category)
                ),
            }
        )
    # One row per run: add up the counts of all its texts and categories.
    counts_df = pd.DataFrame(counts)
    total = counts_df.groupby(["scenario", "combo", "model_safe"]).sum()
    # "Seen" entities are good examples of the prompt, "unseen" ones are the others.
    return pd.DataFrame(
        {
            "category": "OVERALL_MICRO",
            "seen_among_correct_(%)": 100 * total["seen_correct"] / total["correct"],
            "recall_seen": total["seen_correct"] / total["seen_to_find"],
            "recall_unseen": (total["correct"] - total["seen_correct"])
            / (total["to_find"] - total["seen_to_find"]),
            "bad_examples_extracted_(%)": 100
            * total["bad_extracted"]
            / total["bad_in_text"],
        }
    ).reset_index()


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
    # Consensus runs have no prompt, so nothing to compare with its examples.
    has_prompt = details_df["scenario"].isin(["benchmark_models", "determinism"])
    examples_df = compare_with_prompt_examples(
        details_df[has_prompt], eval_dir.parent / "inferences" / "raw"
    )
    models_df = average_runs(df[~is_strategy].merge(examples_df, how="left"))
    models_df.to_csv(eval_dir / "benchmark_models.csv", index=False)
