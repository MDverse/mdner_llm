# Snakefile for training and evaluating GLiNER models.

import shutil
import yaml
from pathlib import Path
import pandas as pd

# Global paths.
CONFIG_MODELS_PATH = Path("workflow/configs/gliner_models.yaml")
GROUNDTRUTH_DIR = Path("data/groundtruth")
FFM_DB_PATH = Path("data/normalization/md_forcefields_registry.json")
SOFTNAME_DB_PATH = Path("data/normalization/software_names_registry.json")

# Evaluation directory (GLINER_ prefix: benchmark_llm.smk, included
# in the same Snakefile, defines its own EVAL_DIR).
GLINER_EVAL_DIR = "results/gliner/evaluation"

# Load models specification from YAML.
with open(CONFIG_MODELS_PATH, "r", encoding="utf-8") as file_stream:
    MODELS = yaml.safe_load(file_stream)

# LLM used to normalize STIME entities: same model as in the LLM benchmark.
with open("workflow/configs/llm_models.yaml", "r", encoding="utf-8") as file_stream:
    NORMALIZATION_MODEL = yaml.safe_load(file_stream)["normalization_model"]

ALL_MODELS = list(MODELS.keys())
TRAINABLE_MODELS = [model for model, meta in MODELS.items() if meta.get("is_trainable", False)]
ZEROSHOT_MODELS = [model for model, meta in MODELS.items() if not meta.get("is_trainable", False)]


# Load folds and training seeds from each model's training config.
MODEL_FOLDS = {}
MODEL_SEEDS = {}
for model in TRAINABLE_MODELS:
    config_file = Path(MODELS[model]["training_config_path"])
    with open(config_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    n_folds = cfg.get("data", {}).get("cv_folds", 5)
    MODEL_FOLDS[model] = list(range(1, n_folds + 1))
    # One training per seed (default: the single training seed of the YAML).
    MODEL_SEEDS[model] = cfg.get("seeds", [cfg.get("training", {}).get("seed", 42)])


def get_all_evaluation_targets(wildcards) -> dict[str, list[str]]:
    """Generate expected intermediate evaluation targets in the evaluation directory."""
    csv_targets = []
    parquet_targets = []

    # Trainable models produce evaluation files per seed and fold
    for model in TRAINABLE_MODELS:
        for seed in MODEL_SEEDS[model]:
            for fold in MODEL_FOLDS[model]:
                csv_targets.append(
                    f"{GLINER_EVAL_DIR}/folds/{model}/seed_{seed}/fold_{fold}/grouped_evaluation_metrics.csv"
                )
                parquet_targets.append(
                    f"{GLINER_EVAL_DIR}/folds/{model}/seed_{seed}/fold_{fold}/per_text_and_category_confusion_metrics.parquet"
                )

    # Zero-shot models produce a single evaluation
    for model in ZEROSHOT_MODELS:
        csv_targets.append(
            f"{GLINER_EVAL_DIR}/zeroshot/{model}/grouped_evaluation_metrics.csv"
        )
        parquet_targets.append(
            f"{GLINER_EVAL_DIR}/zeroshot/{model}/per_text_and_category_confusion_metrics.parquet"
        )

    return {"csvs": csv_targets, "parquets": parquet_targets}


def format_seconds_to_hhmmss(total_seconds: float) -> str:
    """Convert a duration in seconds into hh:mm:ss format."""
    total_seconds_int = int(round(total_seconds))
    hours = total_seconds_int // 3600
    minutes = (total_seconds_int % 3600) // 60
    seconds = total_seconds_int % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


rule run_benchmark_gliner:
    input:
        f"{GLINER_EVAL_DIR}/benchmark_models_grouped_metrics.csv",
        f"{GLINER_EVAL_DIR}/all_folds_grouped_metrics.parquet",
        f"{GLINER_EVAL_DIR}/all_folds_per_text_and_category_confusion_metrics.parquet",


# To distinguish from fold wildcards, we restrict the model wildcard to not include slashes.
wildcard_constraints:
    model="[^/]+",
    seed=r"\d+",
    fold=r"\d+",


# Train all cross-validation folds in a single execution per model and seed.
rule train_gliner:
    input:
        config=lambda wildcards: MODELS[wildcards.model]["training_config_path"],
        # Retrain when annotations or training code change.
        annotations=sorted(GROUNDTRUTH_DIR.glob("*.json")),
        code="src/mdner_llm/gliner/train_gliner.py",
    output:
        flag=touch("results/gliner/models/{model}/seed_{seed}/.done"),
    params:
        base_model=lambda wildcards: MODELS[wildcards.model]["base_model"],
    resources:
        gpu=1,
    # Use the CLI (not a Python import) so that torch and gliner2
    # are only loaded during training, not at every Snakemake call.
    shell:
        """
        uv run train-gliner \
            --config-path {input.config} \
            --model-name {params.base_model} \
            --experiment-name {wildcards.model} \
            --seed {wildcards.seed}
        """


# Run inference for trainable models across cross-validation folds.
rule run_gliner_inference_folds:
    input:
        training_done="results/gliner/models/{model}/seed_{seed}/.done",
    output:
        flag=touch("results/gliner/inferences/folds/{model}/seed_{seed}/fold_{fold}/.done"),
    params:
        text="results/gliner/models/{model}/seed_{seed}/fold_{fold}/data/test.jsonl",
        metadata="results/gliner/models/{model}/seed_{seed}/fold_{fold}/data/test_metadata.txt",
        model_path=lambda wildcards: MODELS[wildcards.model][
            "model_path"
        ].format(seed=wildcards.seed, fold=wildcards.fold),
        out_dir="results/gliner/inferences/folds/{model}/seed_{seed}/fold_{fold}",
    shell:
        """
        # Remove outputs of previous runs: files are timestamped, so stale
        # ones would otherwise be evaluated together with the new ones.
        find {params.out_dir} -maxdepth 1 -name "*.json" -delete 2>/dev/null || true
        uv run extract-entities-with-gliner-all-texts \
            --text-path {params.text} \
            --metadata-path {params.metadata} \
            --model-path {params.model_path} \
            --output-dir {params.out_dir}
        """


# Run inference for zero-shot models directly on the ground truth directory.
rule run_gliner_inference_zeroshot:
    input:
        groundtruth_dir=str(GROUNDTRUTH_DIR),
    output:
        flag=touch("results/gliner/inferences/{model}/.done"),
    params:
        out_dir="results/gliner/inferences/{model}",
        model_path=lambda wildcards: MODELS[wildcards.model]["model_path"],
    shell:
        """
        # Remove outputs of previous runs: files are timestamped, so stale
        # ones would otherwise be evaluated together with the new ones.
        find {params.out_dir} -maxdepth 1 -name "*.json" -delete 2>/dev/null || true
        uv run extract-entities-with-gliner-all-texts \
            --texts-path {input.groundtruth_dir} \
            --model-path {params.model_path} \
            --output-dir {params.out_dir}
        """


# Normalize entities extracted from fold-based inferences.
rule normalize_gliner_folds:
    input:
        flag="results/gliner/inferences/folds/{model}/seed_{seed}/fold_{fold}/.done",
        ffm_db=str(FFM_DB_PATH),
        soft_db=str(SOFTNAME_DB_PATH),
    output:
        flag=touch(
            "results/gliner/inferences_normalized/folds/{model}/seed_{seed}/fold_{fold}/.done"
        ),
    params:
        norm_model=NORMALIZATION_MODEL,
        inf_dir="results/gliner/inferences/folds/{model}/seed_{seed}/fold_{fold}",
        out_dir="results/gliner/inferences_normalized/folds/{model}/seed_{seed}/fold_{fold}",
    shell:
        """
        # Remove outputs of previous runs: files are timestamped, so stale
        # ones would otherwise be evaluated together with the new ones.
        find {params.out_dir} -maxdepth 1 -name "*.json" -delete 2>/dev/null || true
        uv run normalize-extracted-entities \
            --inferences-dir {params.inf_dir} \
            --ffm-db-path {input.ffm_db} \
            --softname-db-path {input.soft_db} \
            --model-name "{params.norm_model}" \
            --output-dir {params.out_dir}
        """


# Normalize entities extracted from zero-shot inferences.
rule normalize_gliner_zeroshot:
    wildcard_constraints:
        model="|".join(ZEROSHOT_MODELS) if ZEROSHOT_MODELS else "$^",
    input:
        flag="results/gliner/inferences/{model}/.done",
        ffm_db=str(FFM_DB_PATH),
        soft_db=str(SOFTNAME_DB_PATH),
    output:
        flag=touch("results/gliner/inferences_normalized/{model}/.done"),
    params:
        norm_model=NORMALIZATION_MODEL,
        inf_dir="results/gliner/inferences/{model}",
        out_dir="results/gliner/inferences_normalized/{model}",
    shell:
        """
        # Remove outputs of previous runs: files are timestamped, so stale
        # ones would otherwise be evaluated together with the new ones.
        find {params.out_dir} -maxdepth 1 -name "*.json" -delete 2>/dev/null || true
        uv run normalize-extracted-entities \
            --inferences-dir {params.inf_dir} \
            --ffm-db-path {input.ffm_db} \
            --softname-db-path {input.soft_db} \
            --model-name "{params.norm_model}" \
            --output-dir {params.out_dir}
        """


# Evaluate predictions on a single cross-validation fold using normalized entities.
rule evaluate_single_fold:
    input:
        "results/gliner/inferences_normalized/folds/{model}/seed_{seed}/fold_{fold}/.done",
    output:
        csv=temp(
            f"{GLINER_EVAL_DIR}/folds/{{model}}/seed_{{seed}}/fold_{{fold}}/grouped_evaluation_metrics.csv"
        ),
        parquet=temp(
            f"{GLINER_EVAL_DIR}/folds/{{model}}/seed_{{seed}}/fold_{{fold}}/per_text_and_category_confusion_metrics.parquet"
        ),
    params:
        inf_dir="results/gliner/inferences_normalized/folds/{model}/seed_{seed}/fold_{fold}",
        res_dir=f"{GLINER_EVAL_DIR}/folds/{{model}}/seed_{{seed}}/fold_{{fold}}",
    shell:
        """
        uv run evaluate-entities-extraction \
            --inferences-dir {params.inf_dir} \
            --results-dir {params.res_dir}
        """


# Evaluate predictions for zero-shot models using normalized entities.
rule evaluate_zeroshot:
    wildcard_constraints:
        model="|".join(ZEROSHOT_MODELS) if ZEROSHOT_MODELS else "$^",
    input:
        "results/gliner/inferences_normalized/{model}/.done",
    output:
        csv=temp(
            f"{GLINER_EVAL_DIR}/zeroshot/{{model}}/grouped_evaluation_metrics.csv"
        ),
        parquet=temp(
            f"{GLINER_EVAL_DIR}/zeroshot/{{model}}/per_text_and_category_confusion_metrics.parquet"
        ),
    params:
        inf_dir="results/gliner/inferences_normalized/{model}",
        res_dir=f"{GLINER_EVAL_DIR}/zeroshot/{{model}}",
    shell:
        """
        uv run evaluate-entities-extraction \
            --inferences-dir {params.inf_dir} \
            --results-dir {params.res_dir}
        """


# Merge evaluations from both folds and zero-shot runs into single parquet files.
rule merge_all_evaluations:
    input:
        unpack(get_all_evaluation_targets),
    output:
        all_grouped_parquet=f"{GLINER_EVAL_DIR}/all_folds_grouped_metrics.parquet",
        all_detailed_parquet=f"{GLINER_EVAL_DIR}/all_folds_per_text_and_category_confusion_metrics.parquet",
    run:
        grouped_frames = []
        detailed_frames = []

        for model in TRAINABLE_MODELS:
            for seed in MODEL_SEEDS[model]:
                for fold in MODEL_FOLDS[model]:
                    run_dir = f"{GLINER_EVAL_DIR}/folds/{model}/seed_{seed}/fold_{fold}"
                    df_grp = pd.read_csv(f"{run_dir}/grouped_evaluation_metrics.csv")
                    df_grp["seed"] = seed
                    df_grp["fold"] = fold
                    df_grp["model"] = model
                    grouped_frames.append(df_grp)

                    df_det = pd.read_parquet(
                        f"{run_dir}/per_text_and_category_confusion_metrics.parquet"
                    )
                    df_det["seed"] = seed
                    df_det["fold"] = fold
                    df_det["model"] = model
                    detailed_frames.append(df_det)

        for model in ZEROSHOT_MODELS:
            csv_path = (
                f"{GLINER_EVAL_DIR}/zeroshot/{model}/grouped_evaluation_metrics.csv"
            )
            df_grp = pd.read_csv(csv_path)
            df_grp["seed"] = "none"
            df_grp["fold"] = "all"
            df_grp["model"] = model
            grouped_frames.append(df_grp)

            parquet_path = f"{GLINER_EVAL_DIR}/zeroshot/{model}/per_text_and_category_confusion_metrics.parquet"
            df_det = pd.read_parquet(parquet_path)
            df_det["seed"] = "none"
            df_det["fold"] = "all"
            df_det["model"] = model
            detailed_frames.append(df_det)

        final_grouped = pd.concat(grouped_frames, ignore_index=True)
        final_grouped["seed"] = final_grouped["seed"].astype(str)
        final_grouped["fold"] = final_grouped["fold"].astype(str)
        final_grouped.to_parquet(output.all_grouped_parquet, index=False)

        final_detailed = pd.concat(detailed_frames, ignore_index=True)
        final_detailed["seed"] = final_detailed["seed"].astype(str)
        final_detailed["fold"] = final_detailed["fold"].astype(str)
        final_detailed.to_parquet(output.all_detailed_parquet, index=False)

# Generate benchmark_models grouped metrics CSV across all models and categories.
rule generate_benchmark_models_csv:
    input:
        all_grouped_parquet=f"{GLINER_EVAL_DIR}/all_folds_grouped_metrics.parquet",
    output:
        benchmark_csv=f"{GLINER_EVAL_DIR}/benchmark_models_grouped_metrics.csv",
    run:
        # Read the combined grouped metrics parquet file.
        df_all = pd.read_parquet(input.all_grouped_parquet)
        rows = []
        # Iterate over each model.
        for model_key, meta in MODELS.items():
            df_model = df_all[df_all["model"] == model_key]
            if df_model.empty:
                continue
            # Compute metrics for each category within each model,
            # averaging scores over all seeds and folds for trainable models.
            for category, df_cat in df_model.groupby("category"):
                # Each text is predicted once per seed: divide sums by the number
                # of seeds to report counts and totals for one pass over the dataset.
                n_seeds = df_cat["seed"].nunique()
                total_cost = float(df_cat["total_cost_usd"].sum()) / n_seeds if "total_cost_usd" in df_cat else 0.0
                total_time = float(df_cat["total_inference_time_sec"].sum()) / n_seeds if "total_inference_time_sec" in df_cat else 0.0
                total_preds = int(df_cat["nb_predicted_entities_raw"].sum() / n_seeds) if "nb_predicted_entities_raw" in df_cat else 0

                cost_per_ent = (total_cost / total_preds) if total_preds > 0 else None
                time_per_ent = (total_time / total_preds) if total_preds > 0 else None

                rows.append({
                    "Inference_date": str(df_cat["inference_date"].max()) if "inference_date" in df_cat else "",
                    "Model": meta["display_name"],
                    "Category": category,
                    "Number_of_texts_with_category": int(df_cat["nb_texts_with_category"].sum() / n_seeds) if "nb_texts_with_category" in df_cat else 0,
                    "Correct_format_(%)": float(df_cat["pct_correct_format"].mean()),
                    "Hallucinations_(%)": float(df_cat["pct_hallucinations"].mean()),
                    "Precision": float(df_cat["precision"].mean()),
                    "Precision_with_no_hallucination": float(df_cat["precision_no_hallucination"].mean()) if "precision_no_hallucination" in df_cat else float(df_cat["precision"].mean()),
                    "Recall": float(df_cat["recall"].mean()),
                    "F1": float(df_cat["f1"].mean()),
                    "F1_with_no_hallucination": float(df_cat["f1_no_hallucination"].mean()) if "f1_no_hallucination" in df_cat else float(df_cat["f1"].mean()),
                    "Fbeta_0.5": float(df_cat["fbeta_0.5"].mean()),
                    "Fbeta_0.5_with_no_hallucination": float(df_cat["fbeta_0.5_no_hallucination"].mean()),
                    "Cost_by_entity_($)": cost_per_ent,
                    "Inference_time_by_entity_(s)": time_per_ent,
                    "Number_of_predicted_entities": total_preds,
                    "Cost_total_($)": total_cost,
                    "Inference_time_total_(s)": total_time,
                    "Inference_time_total_(hh:mm:ss)": format_seconds_to_hhmmss(total_time),
                })

        pd.DataFrame(rows).to_csv(output.benchmark_csv, index=False)