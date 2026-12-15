# Snakefile for training and evaluating GLiNER models.

import yaml
from pathlib import Path
import pandas as pd

GROUNDTRUTH_DIR = Path("data/groundtruth")
FFM_DB_PATH = "data/normalization/md_forcefields_registry.json"
SOFTNAME_DB_PATH = "data/normalization/software_names_registry.json"
GLINER_DIR = "results/gliner"

# Models to benchmark (GLINER_ prefix: the other .smk files are included in
# the same Snakefile and define their own names).
with open("workflow/configs/gliner_models.yaml", "r", encoding="utf-8") as file:
    GLINER_BENCHMARK_MODELS = yaml.safe_load(file)

# LLM used to normalize STIME entities: same model as in the LLM benchmark.
with open("workflow/configs/llm_models.yaml", "r", encoding="utf-8") as file:
    NORMALIZATION_MODEL = yaml.safe_load(file)["normalization_model"]

# One run per zero-shot model, and per seed and fold of each fine-tuned model.
# A run is a directory below inferences/, inferences_normalized/ and evaluation/.
# Example: "gliner2-base-v1" or "gliner2-base-v1-finetuned/seed_42/fold_1".
GLINER_RUNS = {}
for model, model_config in GLINER_BENCHMARK_MODELS.items():
    if not model_config.get("is_trainable", False):
        GLINER_RUNS[model] = {"seed": "none", "fold": "all", "model": model}
        continue
    with open(model_config["training_config_path"], "r", encoding="utf-8") as file:
        training_config = yaml.safe_load(file)
    for seed in training_config["seeds"]:
        for fold in range(1, training_config["data"]["cv_folds"] + 1):
            run = f"{model}/seed_{seed}/fold_{fold}"
            GLINER_RUNS[run] = {"seed": str(seed), "fold": str(fold), "model": model}


def get_zeroshot_options(wildcards) -> str:
    """Build the extraction options of a zero-shot model from its YAML entry."""
    model_config = GLINER_BENCHMARK_MODELS[wildcards.model]
    options = f"--threshold {model_config.get('threshold', 0.5)}"
    if model_config.get("short_labels"):
        options += " --short-labels"
    if model_config.get("merge_adjacent"):
        options += " --merge-adjacent"
    return options


rule run_benchmark_gliner:
    input:
        f"{GLINER_DIR}/evaluation/all_folds_grouped_metrics.parquet",
        f"{GLINER_DIR}/evaluation/all_folds_per_text_and_category_confusion_metrics.parquet",


# Model names have no slash, so "{model}/.done" and
# "{model}/seed_{seed}/fold_{fold}/.done" never match the same path.
wildcard_constraints:
    model="[^/]+",
    seed=r"\d+",
    fold=r"\d+",


# Train all cross-validation folds of a model in one job per seed.
rule train_gliner:
    input:
        config=lambda wildcards: GLINER_BENCHMARK_MODELS[wildcards.model][
            "training_config_path"
        ],
        # Retrain when annotations or training code change.
        annotations=sorted(GROUNDTRUTH_DIR.glob("*.json")),
        code="src/mdner_llm/gliner/train_gliner.py",
    output:
        touch(f"{GLINER_DIR}/models/{{model}}/seed_{{seed}}/.done"),
    params:
        base_model=lambda wildcards: GLINER_BENCHMARK_MODELS[wildcards.model][
            "base_model"
        ],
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
        # Keep only the best model of each fold: the other checkpoints
        # (several GB each) would fill the disk.
        find {GLINER_DIR}/models/{wildcards.model}/seed_{wildcards.seed} \
            -mindepth 2 -maxdepth 2 -type d \( -name "checkpoint-*" -o -name final \) \
            -exec rm -rf {{}} +
        """


# Fine-tuned models: predict the test texts of each fold.
rule run_gliner_inference_finetuned:
    input:
        f"{GLINER_DIR}/models/{{model}}/seed_{{seed}}/.done",
    output:
        touch(f"{GLINER_DIR}/inferences/{{model}}/seed_{{seed}}/fold_{{fold}}/.done"),
    params:
        # Test texts of the fold: their JSON paths in data/groundtruth.
        texts_list=f"{GLINER_DIR}/models/{{model}}/seed_{{seed}}/fold_{{fold}}/data/test_metadata.txt",
        model_path=lambda wildcards: GLINER_BENCHMARK_MODELS[wildcards.model][
            "model_path"
        ].format(seed=wildcards.seed, fold=wildcards.fold),
        out_dir=lambda wildcards, output: Path(output[0]).parent,
    resources:
        # Each inference loads a model on the GPU: without this, Snakemake
        # runs dozens of them at once and the GPU runs out of memory.
        gpu=1,
    shell:
        """
        # Remove outputs of previous runs: files are timestamped, so stale
        # ones would otherwise be evaluated together with the new ones.
        find {params.out_dir} -maxdepth 1 -name "*.json" -delete 2>/dev/null || true
        uv run extract-entities-with-gliner-all-texts \
            --texts-path {params.texts_list} \
            --model-path {params.model_path} \
            --output-dir {params.out_dir}
        """


# Zero-shot models: predict all ground truth texts.
rule run_gliner_inference_zeroshot:
    input:
        str(GROUNDTRUTH_DIR),
    output:
        touch(f"{GLINER_DIR}/inferences/{{model}}/.done"),
    params:
        # Extraction script: the GLiNER one unless the model sets its own.
        script=lambda wildcards: GLINER_BENCHMARK_MODELS[wildcards.model].get(
            "script", "extract-entities-with-gliner-all-texts"
        ),
        model_path=lambda wildcards: GLINER_BENCHMARK_MODELS[wildcards.model][
            "model_path"
        ],
        options=get_zeroshot_options,
        out_dir=lambda wildcards, output: Path(output[0]).parent,
    resources:
        gpu=1,
    shell:
        """
        find {params.out_dir} -maxdepth 1 -name "*.json" -delete 2>/dev/null || true
        uv run {params.script} \
            --texts-path {input} \
            --model-path {params.model_path} \
            --output-dir {params.out_dir} \
            {params.options}
        """


# Normalize the predicted entities of one run.
rule normalize_gliner:
    input:
        f"{GLINER_DIR}/inferences/{{run}}/.done",
        ffm_db=FFM_DB_PATH,
        soft_db=SOFTNAME_DB_PATH,
    output:
        touch(f"{GLINER_DIR}/inferences_normalized/{{run}}/.done"),
    params:
        inferences_dir=lambda wildcards, input: Path(input[0]).parent,
        out_dir=lambda wildcards, output: Path(output[0]).parent,
    shell:
        """
        find {params.out_dir} -maxdepth 1 -name "*.json" -delete 2>/dev/null || true
        uv run normalize-extracted-entities \
            --inferences-dir {params.inferences_dir} \
            --ffm-db-path {input.ffm_db} \
            --softname-db-path {input.soft_db} \
            --model-name "{NORMALIZATION_MODEL}" \
            --output-dir {params.out_dir} \
            --hallucination-only
        """


# Evaluate the normalized entities of one run against the ground truth.
rule evaluate_gliner:
    input:
        f"{GLINER_DIR}/inferences_normalized/{{run}}/.done",
    output:
        csv=f"{GLINER_DIR}/evaluation/{{run}}/grouped_evaluation_metrics.csv",
        parquet=f"{GLINER_DIR}/evaluation/{{run}}/per_text_and_category_confusion_metrics.parquet",
    params:
        inferences_dir=lambda wildcards, input: Path(input[0]).parent,
        results_dir=lambda wildcards, output: Path(output.csv).parent,
    shell:
        """
        uv run evaluate-entities-extraction \
            --inferences-dir {params.inferences_dir} \
            --results-dir {params.results_dir}
        """


# Merge the evaluations of all runs, with their model, seed and fold.
rule merge_gliner_evaluations:
    input:
        csvs=expand(
            f"{GLINER_DIR}/evaluation/{{run}}/grouped_evaluation_metrics.csv",
            run=GLINER_RUNS,
        ),
        parquets=expand(
            f"{GLINER_DIR}/evaluation/{{run}}/per_text_and_category_confusion_metrics.parquet",
            run=GLINER_RUNS,
        ),
    output:
        grouped=f"{GLINER_DIR}/evaluation/all_folds_grouped_metrics.parquet",
        detailed=f"{GLINER_DIR}/evaluation/all_folds_per_text_and_category_confusion_metrics.parquet",
    run:
        grouped_frames = []
        detailed_frames = []
        # expand() keeps the order of GLINER_RUNS.
        for csv_path, parquet_path, run_info in zip(
            input.csvs, input.parquets, GLINER_RUNS.values(), strict=True
        ):
            grouped_frames.append(pd.read_csv(csv_path).assign(**run_info))
            detailed_frames.append(pd.read_parquet(parquet_path).assign(**run_info))
        pd.concat(grouped_frames, ignore_index=True).to_parquet(output.grouped, index=False)
        pd.concat(detailed_frames, ignore_index=True).to_parquet(output.detailed, index=False)
