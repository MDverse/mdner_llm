# Snakefile for the LLM benchmark.
#
# Scenarios (configured in workflow/configs/llm_models.yaml):
#   1. benchmark_strategies: a few models x 4 prompting strategies (with and without instructor/guidelines).
#   2. benchmark_models: many models with the best strategy (with instructor with guidelines).
#   3. determinism: extra runs of some models to measure the variability of their outputs.
#   4. consensus: vote of small models, using their scenario 2 runs.
#
# Every scenario follows the same steps:
# Extraction -> (Consensus vote) -> Hallucination check -> Evaluation -> Benchmark tables.
from pathlib import Path

from mdner_llm.common import has_annotation, sanitize_filename
from mdner_llm.core.build_benchmark_tables import build_benchmark_tables


# ==============================================================================
# CONFIGURATION
# ==============================================================================
configfile: "workflow/configs/llm_models.yaml"
# Texts to extract entities from (one JSON file per text).
TEXT_FILES = sorted(str(path) for path in Path(config["texts_path"]).glob("*.json"))
# Strategy used by scenarios 2, 3 and 4.
BEST_STRATEGY = "with_instructor_with_guidelines"
INFERENCES_DIR = "results/llm/inferences"
EVAL_DIR = "results/llm/evaluation"


def by_safe_name(models) -> dict[str, str]:
    """Map filesystem-safe names to model ids."""
    return {sanitize_filename(model): model for model in models}


# Models used in each scenario.
STRATEGY_MODELS = by_safe_name(config["benchmark_models"])
FULL_EVAL_MODELS = by_safe_name(config["full_eval_models"])
DETERMINISM_MODELS = by_safe_name(config["determinism_models"])
CONSENSUS_GROUPS = config["consensus_groups"]
CONSENSUS_MODELS = by_safe_name(
    model for models in CONSENSUS_GROUPS.values() for model in models
)
ALL_MODELS = {**STRATEGY_MODELS, **FULL_EVAL_MODELS, **CONSENSUS_MODELS, **DETERMINISM_MODELS}


# ==============================================================================
# EVALUATIONS TO RUN
# ==============================================================================
EVALUATIONS = [
    # 1. Prompting strategies.
    # Evaluate all strategies with a few models (with and without instructor/guidelines).
    *expand(
        "benchmark_strategies/{strategy}/{model}",
        strategy=config["benchmark_strategies"], model=STRATEGY_MODELS,
    ),
    # 2. Models with the best strategy.
    # Evaluate all models with the best strategy (with instructor with guidelines).
    *expand(f"benchmark_models/{BEST_STRATEGY}/{{model}}", model=FULL_EVAL_MODELS),
    # 3. Determinism: extra runs (run 1 is the scenario 2 run).
    # Evaluate the same models multiple times to assess determinism.
    # The first run is the scenario 2 run, so we only need to evaluate runs 2..N.
    *expand(
        f"determinism/{BEST_STRATEGY}_run{{nb}}/{{model}}",
        nb=range(2, config["determinism_nb_runs"] + 1), model=DETERMINISM_MODELS,
    ),
    # 4. Consensus of small models.
    # Evaluate the consensus of small models, for each group and threshold.
    *expand(
        "consensus/{group}/temp_1/th_{threshold}",
        group=CONSENSUS_GROUPS, threshold=config["consensus_thresholds"],
    ),
]


rule run_benchmark_llm:
    input:
        f"{EVAL_DIR}/benchmark_strategies.csv",
        f"{EVAL_DIR}/benchmark_models.csv",
        f"{EVAL_DIR}/all_per_text_and_category_confusion_metrics.parquet",
        f"{EVAL_DIR}/benchmark_models.html",


# ==============================================================================
# 1. EXTRACTION (LLM API)
# ==============================================================================

def extraction_settings(wildcards) -> dict[str, str]:
    """Return the framework and guidelines of a strategy, without its "_run{N}" suffix."""
    return config["benchmark_strategies"][re.sub(r"_run\d+$", "", wildcards.strategy)]


rule extract_entities:
    input:
        texts=ancient(TEXT_FILES),
        prompt=config["prompt_path"],
        examples=config["examples_path"],
    output:
        done=touch(f"{INFERENCES_DIR}/raw/{{strategy}}/{{model}}/.done"),
    params:
        out_dir=f"{INFERENCES_DIR}/raw/{{strategy}}/{{model}}",
        settings=extraction_settings,
    resources:
        api_calls=1,
    run:
        model_name = ALL_MODELS[wildcards.model]
        # Texts already extracted are skipped (resume after an interruption).
        shell(
            """
            uv run extract-entities-with-llm-all-texts \
                --texts-path {config[texts_path]} \
                --model "{model_name}" \
                --prompt-path {input.prompt} \
                --guidelines-path {params.settings[guidelines]} \
                --examples-path {input.examples} \
                --framework {params.settings[framework]} \
                --temperature 1 \
                --output-dir {params.out_dir} \
                --skip-existing
            """
        )
        # The script logs some errors and continues: check that no text is missing.
        missing = [text for text in input.texts if not has_annotation(Path(params.out_dir), Path(text))]
        if missing:
            raise RuntimeError(f"{len(missing)} texts missing in {params.out_dir}: {missing}")


# ==============================================================================
# 2. CONSENSUS VOTE
# ==============================================================================

def consensus_done_files(wildcards) -> list[str]:
    """Return the .done file of each model of a consensus group."""
    models = by_safe_name(CONSENSUS_GROUPS[wildcards.group])
    return expand(f"{INFERENCES_DIR}/raw/{BEST_STRATEGY}/{{model}}/.done", model=models)


rule aggregate_consensus:
    input:
        done_files=consensus_done_files,
    output:
        done=touch(f"{INFERENCES_DIR}/consensus_aggregated/{{group}}/temp_1/th_{{threshold}}/.done"),
    params:
        out_dir=f"{INFERENCES_DIR}/consensus_aggregated/{{group}}/temp_1/th_{{threshold}}",
        staging_dir="results/llm/inferences_consensus_staging/{group}_th_{threshold}",
    shell:
        """
        rm -rf {params.staging_dir} {params.out_dir}
        mkdir -p {params.staging_dir} {params.out_dir}
        # Copy all inferences in one folder (file names contain the model name).
        for done_file in {input.done_files}; do
            cp "$(dirname "$done_file")"/*.json {params.staging_dir}
        done
        uv run aggregate-consensus-entities \
            --inferences-dir {params.staging_dir} \
            --threshold {wildcards.threshold} \
            --output-dir {params.out_dir}
        rm -rf {params.staging_dir}
        """


# ==============================================================================
# 3. HALLUCINATION CHECK (no normalization, no API calls)
# ==============================================================================

def inferences_done_file(wildcards) -> str:
    """Return the .done file of the inferences of a run."""
    scenario, path = wildcards.run.split("/", maxsplit=1)
    source = "consensus_aggregated" if scenario == "consensus" else "raw"
    return f"{INFERENCES_DIR}/{source}/{path}/.done"


rule check_hallucinations:
    input:
        done=inferences_done_file,
    output:
        out_dir=directory("results/llm/inferences_normalized/{run}"),
    shell:
        """
        uv run normalize-extracted-entities \
            --inferences-path $(dirname {input.done}) \
            --output-dir {output.out_dir} \
            --hallucination-only
        """


# ==============================================================================
# 4. EVALUATION
# ==============================================================================

rule evaluate_entities:
    input:
        inferences_dir="results/llm/inferences_normalized/{run}",
    output:
        eval_csv=f"{EVAL_DIR}/{{run}}/grouped_evaluation_metrics.csv",
        eval_parquet=f"{EVAL_DIR}/{{run}}/per_text_and_category_confusion_metrics.parquet",
        done=touch(f"{EVAL_DIR}/{{run}}/.done"),
    params:
        results_dir=f"{EVAL_DIR}/{{run}}",
    shell:
        """
        uv run evaluate-entities-extraction \
            --inferences-dir {input.inferences_dir} \
            --results-dir {params.results_dir}
        """


# ==============================================================================
# 5. BENCHMARK TABLES (read by the notebook, once every evaluation is done)
# ==============================================================================

rule build_benchmark_tables:
    input:
        expand(f"{EVAL_DIR}/{{run}}/.done", run=EVALUATIONS),
    output:
        strategies_csv=f"{EVAL_DIR}/benchmark_strategies.csv",
        models_csv=f"{EVAL_DIR}/benchmark_models.csv",
        details_parquet=f"{EVAL_DIR}/all_per_text_and_category_confusion_metrics.parquet",
    run:
        build_benchmark_tables(Path(EVAL_DIR))


# Export the table of the models as an HTML page, zipped with the
# date (benchmark_models_<YYYY-MM-DD>.zip).
rule export_benchmark_table:
    input:
        benchmark_path=f"{EVAL_DIR}/benchmark_models.csv",
        metadata="data/models_metadata.json",
    output:
        f"{EVAL_DIR}/benchmark_models.html",
    params:
        out_dir=EVAL_DIR,
        # Time and cost extrapolated to the 5000 MDverse texts.
        target_nb_texts=5000,
    shell:
        """
        uv run export-benchmark-table \
            --models-csv {input.models_csv} \
            --metadata-path {input.metadata} \
            --target-nb-texts {params.target_nb_texts} \
            --output-dir {params.out_dir}
        """
