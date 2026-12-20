import json
import time
from itertools import product
from pathlib import Path

import pandas as pd

from mdner_llm.common import has_annotation, sanitize_filename
from mdner_llm.visualization.annotations import export_annotations_to_html

# Load config from YAML file.
configfile: "workflow/configs/mdverse_annotation.yaml"
MDVERSE_DIR = Path(config["mdverse_dir"])
GLINER_SETTINGS = config["gliner_settings"]
LLM_SETTINGS = config["llm_settings"]
# Load the GLiNER and LLM models, mapping sanitized names
# to their paths (to run locally) or model names (for API calls).
GLINER_MODELS = {
    sanitize_filename(model["name"]): model["path"]
    for model in GLINER_SETTINGS["models"]
}
LLM_MODELS = {
    sanitize_filename(model["model_name"]): model["model_name"]
    for model in LLM_SETTINGS["models"]
}
# One run per output directory: results/mdverse/inferences/<run>/.
# Run names are "<engine>/<sanitized_model_name>_<device>", e.g.:
#   - "gliner/gliner-biomed-large-v1.0-finetuned_cuda"
#   - "gliner/gliner-biomed-large-v1.0-finetuned_cpu"
#   - "llm/qwen_qwen4-35b-a3b_api" (the "/" of the model name becomes "_")
MDVERSE_RUNS = []
if "gliner" in config["engines"]:
    # Every GLiNER model on every device: 3 models x ["cpu", "cuda"] = 6 runs.
    for model_name, device in product(GLINER_MODELS, GLINER_SETTINGS["devices"]):
        MDVERSE_RUNS.append(f"gliner/{model_name}_{device}")
if "llm" in config["engines"]:
    for model_name in LLM_MODELS:
        MDVERSE_RUNS.append(f"llm/{model_name}_api")


def write_annotation_log(log_path, title_lines, out_dir, elapsed_time) -> None:
    """Write the annotation log, then fail if some texts have no output JSON.

    Failing leaves no .done file, so the next run only annotates the
    missing texts (--skip-existing).
    """
    out_dir = Path(out_dir)
    texts = sorted(MDVERSE_DIR.glob("*.json"))
    annotated = [text for text in texts if has_annotation(out_dir, text)]
    missing = len(texts) - len(annotated)
    hours, rest = divmod(int(elapsed_time), 3600)
    lines = [
        *title_lines,
        f"Texts annotated: {len(annotated)}/{len(texts)} ({missing} missing)",
        f"  - Zenodo: {sum(text.name.startswith('zenodo_') for text in annotated)}",
        f"  - Figshare: {sum(text.name.startswith('figshare_') for text in annotated)}",
        # Time of this run only: texts annotated by a previous run are skipped.
        f"Elapsed Time (this run): {elapsed_time:.2f} seconds "
        f"({hours}h{rest // 60}m{rest % 60:02d}s)",
    ]
    Path(log_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if missing:
        raise RuntimeError(
            f"{missing} texts have no output in {out_dir}, see {log_path}. "
            "Rerun to annotate only the missing texts."
        )


rule run_mdverse_annotation:
    input:
        expand("results/mdverse/inferences/{run}/annotations.html", run=MDVERSE_RUNS),
        expand("results/mdverse/inferences_normalized/{run}/.done", run=MDVERSE_RUNS),


# Write one JSON per Zenodo and Figshare dataset: title and description.
rule extract_dataset_descriptions_in_json_from_parquets:
    input:
        zenodo=config["raw_datasets"]["zenodo"],
        figshare=config["raw_datasets"]["figshare"],
    output:
        done=touch(f"{MDVERSE_DIR}/.done"),
    run:
        # Load parquet files and concatenate them into a single DataFrame.
        datasets = pd.concat(
            [pd.read_parquet(input.zenodo), pd.read_parquet(input.figshare)],
            ignore_index=True,
        )
        # For each dataset, write a JSON file with the title and description.
        for _, row in datasets.iterrows():
            repository = str(row["dataset_repository_name"]).strip().lower()
            dataset_id = str(row["dataset_id_in_repository"]).strip()
            title = row["title"] or ""
            description = row["description"] or ""
            entry = {
                "raw_text": f"{title}\n{description}".strip(),
                "entities": [],
                "url": row["dataset_url_in_repository"],
            }
            json_path = MDVERSE_DIR / f"{repository}_{dataset_id}.json"
            json_text = json.dumps(entry, ensure_ascii=False, indent=2)
            json_path.write_text(json_text, encoding="utf-8")


rule annotate_mdverse_with_gliner:
    input:
        f"{MDVERSE_DIR}/.done",
    output:
        done=touch("results/mdverse/inferences/gliner/{model_name}_{device}/.done"),
    log:
        annotation="logs/snakemake/mdverse/gliner/{model_name}_{device}.log",
    params:
        model_path=lambda wildcards: GLINER_MODELS[wildcards.model_name],
        out_dir="results/mdverse/inferences/gliner/{model_name}_{device}",
        # On CPU runs, hide the GPU from the model.
        hide_gpu=lambda wildcards: (
            "CUDA_VISIBLE_DEVICES=" if wildcards.device == "cpu" else ""
        ),
    resources:
        gpu=1,
    run:
        start_time = time.perf_counter()
        # Run GLiNER on the MDVerse texts, skipping existing outputs.
        shell(
            """
            {params.hide_gpu}
            uv run extract-entities-with-gliner-all-texts \
                --texts-path {MDVERSE_DIR} \
                --model-path {params.model_path} \
                --device {wildcards.device} \
                --output-dir {params.out_dir} \
                --skip-existing
            """
        )
        # Log the number of texts annotated and the elapsed time,
        # then fail if some texts have no output JSON.
        write_annotation_log(
            log_path=log.annotation,
            title_lines=[
                "=== GLiNER Annotation Log ===",
                f"Model: {params.model_path} ({wildcards.model_name})",
                f"Device: {wildcards.device.upper()}",
            ],
            out_dir=params.out_dir,
            elapsed_time=time.perf_counter() - start_time,
        )


rule annotate_mdverse_with_llm:
    # Rerun on failure (API errors): --skip-existing resumes the missing texts.
    retries: 3
    input:
        f"{MDVERSE_DIR}/.done",
        # Prompt, guidelines and examples.
        prompt=LLM_SETTINGS["prompt_path"],
        guidelines=LLM_SETTINGS["guidelines_path"],
        examples=LLM_SETTINGS["examples_path"],
    output:
        done=touch("results/mdverse/inferences/llm/{model_name}_api/.done"),
    log:
        annotation="logs/snakemake/mdverse/llm/{model_name}_api.log",
    params:
        model=lambda wildcards: LLM_MODELS[wildcards.model_name],
        framework=LLM_SETTINGS["framework"],
        temperature=LLM_SETTINGS["temperature"],
        out_dir="results/mdverse/inferences/llm/{model_name}_api",
    resources:
        api_calls=1,
    run:
        start_time = time.perf_counter()
        # Run LLM on the MDVerse texts, skipping existing outputs.
        shell(
            """
            uv run extract-entities-with-llm-all-texts \
                --texts-path {MDVERSE_DIR} \
                --model {params.model} \
                --framework {params.framework} \
                --temperature {params.temperature} \
                --prompt-path {input.prompt} \
                --guidelines-path {input.guidelines} \
                --examples-path {input.examples} \
                --output-dir {params.out_dir} \
                --skip-existing
            """
        )
        # Log the number of texts annotated and the elapsed time,
        # then fail if some texts have no output JSON.
        write_annotation_log(
            log_path=log.annotation,
            title_lines=[
                "=== LLM Annotation Log ===",
                f"Model: {params.model} ({wildcards.model_name})",
                "Device/Interface: OpenRouter API",
                f"Framework: {params.framework}",
                f"Temperature: {params.temperature}",
            ],
            out_dir=params.out_dir,
            elapsed_time=time.perf_counter() - start_time,
        )


# Last step of each run: one HTML page with all its texts and highlighted entities.
rule render_mdverse_annotations_html:
    input:
        done="results/mdverse/inferences/{run}/.done",
    output:
        html="results/mdverse/inferences/{run}/annotations.html",
    run:
        export_annotations_to_html(
            annotation_dir=f"results/mdverse/inferences/{wildcards.run}",
            output_html_path=output.html,
        )


# Normalize the entities of one run (hallucination check, plus full
# normalization if is_normalized is true).
rule normalize_mdverse:
    input:
        done="results/mdverse/inferences/{run}/.done",
        ffm_db=config["ffm_db_path"],
        softname_db=config["softname_db_path"],
        mol_db=config["mol_db_path"],
    output:
        done=touch("results/mdverse/inferences_normalized/{run}/.done"),
    params:
        inferences_dir="results/mdverse/inferences/{run}",
        out_dir="results/mdverse/inferences_normalized/{run}",
        norm_model=config["mdverse_normalization_model"],
        mol_model=config["mdverse_molecule_model"],
        hallu_flag="" if config["is_normalized"] else "--hallucination-only",
    resources:
        # Full normalization calls the LLM API for STIME, and Jev for MOL.
        api_calls=1 if config["is_normalized"] else 0,
    shell:
        """
        uv run normalize-extracted-entities \
            --inferences-path {params.inferences_dir} \
            --ffm-db-path {input.ffm_db} \
            --softname-db-path {input.softname_db} \
            --stime-model-name "{params.norm_model}" \
            --mol-db-path {input.mol_db} \
            --mol-model-name "{params.mol_model}" \
            --output-dir {params.out_dir} {params.hallu_flag}
        """
