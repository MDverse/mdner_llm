"""Report inference progress for LLM, GLiNER, and MDverse workflows."""

from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import click
import pandas as pd
import yaml
from loguru import logger

from mdner_llm.common import sanitize_filename
from mdner_llm.logger import create_logger

# Table columns: (header, width, alignment).
COLUMNS = (
    ("Engine", 6, "<"),
    ("Scenario", 32, "<"),
    ("Model", 35, "<"),
    ("Done", 15, ">"),
    ("Progress", 8, ">"),
    ("Status", 16, "<"),
)
SEPARATOR = " | "
TABLE_WIDTH = sum(width for _, width, _ in COLUMNS) + len(SEPARATOR) * (
    len(COLUMNS) - 1
)
BASELINE_SCENARIO = "with_instructor_with_guidelines"


def load_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML file and validate its top-level mapping.

    Returns
    -------
    dict[str, Any]
        Loaded configuration.
    """
    try:
        with config_path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream) or {}
    except (OSError, yaml.YAMLError) as error:
        logger.error(f"Cannot load {config_path}: {error}")
        return {}
    if not isinstance(config, dict):
        logger.error(f"Expected a YAML mapping in {config_path}.")
        return {}
    return config


def count_json_files(directory: Path) -> int:
    """Count JSON files inside a directory and its subdirectories.

    Returns
    -------
    int
        Number of JSON files.
    """
    return sum(1 for _ in directory.rglob("*.json")) if directory.is_dir() else 0


def get_target_count(config: Mapping[str, Any]) -> int:
    """Determine the expected sample count from a workflow configuration.

    Returns
    -------
    int
        Expected sample count.
    """
    texts_path = config.get("texts_path")
    available = count_json_files(Path(str(texts_path))) if texts_path else 0
    max_samples = int(config.get("max_samples") or 0)
    if max_samples <= 0:
        return available
    return min(max_samples, available) if available else max_samples


def compute_progress(completed: int, target: int) -> tuple[int, str]:
    """Compute completion percentage and status.

    Returns
    -------
    tuple[int, str]
        Completion percentage and status label.
    """
    percentage = round(min(completed / target * 100, 100)) if target > 0 else 0
    if 0 < target <= completed:
        return percentage, "✅ Completed"
    return percentage, "⏳ In progress" if completed else "❌ Not started"


def get_consensus_models(config: Mapping[str, Any]) -> list[str]:
    """Return unique consensus models in configuration order.

    Returns
    -------
    list[str]
        Ordered model identifiers.
    """
    groups = config.get("consensus_groups", {})
    if groups:
        return list(dict.fromkeys(m for models in groups.values() for m in models))
    return list(config.get("consensus_models", []))


def short_name(model: Any) -> str:
    """Strip the provider prefix from a model identifier.

    Returns
    -------
    str
        Model name without provider.
    """
    return str(model).rsplit("/", maxsplit=1)[-1]


def log_row(log: Any, *cells: str) -> None:
    """Log one table row aligned on the configured columns."""
    log.info(
        SEPARATOR.join(
            f"{cell:{align}{width}}"
            for cell, (_, width, align) in zip(cells, COLUMNS, strict=True)
        )
    )


def log_separator(log: Any) -> None:
    """Log a horizontal table separator."""
    log.info("-" * TABLE_WIDTH)


def log_progress(
    log: Any, engine: str, scenario: str, model: str, directory: Path, target: int
) -> None:
    """Log progress for one model configuration."""
    completed = count_json_files(directory)
    percentage, status = compute_progress(completed, target)
    log_row(
        log,
        engine,
        scenario,
        model,
        f"{completed:,} / {target:,}",
        f"{percentage}%",
        status,
    )


def report_llm(log: Any, config: Mapping[str, Any]) -> None:
    """Report LLM strategy, benchmark, determinism, and consensus progress."""
    output_dir = Path(config.get("output_dir_base", "results/llm"))
    raw_root = output_dir / "inferences" / "raw"
    baseline_root = raw_root / BASELINE_SCENARIO
    target = get_target_count(config)

    def row(scenario: str, model: str, directory: Path) -> None:
        log_progress(log, "LLM", scenario, short_name(model), directory, target)

    # Every configured strategy against every benchmark model.
    for strategy in config.get("benchmark_strategies", {}):
        for model in config.get("benchmark_models", []):
            directory = raw_root / str(strategy) / sanitize_filename(model)
            row(str(strategy), model, directory)
    log_separator(log)
    # Full evaluation models use the instructor-guidelines output directory.
    for model in config.get("full_eval_models", []):
        row(BASELINE_SCENARIO, model, baseline_root / sanitize_filename(model))
    log_separator(log)
    # Determinism: run 1 is the full evaluation run above,
    # extra runs are stored in "<baseline>_run{N}" folders.
    nb_runs = int(config.get("determinism_nb_runs", 3))
    for model in config.get("determinism_models", []):
        for run in range(2, nb_runs + 1):
            directory = raw_root / f"{BASELINE_SCENARIO}_run{run}"
            row(f"determinism/run_{run}", model, directory / sanitize_filename(model))
    log_separator(log)
    # Temperature-one consensus reuses baseline outputs,
    # other temperatures have separate folders.
    consensus_root = output_dir / "inferences" / "consensus_raw"
    for temperature in config.get("consensus_temperatures", [1.0]):
        root = (
            baseline_root
            if Decimal(str(temperature)) == 1
            else consensus_root / f"temp_{temperature}"
        )
        for model in get_consensus_models(config):
            row(f"consensus/temp_{temperature}", model, root / sanitize_filename(model))


def report_gliner(log: Any, config: Mapping[str, Any], target: int) -> None:
    """Report zero-shot and fine-tuned GLiNER progress."""
    for scenario, trainable in (("zero-shot", False), ("fine-tuned", True)):
        log_separator(log)
        for model_key, model_config in config.items():
            # Skip invalid configurations and models of the other scenario.
            if not isinstance(model_config, Mapping) or (
                bool(model_config.get("is_trainable", False)) != trainable
            ):
                continue
            log_progress(
                log,
                "GLiNER",
                scenario,
                str(model_config.get("display_name", model_key)),
                Path("results/gliner/inferences") / str(model_key),
                target,
            )


def get_mdverse_target(config: Mapping[str, Any]) -> int:
    """Count MDverse input datasets, from extracted JSONs or raw Parquet files.

    Returns
    -------
    int
        Expected number of annotated datasets.
    """
    target = count_json_files(Path(str(config.get("mdverse_dir", "data/mdverse"))))
    if target:
        return target
    # Extracted JSONs may have been removed: count unique datasets in raw Parquets,
    # as the extraction writes one JSON per (repository, dataset id) pair.
    columns = ["dataset_repository_name", "dataset_id_in_repository"]
    paths = [Path(str(p)) for p in config.get("raw_datasets", {}).values()]
    frames = [pd.read_parquet(p, columns=columns) for p in paths if p.is_file()]
    if not frames:
        return 0
    datasets = pd.concat(frames, ignore_index=True).astype(str)
    datasets = datasets.apply(lambda col: col.str.strip())
    repository = datasets["dataset_repository_name"]
    datasets["dataset_repository_name"] = repository.str.lower()
    return len(datasets.drop_duplicates())


def report_mdverse(log: Any, config: Mapping[str, Any]) -> None:
    """Report MDverse annotation progress for enabled engines, models, and devices."""
    target = get_mdverse_target(config)
    engines = set(config.get("engines", []))
    # GLiNER models across configured devices (CPU / CUDA).
    gliner_cfg = config.get("gliner_settings", {})
    gliner_models = gliner_cfg.get("models", []) if "gliner" in engines else []
    if gliner_models:
        log_separator(log)
    for model_info in gliner_models:
        name = str(model_info.get("name") or model_info.get("path", "unknown"))
        for device in gliner_cfg.get("devices", ["cpu"]):
            device_str = str(device).lower()
            log_progress(
                log,
                "GLiNER",
                f"MDverse annotation ({device_str.upper()})",
                name,
                Path(f"results/mdverse/gliner/{sanitize_filename(name)}_{device_str}"),
                target,
            )
    # LLM models through API.
    llm_cfg = config.get("llm_settings", {})
    llm_models = (llm_cfg.get("models") or []) if "llm" in engines else []
    if llm_models:
        log_separator(log)
    for model_info in llm_models:
        name = str(model_info.get("name") or model_info.get("model_name"))
        log_progress(
            log,
            "LLM",
            "MDverse annotation (API)",
            name,
            Path(f"results/mdverse/llm/{sanitize_filename(name)}_api"),
            target,
        )


@click.command()
@click.option(
    "--llm-config",
    type=click.Path(exists=True, path_type=Path),
    help="Path to the LLM benchmark configuration.",
)
@click.option(
    "--gliner-config",
    type=click.Path(exists=True, path_type=Path),
    help="Path to the GLiNER models configuration.",
)
@click.option(
    "--mdverse-config",
    type=click.Path(exists=True, path_type=Path),
    help="Path to the MDverse annotation configuration.",
)
def main(
    llm_config: Path | None, gliner_config: Path | None, mdverse_config: Path | None
) -> None:
    """Report progress for all inference and annotation workflows."""
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d_%Hh%Mm:%Ss")
    log = create_logger(f"logs/snakemake/check_progress/{timestamp}.log")
    log.info("=" * TABLE_WIDTH)
    log.info("Check Pipeline Progress")
    log.info(timestamp)
    log.info("=" * TABLE_WIDTH)
    log_row(log, *(header for header, _, _ in COLUMNS))
    log_separator(log)
    llm_settings = load_config(llm_config) if llm_config else {}
    if llm_config:
        report_llm(log, llm_settings)
    if gliner_config:
        # The GLiNER config has no sample count: reuse the LLM one, else 160.
        target = get_target_count(llm_settings) if llm_settings else 160
        report_gliner(log, load_config(gliner_config), target)
    if mdverse_config:
        report_mdverse(log, load_config(mdverse_config))
    log.info("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
