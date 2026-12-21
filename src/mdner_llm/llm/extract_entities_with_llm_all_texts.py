"""Batch extraction of structured entities from multiple texts using an LLM."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import click
import loguru

from mdner_llm.common import ensure_dir, has_annotation, sanitize_filename
from mdner_llm.llm.extract_entities_with_llm import extract_entities
from mdner_llm.logger import create_logger


def extract_entities_all_texts(
    texts_path: Path,
    prompt_path: Path,
    model: str,
    provider: str | None,
    temperature: float | None,
    guidelines_path: Path,
    examples_path: Path | None,
    framework: str,
    output_dir: Path,
    max_retries: int,
    tag: str = "",
    logger: "create_logger" = loguru.logger,
    *,
    skip_existing: bool = False,
) -> None:
    """Run entity extraction on multiple annotation files."""
    logger.info("Starting batch entity extraction.")
    selected_files = list(texts_path.glob("*.json"))
    if skip_existing:
        # Resume after an interruption: texts already annotated are skipped.
        nb_files = len(selected_files)
        selected_files = [
            path for path in selected_files if not has_annotation(output_dir, path)
        ]
        logger.info(f"Skipping {nb_files - len(selected_files)} annotated texts.")
    total_files = len(selected_files)
    # Process each file and extract entities
    start_time = datetime.now(UTC)
    for idx, file_path in enumerate(selected_files, start=1):
        try:
            extract_entities(
                prompt_path=prompt_path,
                model=model,
                provider=provider,
                tag=tag,
                temperature=temperature,
                text_path=file_path,
                guidelines_path=guidelines_path,
                examples_path=examples_path,
                framework=framework,
                output_dir=output_dir,
                max_retries=max_retries,
                logger=logger,
            )
        except FileNotFoundError as exc:
            logger.error(f"Input file not found ({file_path.name}): {exc}")
        except json.JSONDecodeError as exc:
            logger.error(f"Invalid JSON in {file_path.name}: {exc}")
        except KeyError as exc:
            logger.error(f"Missing required field {exc} in {file_path.name}")
        except ValueError as exc:
            logger.error(
                f"Invalid configuration while processing {file_path.name}: {exc}"
            )
        except RuntimeError as exc:
            logger.error(f"Runtime failure while processing {file_path.name}: {exc}")

        # Log progress
        percent_done = (idx / total_files) * 100
        logger.info(f"Processed {idx}/{total_files} files ({percent_done:.0f}%)")

    elapsed_time = int((datetime.now(UTC) - start_time).total_seconds())
    logger.success(
        f"Batch extraction completed successfully in {timedelta(seconds=elapsed_time)}!"
    )


@click.command()
@click.option(
    "--texts-path",
    required=True,
    type=click.Path(exists=True, dir_okay=True, path_type=Path),
    help="Folder containing annotation JSON files.",
)
@click.option(
    "--model",
    required=True,
    help="LLM model name to use for extraction."
    "Find available models in OpenRouter (https://openrouter.ai/models).",
)
@click.option(
    "--provider",
    default=None,
    type=str,
    help=(
        "Enforce a specific routing provider on OpenRouter (e.g., 'wandb/fp8'). "
        "See available providers at https://openrouter.ai/providers"
    ),
)
@click.option("--tag", default="", type=str, help="Tag to add to the model name.")
@click.option(
    "--temperature",
    default=None,
    type=float,
    help="Sampling temperature to use for the LLM."
    " Higher values lead to creative outputs.",
)
@click.option(
    "--framework",
    default="noframework",
    type=click.Choice(["instructor", "pydanticai", "noframework"]),
    help="Validation framework to apply to model outputs.",
)
@click.option(
    "--prompt-path",
    required=True,
    type=click.Path(path_type=Path, dir_okay=False, exists=True),
    help="Path to the prompt template file to use for the LLM.",
)
@click.option(
    "--guidelines-path",
    required=True,
    type=click.Path(path_type=Path, dir_okay=False, exists=True),
    help="Path to a text file containing annotation guidelines to add to the prompt.",
)
@click.option(
    "--examples-path",
    type=click.Path(path_type=Path, dir_okay=False, exists=True),
    help="Path to a text file containing output format examples to add to the prompt.",
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(exists=False, dir_okay=True, file_okay=False, path_type=Path),
    help="Directory to save output files.",
    callback=ensure_dir,
)
@click.option(
    "--max-retries",
    default=3,
    type=int,
    help="Maximum number of retries in case of API or validation failure.",
)
@click.option(
    "--skip-existing",
    is_flag=True,
    help="Skip texts that already have an output JSON in the output directory.",
)
def run_main_from_cli(
    texts_path: Path,
    model: str,
    provider: str | None,
    tag: str,
    framework: str,
    prompt_path: Path,
    guidelines_path: Path,
    examples_path: Path | None,
    temperature: float | None,
    output_dir: Path,
    max_retries: int,
    *,
    skip_existing: bool,
) -> None:
    """CLI entrypoint."""
    # Initialize logger with a unique log file for this run
    run_id = f"{model}{tag}_{temperature}_{framework}"
    logger = create_logger(
        f"logs/extract_entities_all_texts_{sanitize_filename(run_id)}.log"
    )
    extract_entities_all_texts(
        texts_path=texts_path,
        model=model,
        provider=provider,
        tag=tag,
        framework=framework,
        prompt_path=prompt_path,
        guidelines_path=guidelines_path,
        examples_path=examples_path,
        temperature=temperature,
        output_dir=output_dir,
        max_retries=max_retries,
        logger=logger,
        skip_existing=skip_existing,
    )


if __name__ == "__main__":
    # Run entity extraction on multiple annotation files
    run_main_from_cli()
