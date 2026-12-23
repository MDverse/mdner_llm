"""Extract entities with ReDefiNER, a span model that follows a written rulebook.

Model card: https://huggingface.co/jungroo-ai/redefiner-0.8b
Code and docs: https://github.com/jungroo-ai/redefiner
Paper: https://arxiv.org/abs/2612.14592
"""

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import click
import loguru
from dotenv import load_dotenv
from gliner2.processor import WhitespaceTokenSplitter

# redefiner is not in the project environment, as it needs transformers>=5.19:
# run the script with `uv run --with 'redefiner[gpu]'`
# (see workflow/configs/gliner_models.yaml).
from redefiner import Tagger

from mdner_llm.annotations.categories import CATEGORIES, SHORT_LABELS
from mdner_llm.common import ensure_dir, sanitize_filename
from mdner_llm.gliner.extract_entities_with_gliner_all_texts import (
    find_json_paths,
    load_texts,
)
from mdner_llm.llm.extract_entities_with_llm import (
    save_formated_response_with_metadata_to_json,
)
from mdner_llm.logger import create_logger
from mdner_llm.models.entities import ListOfEntities


def build_rulebook_from_labels(labels: dict[str, str]) -> str:
    """Build the ReDefiNER rulebook: one [TYPE] block per entity type.

    Same layout as the rulebooks of the model card (Quickstart section):
    https://huggingface.co/jungroo-ai/redefiner-0.8b#quickstart

    Example: labels {"MOL": "Molecular compounds, ...", "STEMP": "Thermal ..."}
    ->
        [RULES]
        Extract every entity of the supplied types. Return exact spans from the text.

        [TYPE] MOL
        [DESCRIPTION] Molecular compounds, ...

        [TYPE] STEMP
        [DESCRIPTION] Thermal ...

    Returns
    -------
        The rulebook text.
    """
    # Default instruction line of the model card examples.
    rulebook = (
        "[RULES]\n"
        "Extract every entity of the supplied types. "
        "Return exact spans from the text.\n"
    )
    # One block per type: the type name is the label the model returns.
    for category, description in labels.items():
        rulebook += f"\n[TYPE] {category}\n[DESCRIPTION] {description}\n"
    return rulebook


def predict_entities(
    tagger: Tagger, text: str, rulebook: str, threshold: float
) -> list[dict]:
    """Predict the entities of a text with the rulebook.

    Tagger.extract does all the work (API in the "Quickstart" section of
    https://huggingface.co/jungroo-ai/redefiner-0.8b): it reads long texts in
    overlapping windows of 256 tokens, scores every span of up to 16 tokens,
    and gives each span a type of the rulebook, or none.

    Example: text "Simulations of DPPC with charmm36 in gromacs."
    -> Tagger.extract returns
        [{"start": 15, "end": 19, "text": "DPPC", "label": "MOL", "confidence": 0.41},
         {"start": 25, "end": 33, "text": "charmm36", "label": "FFM", ...}, ...]
    -> this function returns
        [{"category": "MOL", "text": "DPPC", "score": 0.41},
         {"category": "FFM", "text": "charmm36", ...}, ...]

    Returns
    -------
        List of entities with keys "category", "text" and "score".
    """
    # threshold: minimum probability that a span is an entity at all
    # (model default: 0.5, used in all their benchmarks).
    # The confidence of a span is this probability times the probability of
    # its type, so a kept span can have a confidence below the threshold.
    # Details: "Threshold and confidence" in the model card.
    spans = tagger.extract(text, rulebook, threshold=threshold)
    entities = []
    for span in spans:
        # Rename the keys to the format used by every evaluated model.
        prediction = {
            "category": span["label"],
            "text": span["text"],
            "score": span["confidence"],
        }
        entities.append(prediction)
    return entities


def extract_entities_with_redefiner(
    tagger: Tagger,
    rulebook: str,
    model_name: str,
    text: str,
    groundtruth: ListOfEntities,
    text_path: Path,
    url: str,
    output_dir: Path,
    threshold: float,
    logger: "loguru.Logger" = loguru.logger,
) -> None:
    """Extract the entities of one text and save them with metadata as JSON.

    Raises
    ------
        OSError
            If writing the output file fails.
    """
    # Predict and time the extraction.
    start = time.perf_counter()
    entities = predict_entities(tagger, text, rulebook, threshold)
    inference_time = time.perf_counter() - start
    # Validate the entities with the format used by every evaluated model.
    try:
        response = ListOfEntities.model_validate({"entities": entities})
        status = "ok"
    except ValueError as exc:
        logger.error(f"Invalid entities for {text_path.name}: {exc}")
        response = ListOfEntities(entities=[])
        status = "format_error"
    # Count tokens as GLiNER does: "Hello world!" -> hello / world / ! = 3.
    words_splitter = WhitespaceTokenSplitter()
    # Same JSON format as the GLiNER outputs, so the evaluation is unchanged.
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S")
    output_path = output_dir / f"{sanitize_filename(text_path.stem)}_{timestamp}.json"
    save_formated_response_with_metadata_to_json(
        output_path,
        {
            "timestamp": timestamp,
            "input_json_path": str(text_path),
            "text": text,
            "url": url,
            "model_name": model_name,
            "framework_name": "noframework",
            "groundtruth": groundtruth.model_dump(),
            "status": status,
            "formatted_response": response.model_dump(),
            "input_tokens": len(list(words_splitter(text))),
            "output_tokens": len(list(words_splitter(json.dumps(entities)))),
            "inference_time_sec": inference_time,
            "inference_cost_usd": 0.0,
        },
        logger,
    )


def extract_entities_with_redefiner_all_texts(
    texts: list[str],
    groundtruths: list[ListOfEntities],
    json_paths: list[Path],
    urls: list[str],
    model_path: str,
    output_dir: Path,
    device: str,
    threshold: float,
    rulebook: str,
    logger: "loguru.Logger" = loguru.logger,
) -> None:
    """Load the model, then extract the entities of every text."""
    # Load the model on the device (Tagger.from_pretrained, model card).
    tagger = Tagger.from_pretrained(model_path, device=device)
    logger.info(f"ReDefiNER loaded on {tagger.device}.")
    # The first call encodes the rulebook and caches it (same rulebook for
    # all texts): do it now, so it is not counted in the first text.
    tagger.extract("warm up", rulebook)
    start = time.perf_counter()
    for index, (text, groundtruth, text_path, url) in enumerate(
        zip(texts, groundtruths, json_paths, urls, strict=True), start=1
    ):
        try:
            extract_entities_with_redefiner(
                tagger,
                rulebook,
                model_path,
                text,
                groundtruth,
                text_path,
                url,
                output_dir,
                threshold,
                logger=logger,
            )
        except (OSError, ValueError, TypeError) as exc:
            logger.error(f"Error processing {text_path.name}: {exc}")
        logger.info(f"Processed {index}/{len(texts)} texts.")
    elapsed = timedelta(seconds=int(time.perf_counter() - start))
    logger.success(f"Extraction completed in {elapsed}.")


@click.command()
@click.option(
    "--model-path",
    type=str,
    required=True,
    help="ReDefiNER checkpoint, e.g. jungroo-ai/redefiner-0.8b.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    callback=ensure_dir,
    required=True,
    help="Directory to save one output JSON per text.",
)
@click.option(
    "--texts-path",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Directory of JSON files, or file listing JSON paths (one per line).",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda"], case_sensitive=False),
    required=True,
    help="Device to run inference on.",
)
@click.option(
    "--threshold",
    type=click.FloatRange(0.0, 1.0),
    required=True,
    help="Minimum probability that a span is an entity (model default: 0.5).",
)
@click.option(
    "--short-labels",
    is_flag=True,
    help="Describe each type by its short name instead of its full description.",
)
@click.option(
    "--rulebook-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Rulebook file (e.g. docs/redefiner_rulebook.md). "
    "Default: rulebook built from the type names and descriptions only.",
)
def run_main_from_cli(
    model_path: str,
    output_dir: Path,
    texts_path: Path,
    device: str,
    threshold: float,
    rulebook_path: Path | None,
    *,
    short_labels: bool,
) -> None:
    """Extract entities from all JSON texts of a directory or of a list."""
    # Load .env (e.g. HF_TOKEN for authenticated Hugging Face downloads).
    load_dotenv()
    logger = create_logger(level="INFO")
    # Load the texts to annotate with their ground truths, JSON paths and URLs.
    texts, groundtruths, json_paths, urls = load_texts(
        find_json_paths(texts_path), logger=logger
    )
    # Without a rulebook file: rulebook built from the labels (short names for
    # the short labels run, else the category descriptions).
    labels = SHORT_LABELS if short_labels else CATEGORIES
    if rulebook_path is not None:
        rulebook = rulebook_path.read_text(encoding="utf-8")
        logger.info(f"Rulebook read from {rulebook_path}.")
    else:
        rulebook = build_rulebook_from_labels(labels)
    # Extract the entities of every text and save one JSON per text.
    extract_entities_with_redefiner_all_texts(
        texts,
        groundtruths,
        json_paths,
        urls,
        model_path,
        output_dir,
        device,
        threshold,
        rulebook,
        logger=logger,
    )


if __name__ == "__main__":
    run_main_from_cli()
