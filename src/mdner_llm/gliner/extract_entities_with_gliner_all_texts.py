"""Extract entities with GLiNER and GLiNER2 models, one output JSON per text.

Model cards: https://huggingface.co/urchade/gliner_base
             https://huggingface.co/fastino/gliner2-base-v1
Code and docs: https://github.com/urchade/GLiNER
               https://github.com/fastino-ai/GLiNER2
Papers: https://arxiv.org/abs/2311.08526 (GLiNER)
        https://arxiv.org/abs/2507.18546 (GLiNER2)
"""

import itertools
import json
import operator
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import click
import loguru
import torch
from dotenv import load_dotenv
from gliner import GLiNER
from gliner2 import AutoExtractor
from gliner2.processor import WhitespaceTokenSplitter

from mdner_llm.annotations.categories import CATEGORIES, SHORT_LABELS
from mdner_llm.common import ensure_dir, has_annotation, sanitize_filename
from mdner_llm.llm.extract_entities_with_llm import (
    save_formated_response_with_metadata_to_json,
)
from mdner_llm.logger import create_logger
from mdner_llm.models.entities import ListOfEntities


def load_model(
    model_path: str | Path,
    device: str,
    logger: "loguru.Logger" = loguru.logger,
):
    """Load a GLiNER2 or GLiNER checkpoint.

    Returns
    -------
        Loaded model instance.

    Raises
    ------
    OSError
        If the model fails to load from the specified path.
    ValueError
        If the model configuration is invalid.
    """
    try:
        # Try GLiNER2/2.5 first.
        model = AutoExtractor.from_pretrained(str(model_path), map_location=device)
    except (OSError, ValueError) as gliner2_error:
        try:
            # Fall back to GLiNER v1.
            # GLiNER v1 loads on CPU by default: move it to the device.
            model = GLiNER.from_pretrained(str(model_path), map_location=device)
            model.to(device)
        except (OSError, ValueError) as gliner_error:
            logger.error(f"Model loading failed: {gliner_error}")
            raise gliner2_error from gliner_error
    logger.success(f"Model loaded from {model_path}.")
    return model


def find_json_paths(texts_path: Path) -> list[Path]:
    """Find the JSON files to annotate.

    Example:
        "data/groundtruth" (directory) -> all its JSON files, sorted by name
        "fold_1/data/test_metadata.txt" (file) -> the JSON paths it lists,
        one per line, before an optional tab and URL

    Returns
    -------
        Paths of the JSON files.
    """
    if texts_path.is_dir():
        return sorted(texts_path.glob("*.json"))
    lines = texts_path.read_text(encoding="utf-8").splitlines()
    return [Path(line.split("\t")[0]) for line in lines if line.strip()]


def load_texts(
    json_paths: list[Path], logger: "loguru.Logger" = loguru.logger
) -> tuple[list[str], list[ListOfEntities], list[Path], list[str]]:
    """Load the text, ground truth and URL of JSON files.

    Each file has the keys "raw_text", "entities" (may be empty) and "url".

    Returns
    -------
        Texts, ground truths, JSON paths and URLs of the readable files,
        in four lists of the same order.
    """
    logger.info(f"Loading {len(json_paths)} JSON files.")
    texts, groundtruths, loaded_json_paths, urls = [], [], [], []
    for json_path in json_paths:
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            # Keep only the category and text of each annotated entity.
            entities = []
            for entity in data.get("entities", []):
                # Skip malformed annotations.
                if "category" not in entity or "text" not in entity:
                    continue
                entities.append(
                    {"category": entity["category"], "text": entity["text"]}
                )
            groundtruth = ListOfEntities.model_validate({"entities": entities})
        except (json.JSONDecodeError, OSError, ValueError) as exc:
            logger.error(f"Failed to load {json_path.name}: {exc}")
            continue
        texts.append(data.get("raw_text", ""))
        groundtruths.append(groundtruth)
        loaded_json_paths.append(json_path)
        urls.append(data.get("url", ""))
    return texts, groundtruths, loaded_json_paths, urls


def split_text_into_chunks(text: str, max_tokens: int, words_splitter) -> list[str]:
    """Split a text into chunks of at most `max_tokens` GLiNER tokens.

    Tokens are counted with the model words splitter
    (`model.data_processor.words_splitter`), where words and punctuation marks
    count separately: "at 300 K." -> at / 300 / K / . -> 4 tokens.

    Example with max_tokens=4:
        "GROMACS was used with CHARMM36m at 300 K."
        -> ["GROMACS was used with", "CHARMM36m at 300 K", "."]

    Returns
    -------
        List of text chunks, in reading order.
    """
    words = list(words_splitter(text))
    chunks = []
    # Group the words max_tokens by max_tokens.
    for chunk_words in itertools.batched(words, max_tokens, strict=False):
        # Cut the original text from the first word to the last one.
        _, start, _ = chunk_words[0]
        _, _, end = chunk_words[-1]
        chunks.append(text[start:end])
    return chunks


def merge_adjacent_entities(entities: list[dict], text: str) -> list[dict]:
    """Merge consecutive entities of the same label separated by at most a space.

    NuNER Zero predicts word by word, so its authors give a `merge_entities`
    function on the model card, adapted here (same merge rule):
    https://huggingface.co/numind/NuNER_Zero
    Example: "protein" (0, 7) + "kinase" (8, 14), both MOL
    -> "protein kinase" (0, 14).
    Differences with the original: entities are first sorted by position,
    and the merged entity keeps the lowest score of its parts (the original
    keeps the score of the first part).

    Returns
    -------
        Entities with "label", "text", "start", "end" and "score" keys.
    """
    merged = []
    # Sort by start position: only entities next to each other in the text
    # can be merged (the original assumes they already come in this order).
    for entity in sorted(entities, key=operator.itemgetter("start")):
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous["label"] == entity["label"]
            and entity["start"] - previous["end"] in (0, 1)
        ):
            # Extend the previous entity up to the end of this one.
            previous["end"] = entity["end"]
            previous["text"] = text[previous["start"] : previous["end"]]
            # Keep the lowest score of the parts (the original keeps the first
            # one): the merged entity is only as confident as its weakest word.
            previous["score"] = min(previous["score"], entity["score"])
        else:
            merged.append(dict(entity))
    return merged


def predict_entities_with_gliner_v1(
    model, text: str, labels: dict[str, str], threshold: float, *, merge_adjacent: bool
) -> list[dict]:
    """Predict entities with a GLiNER v1 model, chunk by chunk.

    GLiNER v1 truncates texts longer than its window (`config.max_len`), so
    texts are split into chunks of this size. A {category: description}
    mapping prompts with the descriptions and returns the category names.

    Returns
    -------
        Entities with "category", "text" and "score" keys.
    """
    chunks = split_text_into_chunks(
        text, model.config.max_len, model.data_processor.words_splitter
    )
    entities = []
    for chunk in chunks:
        chunk_entities = model.predict_entities(chunk, labels, threshold=threshold)
        # Word-level models (like NuNER Zero) need adjacent words merged back.
        if merge_adjacent:
            chunk_entities = merge_adjacent_entities(chunk_entities, chunk)
        entities += [
            {
                "category": entity["label"],
                "text": entity["text"],
                "score": entity["score"],
            }
            for entity in chunk_entities
        ]
    return entities


def predict_entities(
    model,
    text: str,
    labels: dict[str, str],
    threshold: float,
    *,
    merge_adjacent: bool = False,
) -> list[dict]:
    """Predict the entities of a whole text, with the API of the model.

    Example: [{"category": "MOL", "text": "water", "score": 0.93}]

    Returns
    -------
        Entities with "category", "text" and "score" keys.
    """
    # GLiNER v1: our own chunks, sized to the model window.
    if not hasattr(model, "extract_entities_long"):
        return predict_entities_with_gliner_v1(
            model, text, labels, threshold, merge_adjacent=merge_adjacent
        )
    # GLiNER2/2.5: overlapping windows, merged by the library.
    # Output: {"entities": {"MOL": [{"text": "water", "confidence": 0.93}]}}
    predictions = model.extract_entities_long(
        text, labels, include_confidence=True, threshold=threshold
    )
    entities = []
    for category, category_entities in predictions.get("entities", {}).items():
        for entity in category_entities:
            prediction = {
                "category": category,
                "text": entity["text"],
                "score": entity["confidence"],
            }
            entities.append(prediction)
    return entities


def extract_entities_with_gliner(
    model,
    model_name: str,
    text: str,
    groundtruth: ListOfEntities,
    text_path: Path,
    url: str,
    labels: dict[str, str],
    output_dir: Path,
    threshold: float,
    *,
    merge_adjacent: bool = False,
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
    entities = predict_entities(
        model, text, labels, threshold, merge_adjacent=merge_adjacent
    )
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


def extract_entities_with_gliner_all_texts(
    texts: list[str],
    groundtruths: list[ListOfEntities],
    json_paths: list[Path],
    urls: list[str],
    model_path: str,
    output_dir: Path,
    device: str,
    model_name: str | None,
    threshold: float,
    labels: dict[str, str],
    *,
    merge_adjacent: bool,
    logger: "loguru.Logger" = loguru.logger,
) -> None:
    """Load the model, then extract the entities of every text."""
    model = load_model(model_path, device=device, logger=logger)
    # A local checkpoint path can be replaced by an explicit model name.
    model_name = model_name or model_path
    start = time.perf_counter()
    for index, (text, groundtruth, text_path, url) in enumerate(
        zip(texts, groundtruths, json_paths, urls, strict=True), start=1
    ):
        try:
            extract_entities_with_gliner(
                model,
                model_name,
                text,
                groundtruth,
                text_path,
                url,
                labels,
                output_dir,
                threshold,
                merge_adjacent=merge_adjacent,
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
    type=click.Path(),
    required=True,
    help="GLiNER or GLiNER2 checkpoint (Hugging Face id or local path).",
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
    default="cuda" if torch.cuda.is_available() else "cpu",
    help="Device to run inference on.",
)
@click.option(
    "--model-name-id",
    "model_name",
    type=str,
    default=None,
    help="Model name saved in the outputs (default: the model path).",
)
@click.option(
    "--threshold",
    type=click.FloatRange(0.0, 1.0),
    default=0.5,
    help="Minimum confidence score to keep a predicted entity.",
)
@click.option(
    "--short-labels",
    is_flag=True,
    help="Prompt with short entity type names instead of descriptions.",
)
@click.option(
    "--merge-adjacent",
    is_flag=True,
    help="Merge adjacent entities of the same label (word-level models).",
)
@click.option(
    "--skip-existing",
    is_flag=True,
    help="Skip texts that already have an output JSON in the output directory.",
)
def run_main_from_cli(
    model_path: str,
    output_dir: Path,
    texts_path: Path,
    device: str,
    model_name: str | None,
    threshold: float,
    *,
    short_labels: bool,
    merge_adjacent: bool,
    skip_existing: bool,
) -> None:
    """Extract entities from all JSON texts of a directory or of a list."""
    # Load .env (e.g. HF_TOKEN for authenticated Hugging Face downloads).
    load_dotenv()
    logger = create_logger(level="INFO")
    # Load the texts to annotate with their ground truths, JSON paths and URLs.
    json_paths = find_json_paths(texts_path)
    if skip_existing:
        # Resume after an interruption: texts already annotated are skipped.
        remaining = [
            path for path in json_paths if not has_annotation(output_dir, path)
        ]
        logger.info(f"Skipping {len(json_paths) - len(remaining)} annotated texts.")
        json_paths = remaining
    texts, groundtruths, json_paths, urls = load_texts(json_paths, logger=logger)
    # Short names for models trained on short labels, else full descriptions.
    labels = SHORT_LABELS if short_labels else CATEGORIES
    # Extract the entities of every text and save one JSON per text.
    extract_entities_with_gliner_all_texts(
        texts,
        groundtruths,
        json_paths,
        urls,
        str(model_path),
        output_dir,
        device,
        model_name,
        threshold,
        labels,
        merge_adjacent=merge_adjacent,
        logger=logger,
    )


if __name__ == "__main__":
    run_main_from_cli()
