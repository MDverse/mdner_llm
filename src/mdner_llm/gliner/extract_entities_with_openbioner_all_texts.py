"""Extract entities with OpenBioNER-v2 through the zshot SMXM linker.

Model card: https://huggingface.co/disi-unibo-nlp/openbioner-base-v2
Code and docs: https://github.com/IBM/zshot
Paper: https://aclanthology.org/2025.findings-naacl.47
"""

import json
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import click
import loguru
import spacy
from dotenv import load_dotenv
from gliner2.processor import WhitespaceTokenSplitter

# zshot is not in the project environment (it needs transformers < 5):
# run with `uv run --with zshot==0.0.11 --with gliner --with 'transformers<5'`.
from zshot import PipelineConfig
from zshot.linker import LinkerSMXM
from zshot.utils.data_models import Entity
from zshot.utils.models.smxm.utils import get_entities_names_descriptions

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


def load_pipeline(model_path: str, labels: dict[str, str], device: str):
    """Load the spaCy + zshot pipeline that tags the given entity types.

    Built as in the zshot documentation (https://ibm.github.io/zshot/) and
    the model card (https://huggingface.co/disi-unibo-nlp/openbioner-base-v2).

    Returns
    -------
        The spaCy pipeline and the max number of text tokens per chunk.
    """
    # One zshot Entity per type: its name is the predicted label, its
    # description is what the model reads.
    # Example: Entity(name="MOL", description="Molecular compounds, ...").
    entities = []
    for category, description in labels.items():
        entities.append(Entity(name=category, description=description))
    # SMXM linker: runs the OpenBioNER model and tags each word of the text.
    linker = LinkerSMXM(model_name=model_path)
    # Empty English spaCy pipeline: it only splits the text into words.
    nlp = spacy.blank("en")
    # Add zshot at the end of the pipeline, with the linker and entity types.
    # After nlp(text), the predictions are in doc._.spans.
    nlp.add_pipe(
        "zshot",
        config=PipelineConfig(linker=linker, entities=entities, device=device),
        last=True,
    )
    # zshot puts the text and one description in the same 512-token input,
    # and cuts the start of the text if it is too long. So the text must fit
    # in: 512 - longest description - 3 special tokens ([CLS] and 2 [SEP]).
    # zshot also adds a "NEG" description (no entity): it is in the list.
    _, descriptions = get_entities_names_descriptions(entities)
    # Size in BERT tokens of the longest description.
    max_description_tokens = max(
        len(linker.tokenizer.tokenize(description)) for description in descriptions
    )
    return nlp, 512 - max_description_tokens - 3


def split_text_into_chunks(text: str, tokenizer, max_tokens: int) -> list[str]:
    """Split a text into chunks of at most `max_tokens` BERT tokens.

    zshot cuts long texts from the left without warning, so the start of
    the text would be lost. Chunks are cut between words.

    Example with max_tokens=4 ("CHARMM36" = 3 tokens: CH / ##AR / ##MM36):
        "CHARMM36 with GROMACS" -> ["CHARMM36 with", "GROMACS"]

    Returns
    -------
        List of text chunks, in reading order.
    """
    chunks = []
    # Words of the current chunk, and their number of BERT tokens.
    chunk_words = []
    n_tokens = 0
    for word in re.finditer(r"\S+", text):
        n_word_tokens = len(tokenizer.tokenize(word.group()))
        # Close the current chunk when the word does not fit in it.
        if chunk_words and n_tokens + n_word_tokens > max_tokens:
            # Cut the original text from the first word to the last one.
            chunks.append(text[chunk_words[0].start() : chunk_words[-1].end()])
            chunk_words = []
            n_tokens = 0
        chunk_words.append(word)
        n_tokens += n_word_tokens
    # Close the last chunk.
    if chunk_words:
        chunks.append(text[chunk_words[0].start() : chunk_words[-1].end()])
    return chunks


def predict_entities(nlp, text: str, max_tokens: int, threshold: float) -> list[dict]:
    """Predict the entities of a text, chunk by chunk.

    Predictions are read from doc._.spans, as in the zshot documentation
    (https://ibm.github.io/zshot/).

    Example: [{"category": "MOL", "text": "TLR4", "score": 0.72}]

    Returns
    -------
        List of entities with keys "category", "text" and "score".
    """
    tokenizer = nlp.get_pipe("zshot").linker.tokenizer
    entities = []
    for chunk in split_text_into_chunks(text, tokenizer, max_tokens):
        # doc._.spans holds the predicted spans, with character offsets.
        for span in nlp(chunk)._.spans:
            # Skip spans below the confidence threshold.
            if span.score < threshold:
                continue
            prediction = {
                "category": span.label,
                "text": chunk[span.start : span.end],
                "score": span.score,
            }
            entities.append(prediction)
    return entities


def extract_entities_with_openbioner(
    nlp,
    max_tokens: int,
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
    entities = predict_entities(nlp, text, max_tokens, threshold)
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


def extract_entities_with_openbioner_all_texts(
    texts: list[str],
    groundtruths: list[ListOfEntities],
    json_paths: list[Path],
    urls: list[str],
    model_path: str,
    output_dir: Path,
    device: str,
    threshold: float,
    labels: dict[str, str],
    logger: "loguru.Logger" = loguru.logger,
) -> None:
    """Load the pipeline, then extract the entities of every text."""
    nlp, max_tokens = load_pipeline(model_path, labels, device)
    # Load the model now, so its loading time is not counted in the first text.
    nlp("warm up")
    start = time.perf_counter()
    for index, (text, groundtruth, text_path, url) in enumerate(
        zip(texts, groundtruths, json_paths, urls, strict=True), start=1
    ):
        try:
            extract_entities_with_openbioner(
                nlp,
                max_tokens,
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
    help="OpenBioNER checkpoint (Hugging Face id or local path).",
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
    type=float,
    required=True,
    help="Minimum confidence score to keep a predicted entity.",
)
@click.option(
    "--short-labels",
    is_flag=True,
    help="Prompt with short entity type names instead of descriptions.",
)
def run_main_from_cli(
    model_path: str,
    output_dir: Path,
    texts_path: Path,
    device: str,
    threshold: float,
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
    # Short entity type names, or full descriptions.
    labels = SHORT_LABELS if short_labels else CATEGORIES
    # Extract the entities of every text and save one JSON per text.
    extract_entities_with_openbioner_all_texts(
        texts,
        groundtruths,
        json_paths,
        urls,
        model_path,
        output_dir,
        device,
        threshold,
        labels,
        logger=logger,
    )


if __name__ == "__main__":
    run_main_from_cli()
