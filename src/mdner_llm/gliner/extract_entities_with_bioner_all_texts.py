"""Extract entities with zero-shot BERT cross-encoders (BioNER, ZeroShotBioNER).

Model cards: https://huggingface.co/MilosKosRad/BioNER
             https://huggingface.co/ProdicusII/ZeroShotBioNER
Code and docs: https://github.com/br-ai-ns-institute/Zero-ShotNER
Paper: https://arxiv.org/abs/2305.04928
"""

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import click
import loguru
import torch
from dotenv import load_dotenv
from gliner2.processor import WhitespaceTokenSplitter
from transformers import AutoModelForTokenClassification, AutoTokenizer

from mdner_llm.annotations.categories import SHORT_LABELS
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


def load_tokenizer_and_model(model_path: str, device: str):
    """Load the tokenizer and the token classification model.

    Returns
    -------
        The tokenizer and the model, in evaluation mode.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    # Two classes per token: 0 = not entity, 1 = entity of the queried label.
    model = AutoModelForTokenClassification.from_pretrained(model_path, num_labels=2)
    model.to(device).eval()
    return tokenizer, model


def group_entity_tokens(
    token_positions: list[tuple[int, int]],
    probs: list[float],
    sequence_ids: list[int | None],
    threshold: float,
) -> list[tuple[int, int, float]]:
    """Merge consecutive text tokens predicted as entity into character spans.

    Example followed step by step: label "molecule", text "caffeine in water".
      token     position  prob  sequence_id  -> action
      [CLS]     (0, 0)    0.01  None         -> not an entity token, nothing open
      molecule  (0, 8)    0.99  0 (label)    -> label token: ignored
      [SEP]     (0, 0)    0.01  None         -> not an entity token, nothing open
      caf       (0, 3)    0.90  1            -> starts an entity: start = 0
      ##feine   (3, 8)    0.80  1            -> extends it: end = 8
      in        (9, 11)   0.10  1            -> below threshold: saves (0, 8, 0.85)
      water     (12, 17)  0.20  1            -> below threshold, nothing open
      [SEP]     (0, 0)    0.01  None         -> not an entity token, nothing open
    Result: [(0, 8, 0.85)], i.e. text[0:8] = "caffeine".

    Returns
    -------
        List of (start_char, end_char, mean_prob) spans.
    """
    spans = []
    # Start, end and token probabilities of the entity being read.
    entity_start, entity_end, entity_probs = 0, 0, []
    for (token_start, token_end), prob, sequence_id in zip(
        token_positions, probs, sequence_ids, strict=True
    ):
        # Entity token: a token of the text (sequence id 1; the label is 0)
        # with a probability above the threshold.
        if sequence_id == 1 and prob >= threshold:
            # First token of a new entity: remember where it starts.
            if not entity_probs:
                entity_start = token_start
            entity_end = token_end
            entity_probs.append(prob)
        # Any other token ends the current entity: save it.
        elif entity_probs:
            mean_prob = sum(entity_probs) / len(entity_probs)
            spans.append((entity_start, entity_end, mean_prob))
            entity_probs = []
    # No entity is left open: each window ends with [SEP] (or [PAD]).
    # shortcut: binary tags (no B/I), so two adjacent entities merge into one span.
    return spans


def predict_entities(
    tokenizer, model, text: str, labels: dict[str, str], threshold: float
) -> list[dict]:
    """Predict the entities of a text, one pass per label.

    Same steps as the Hugging Face NER pipeline (windows, softmax, grouping of
    entity tokens), written by hand because the pipeline only takes one text,
    while the model reads the pair (label, text):
    https://huggingface.co/docs/transformers/main_classes/pipelines#transformers.TokenClassificationPipeline

    Returns
    -------
        List of entities with keys "category", "text" and "score".
    """
    entities = []
    # Predict the entities of each label separately, as the model was trained
    # to predict one label at a time.
    for category, label in labels.items():
        # Docs for parameters: https://huggingface.co/docs/transformers/main_classes/tokenizer
        encoding = tokenizer(
            label,
            text,
            # Split only the text to annotate (not the label) into overlapping windows.
            truncation="only_second",
            # Long texts (> 512 tokens) are split into overlapping windows.
            max_length=512,
            # Same windowing as in the Hugging Face course:
            # https://huggingface.co/learn/llm-course/chapter6/3b
            stride=128,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        # Position in the text of each token of each window, in characters.
        # Example: "caffeine" -> tokens "caf" (0, 3) and "##feine" (3, 8).
        token_positions = encoding.pop("offset_mapping").tolist()
        # Window -> text index: not a model input, so remove it.
        encoding.pop("overflow_to_sample_mapping")
        # Copy the inputs to the model device (GPU or CPU).
        model_inputs = encoding.to(model.device)
        with torch.no_grad():
            # Run the model on all windows at once.
            model_output = model(**model_inputs)
        # Output of the model: one score per token per window.
        # raw_scores: tensor of shape (n_windows, n_tokens, 2).
        # raw_scores[w, t, 0] = score of token t of window w being "not entity".
        # raw_scores[w, t, 1] = score of token t of window w being "entity".
        raw_scores = model_output.logits
        # Turn the two scores of each token into probabilities summing to 1
        # Example: [-1.2, 2.3] -> [0.03, 0.97].
        # Softmax for entity scores, as in the Hugging Face NER pipeline:
        # https://huggingface.co/docs/transformers/main_classes/pipelines#transformers.TokenClassificationPipeline
        class_probs = raw_scores.softmax(dim=-1)
        # Keep the "entity" probability of every token of every window.
        # Example with 1 window of 3 tokens:
        #   before: class_probs, shape (1, 3, 2)
        #     [[[0.99, 0.01], [0.03, 0.97], [0.98, 0.02]]]
        #   after: entity_probs_tensor, shape (1, 3)
        #     [[0.01, 0.97, 0.02]]
        entity_probs_tensor = class_probs[:, :, 1]
        # Copy to CPU memory (needed by .tolist()), then to Python lists:
        # one list of probabilities per window.
        entity_probs = entity_probs_tensor.cpu().tolist()
        # Transform the token positions and probabilities of each window into entities.
        for window in range(len(token_positions)):
            # Group the entity tokens of the window into entities.
            spans = group_entity_tokens(
                token_positions[window],
                entity_probs[window],
                encoding.sequence_ids(window),
                threshold,
            )
            # An entity seen in two overlapping windows is kept twice:
            # the evaluation counts it only once.
            for start, end, score in spans:
                prediction = {
                    "category": category,
                    "text": text[start:end],
                    "score": score,
                }
                entities.append(prediction)
    return entities


def extract_entities_with_bioner(
    tokenizer,
    model,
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
    # Predict and time the extraction. These models were trained on short
    # type names ("Chemical", "Disease"), so they get the short labels.
    start = time.perf_counter()
    entities = predict_entities(tokenizer, model, text, SHORT_LABELS, threshold)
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


def extract_entities_with_bioner_all_texts(
    texts: list[str],
    groundtruths: list[ListOfEntities],
    json_paths: list[Path],
    urls: list[str],
    model_path: str,
    output_dir: Path,
    device: str,
    threshold: float,
    logger: "loguru.Logger" = loguru.logger,
) -> None:
    """Load the model, then extract the entities of every text."""
    tokenizer, model = load_tokenizer_and_model(model_path, device)
    start = time.perf_counter()
    for index, (text, groundtruth, text_path, url) in enumerate(
        zip(texts, groundtruths, json_paths, urls, strict=True), start=1
    ):
        try:
            extract_entities_with_bioner(
                tokenizer,
                model,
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
    help="Hugging Face checkpoint, e.g. ProdicusII/ZeroShotBioNER.",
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
    "--threshold",
    type=float,
    required=True,
    help="Minimum token probability to keep it in an entity.",
)
def run_main_from_cli(
    model_path: str,
    output_dir: Path,
    texts_path: Path,
    device: str,
    threshold: float,
) -> None:
    """Extract entities from all JSON texts of a directory or of a list."""
    # Load .env (e.g. HF_TOKEN for authenticated Hugging Face downloads).
    load_dotenv()
    logger = create_logger(level="INFO")
    # Load the texts to annotate with their ground truths, JSON paths and URLs.
    texts, groundtruths, json_paths, urls = load_texts(
        find_json_paths(texts_path), logger=logger
    )
    # Extract the entities of every text and save one JSON per text.
    extract_entities_with_bioner_all_texts(
        texts,
        groundtruths,
        json_paths,
        urls,
        model_path,
        output_dir,
        device,
        threshold,
        logger=logger,
    )


if __name__ == "__main__":
    run_main_from_cli()
