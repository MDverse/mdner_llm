"""Fine-tune GLiNER2 and GLiNER v1 models on Molecular Dynamics NER tasks."""

import json
import operator
import os
import queue
import random
from dataclasses import replace
from functools import partial
from pathlib import Path

from mdner_llm.visualization.gliner import (
    plot_loss_evolution,
    plot_validation_metrics_evolution,
)

# Enable expandable segments for PyTorch CUDA memory allocation,
# to prevent out-of-memory errors during training.
# Must be set before importing torch or initializing CUDA driver bindings.
# Docs: https://docs.nvidia.com/dl-cuda-graph/troubleshooting/memory-issues.html
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import click
import loguru
import pandas as pd
import torch
import torch.multiprocessing as mp
import yaml
from dotenv import load_dotenv
from gliner.model import BaseGLiNER
from gliner.training import Trainer, TrainingArguments
from gliner2 import GLiNER2
from gliner2.processor import WhitespaceTokenSplitter
from gliner2.training.data import InputExample, TrainingDataset
from gliner2.training.trainer import ExtractorTrainer, TrainingConfig
from matplotlib import pyplot as plt
from pydantic import ValidationError
from transformers import EarlyStoppingCallback, TrainerCallback

from mdner_llm.core.evaluate_entities_extraction import compute_scores
from mdner_llm.gliner.extract_entities_with_gliner_all_texts import (
    load_model,
    run_entities_extraction,
    split_text_into_chunks,
)
from mdner_llm.gliner.training_models import GLiNERConfig
from mdner_llm.logger import create_logger
from mdner_llm.normalization.normalize_entities import check_hallucination


def load_config(
    config_path: str | Path,
    logger: "loguru.Logger" = loguru.logger,
    model_name: str | None = None,
    experiment_name: str | None = None,
    seed: int | None = None,
) -> GLiNERConfig | None:
    """
    Load and validate YAML configuration for GLiNER training.

    `model_name`, `experiment_name` and `seed`, when given, override the
    values of the YAML file. This allows one common YAML for all models.

    Returns
    -------
    GLiNERConfig | None
        Validated configuration object or None if loading fails.
    """
    logger.info(f"Loading config from: {config_path}.")
    # Ensure config_path is a Path object.
    config_path = Path(config_path)
    # Ensure config file exists.
    if not config_path.exists():
        logger.warning(f"Config file not found: {config_path}.")
        return None
    try:
        # Load raw config from YAML.
        with config_path.open("r", encoding="utf-8") as file:
            raw_config = yaml.safe_load(file)
        if raw_config is None:
            logger.warning("Config file is empty.")
            return None
        # Override YAML values with the command-line ones.
        if model_name is not None:
            raw_config.setdefault("model", {})["name"] = model_name
        if experiment_name is not None:
            raw_config.setdefault("model", {})["experiment_name"] = experiment_name
        if seed is not None:
            raw_config.setdefault("training", {})["seed"] = seed
        # Validate config through Pydantic model.
        validated_config = GLiNERConfig.model_validate(raw_config)
    except yaml.YAMLError as exc:
        logger.error(f"Error parsing YAML config: {exc}")
        return None
    except ValidationError as exc:
        logger.error(f"Config validation error: {exc}")
        return None
    else:
        logger.success("Training config loaded and validated successfully!")
        return validated_config


def split_text_by_tokens(
    text: str,
    url: str | None,
    max_tokens: int,
    overlap_tokens: int,
    logger: "loguru.Logger" = loguru.logger,
) -> list[str]:
    """Split long text into overlapping chunks to avoid CUDA OOM errors.

    Returns
    -------
    list[str]
        List of text chunks.
    """
    # Tokenize the text with same tokenizer used in GLiNER models.
    tokenizer = WhitespaceTokenSplitter()
    # List of tuples: (token_str, start_char, end_char).
    token_spans = list(tokenizer(text))
    # If the text is already within the max token limit,
    if len(token_spans) <= max_tokens:
        # return as a single chunk.
        return [text]
    chunks = []
    # Calculate step size between consecutive sliding windows.
    # Text: "Simulation of lipid bilayer using CHARMM36 force field."
    # Chunking step: max_tokens=5, overlap_tokens=2 -> step = 5 - 2 = 3.
    step = max_tokens - overlap_tokens
    for start_index in range(0, len(token_spans), step):
        # Window 1 (start_index=0, takes tokens 0 to 5):
        # Window 2 (start_index=3, takes tokens 3 to 8):
        window_spans = token_spans[start_index : start_index + max_tokens]
        # First token gives start boundary and last token gives end boundary.
        _first_token, start_char, _end_char = window_spans[0]
        _last_token, _start_char, end_char = window_spans[-1]
        # Extract substring text[start_char:end_char] with overlap.
        # Window 1: text[0:33]   -> "Simulation of lipid bilayer using".
        # Window 2: text[20:55]  -> "bilayer using CHARMM36 force field.".
        chunks.append(text[start_char:end_char].strip())
    logger.warning(f"Text (URL: {url}) is too long ({len(token_spans)} tokens).")
    logger.info(f"Split into {len(chunks)} chunks.")
    return chunks


def build_example(
    annotation_path: Path,
    entity_descriptions: dict[str, str] | None,
    max_tokens: int,
    overlap_tokens: int,
    logger: "loguru.Logger" = loguru.logger,
) -> tuple[list[InputExample], str]:
    """Build a single InputExample from a JSON annotation file.

    Returns
    -------
    tuple[list[InputExample], str]
        A tuple containing the list of constructed InputExamples (chunks) and
        an optional URL if present in the annotation.
    """
    # Read the annotation JSON file.
    try:
        json_data = json.loads(annotation_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.warning(f"Failed to read {annotation_path.name}: {error}.")
        return [], ""
    # Break raw text down into overlapping chunks if it exceeds max_tokens,
    # to avoid context truncation during training.
    chunks = split_text_by_tokens(
        text=json_data["raw_text"],
        url=json_data.get("url"),
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        logger=logger,
    )
    entity_descriptions = entity_descriptions or {}
    examples = []
    for chunk in chunks:
        # Extract raw entities.
        raw_entities = json_data.get("entities", [])
        # Declare every schema category, even those absent from this chunk:
        # since gliner2 2.1.0, a category with an empty mention list is trained
        # as a negative ("this text contains no mention of this type").
        # This matches inference, where all categories are always queried.
        # Exemple: {"MOL": ["protein kinase A", "PKA"], "SOFTNAME": ["GROMACS"],
        #           "SOFTVERS": [], "STEMP": [], "FFM": [], "STIME": []}.
        chunk_entities = {category: [] for category in entity_descriptions}
        for entity in raw_entities:
            category = entity["category"]
            entity_text = entity["text"]
            mentions = chunk_entities.setdefault(category, [])
            # Only add entity if it appears in the current chunk,
            # and is not already added.
            if (entity_text in chunk) and (entity_text not in mentions):
                mentions.append(entity_text)
        # Create an InputExample,
        examples.append(
            InputExample(
                # with the raw text,
                text=chunk,
                # the formatted entities (category -> list of values),
                entities=chunk_entities,
                # and the descriptions of all categories of the schema.
                entity_descriptions=dict(entity_descriptions),
            )
        )
    return examples, json_data.get("url", "")


def build_train_dataset(
    annotations_dir_path: Path,
    entity_descriptions: dict[str, str] | None,
    max_tokens: int,
    overlap_tokens: int,
    logger: "loguru.Logger" = loguru.logger,
) -> tuple[TrainingDataset, list[Path], list[str]]:
    """
    Build a TrainingDataset from annotation JSON files in a specified directory.

    Returns
    -------
    TrainingDataset
        Training dataset containing the formatted InputExample objects.
    list[Path]
        List of annotation paths that were successfully processed.
    urls : list[str]
        List of URLs extracted from the annotation files (if present).
    """
    logger.info(f"Creating dataset from JSON annotations in: {annotations_dir_path}.")
    train_examples = []
    processed_annotation_paths = []
    urls = []
    first_logged = False
    # Iterate over annotation files to build model training examples.
    # Sort paths: glob order depends on the filesystem, and the seeded fold
    # split shuffles indices, so an unsorted order would change the folds.
    for annotation_path in sorted(annotations_dir_path.glob("*.json")):
        # Create InputExample objects for each annotation file,
        # splitting long texts into overlapping chunks (~2048 tokens/words) to prevent,
        # context truncation and information loss during model training.
        # Example: InputExample(
        #   text="The protein kinase A (PKA) was simulated with GROMACS.",
        #   entities={"MOL": ["protein kinase A", "PKA"], "SOFTNAME": ["GROMACS"]},
        #   entity_descriptions={"MOL": "Molecular compounds, including ..."}
        # )
        examples, url = build_example(
            annotation_path,
            entity_descriptions,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        for example in examples:
            # Add each chunks to the list of training examples
            train_examples.append(example)
            processed_annotation_paths.append(annotation_path)
            urls.append(url)
            # Log the first example for debugging purposes
            if not first_logged:
                first_logged = True
                logger.info("First training example:")
                logger.info(f"URL: {url}")
                logger.info(f"Text: {example.text.replace('\n', ' ')[:70]}...")
                logger.info("Entities:")
                for category, definition in example.entities.items():
                    logger.info(f"  {category}: {definition}")
                logger.info("Entity Descriptions:")
                for category, desc in entity_descriptions.items():
                    logger.info(f"  {category}: {desc}")
    # Instantiate TrainingDataset with the list of InputExample objects
    dataset = TrainingDataset(train_examples)
    dataset.print_stats()
    logger.success(f"Created dataset with {len(train_examples)} examples successfully!")
    return dataset, processed_annotation_paths, urls


def check_alignment(
    train_data: TrainingDataset,
    train_paths: list[Path],
    logger: "loguru.Logger" = loguru.logger,
) -> list[dict[str, int | Path]] | None:
    """Check alignment between train_data inputs and raw_text in JSON files.

    Returns
    -------
    list[dict[str, int | Path]] | None
        A list of mismatches with index and path if any inconsistency is found,
        otherwise None.
    """
    # Initialize mismatch collector and extract input text sequences.
    mismatches = []
    inputs = [example.text for example in train_data]
    # Verify correspondence between each input string and its source file.
    for index, (expected_text, path) in enumerate(
        zip(inputs, train_paths, strict=False)
    ):
        try:
            # Read source JSON annotation file.
            with open(path, encoding="utf-8") as file:
                payload = json.load(file)
            raw_text = payload.get("raw_text", "")
        except (OSError, json.JSONDecodeError) as error:
            logger.warning(f"Error reading {path} at index {index}: {error}.")
            mismatches.append({"index": index, "path": path})
            continue
        # Verify that the example text exists as a substring of the raw text.
        if expected_text not in raw_text:
            logger.warning(f"Actual text mismatch at index {index} for file {path}.")
            mismatches.append({"index": index, "path": path})
    # Return collected mismatch entries or None when fully aligned.
    return mismatches or None


def save_dataset_to_jsonl(
    dataset: TrainingDataset, path: Path, logger: "loguru.Logger" = loguru.logger
) -> None:
    """Serialize a TrainingDataset to a JSONL file (one JSON object per line)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", encoding="utf-8") as f:
            for example in dataset:
                record = {
                    "input": example.text,
                    "output": {
                        "entities": example.entities,
                        "entity_descriptions": example.entity_descriptions,
                    },
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.error(f"Failed to save dataset to {path}: {exc}.")


def k_fold_split(
    dataset: TrainingDataset,
    paths: list[Path],
    urls: list[str],
    cfg: GLiNERConfig,
    output_dir: Path,
    logger: "loguru.Logger" = loguru.logger,
) -> list[tuple[TrainingDataset, TrainingDataset]]:
    """
    Split dataset into folds for cross-validation or a single train/val/test split.

    Returns
    -------
    list of (fold_train, fold_val)
    """
    total_folds = cfg.data.cv_folds
    seed = cfg.data.seed
    num_samples = len(dataset)
    # Shuffle dataset indices deterministically.
    # Example: with 5 samples -> sample_indices = [3, 0, 4, 1, 2].
    sample_indices = list(range(num_samples))
    random.seed(seed)
    random.shuffle(sample_indices)

    folds = []
    # Handle single train/val/test split (no cross-validation).
    if total_folds == 1:
        logger.info("Single split mode (cv_folds == 1).")
        # Step 1: Reserve the test set at the tail of the shuffled indices.
        # Example: 5 samples, val_ratio=0.2
        #           -> test_size = 1
        #           -> test_indices = [2]
        test_size = int(num_samples * cfg.data.val_ratio)
        trainval_indices = (
            sample_indices[:-test_size] if test_size > 0 else sample_indices
        )
        test_indices = sample_indices[-test_size:] if test_size > 0 else []
        # Step 2: Split remaining data into train and validation by train_ratio.
        # Example: 4 remaining samples, train_ratio=0.8
        #          -> train_cutoff = 3
        #          -> train: 3, val: 1
        #          -> train_indices: [3, 0, 4], val_indices: [1].
        train_end_idx = int(len(trainval_indices) * cfg.data.train_ratio)
        split_indices_list = [
            (
                1,  # fold_id
                {
                    "train": trainval_indices[:train_end_idx],
                    "val": trainval_indices[train_end_idx:],
                    "test": test_indices,
                },
            )
        ]
    else:
        # Standard K-fold nested cross-validation.
        logger.info(f"Splitting dataset into {total_folds} folds for nested CV.")
        # Step 1: Divide indices into K buckets and append remainder to the last bucket.
        # Example: 5 samples across 2 folds
        #          -> Fold size = 5 // 2 = 2
        #          -> Bucket 1 = [3, 0]
        #          -> Bucket 2 = [4, 1, 2] (last bucket gets the remainder).
        fold_size = num_samples // total_folds
        fold_buckets = []
        for fold_index in range(total_folds):
            start_index = fold_index * fold_size
            end_index = (fold_index + 1) * fold_size
            # Iteration 0 (fold_index=0): indices[0:2] -> Bucket 1: [3, 0].
            # Iteration 1 (fold_index=1): indices[2:4] -> Bucket 2: [4, 1].
            fold_buckets.append(sample_indices[start_index:end_index])
        # Add remaining examples to the last bucket.
        # Example: 5 samples, 2 folds
        #          ->  Remainder = 5 % 2 = 1 sample
        #          ->  Sample_indices[2 * 2 :] = sample_indices[4:] -> [2]
        #          ->  Result: Bucket 2 becomes [4, 1, 2]
        fold_buckets[-1].extend(sample_indices[total_folds * fold_size :])
        # Step 2: Use 1 bucket as test and combine remaining K-1 buckets for train/val.
        # Example Fold 1: test = [3, 0], trainval pool = [4, 1, 2].
        # Example Fold 2: test = [4, 1, 2], trainval pool = [3, 0].
        split_indices_list = []
        for fold_id, test_indices in enumerate(fold_buckets, start=1):
            trainval_indices = []
            for bucket in fold_buckets:
                if bucket is not test_indices:
                    trainval_indices.extend(bucket)
            # Shuffle the combined pool to eliminate original bucket ordering,
            # which could bias the train/val split.
            random.shuffle(trainval_indices)
            # Partition trainval pool according to train_ratio.
            # Example (3 pool samples, train_ratio=0.66)
            #          -> train_cutoff = 2
            #          -> train: 2, val: 1
            #          -> train_indices: [4, 1], val_indices: [2]
            train_end_idx = int(len(trainval_indices) * cfg.data.train_ratio)
            split_indices_list.append(
                (
                    fold_id,
                    {
                        "train": trainval_indices[:train_end_idx],
                        "val": trainval_indices[train_end_idx:],
                        "test": test_indices,
                    },
                )
            )
    # Process and save splits for each fold.
    for fold_id, split_indices in split_indices_list:
        fold_dir = output_dir / f"fold_{fold_id}" / "data"
        fold_dir.mkdir(parents=True, exist_ok=True)
        # Create TrainingDataset objects for each split.
        splits = {
            split_name: TrainingDataset([dataset[sample_idx] for sample_idx in idxs])
            for split_name, idxs in split_indices.items()
        }
        logger.info(
            f"Fold {fold_id}/{max(total_folds, 1)} — "
            f"train={len(splits['train'])}, "
            f"val={len(splits['val'])}, "
            f"test={len(splits['test'])}"
        )
        # Save each split to JSONL and check alignment with annotation files.
        for split_name, split_dataset in splits.items():
            save_path = fold_dir / f"{split_name}.jsonl"
            current_split_indices = split_indices[split_name]
            # Save dataset split as JSONL.
            save_dataset_to_jsonl(split_dataset, save_path, logger)
            # Retrieve corresponding paths and URLs.
            split_paths = [paths[sample_idx] for sample_idx in current_split_indices]
            split_urls = [urls[sample_idx] for sample_idx in current_split_indices]
            # Check alignment between dataset and annotations.
            alignment_issues = check_alignment(split_dataset, split_paths, logger)
            if alignment_issues:
                logger.warning(
                    f"Alignment check failed for {split_name} split of fold {fold_id}. "
                    f"Metadata file will not be saved for this split."
                )
                continue
            # Save metadata when alignment succeeds.
            out = save_path.with_name(f"{save_path.stem}_metadata.txt")
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                f.writelines(
                    f"{path}\t{url}\n"
                    for path, url in zip(split_paths, split_urls, strict=False)
                )

        folds.append((splits["train"], splits["val"]))

    logger.success(
        f"Completed splitting and saving datasets to {output_dir} successfully!"
    )
    return folds


def build_training_config(
    config: GLiNERConfig,
    fold_output_dir: Path,
) -> TrainingConfig:
    """Build a TrainingConfig for GLiNER2Trainer.

    Returns
    -------
    TrainingConfig
        Configured TrainingConfig object with parameters from the GLiNERConfig.
    """
    return TrainingConfig(
        # Model & output
        output_dir=str(fold_output_dir),
        experiment_name=config.model.experiment_name,
        # DataLoader
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        prefetch_factor=config.training.prefetch_factor,
        # Training schedule & batch sizes
        num_epochs=config.training.num_epochs,
        max_steps=config.training.max_steps,
        batch_size=config.training.batch_size,
        eval_batch_size=config.training.eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        # Learning rates & scheduler
        encoder_lr=config.training.encoder_lr,
        task_lr=config.training.task_lr,
        warmup_ratio=config.training.warmup_ratio,
        warmup_steps=config.training.warmup_steps,
        scheduler_type=config.training.scheduler_type,
        # Optimization
        weight_decay=config.training.weight_decay,
        adam_beta1=config.training.adam_beta1,
        adam_beta2=config.training.adam_beta2,
        max_grad_norm=config.training.max_grad_norm,
        # Precision / hardware
        fp16=config.training.fp16,
        bf16=config.training.bf16,
        # LoRA
        use_lora=config.training.use_lora,
        lora_r=config.training.lora_r,
        lora_alpha=config.training.lora_alpha,
        lora_dropout=config.training.lora_dropout,
        lora_target_modules=config.training.lora_target_modules,
        save_adapter_only=config.training.save_adapter_only,
        # Checkpointing & evaluation
        eval_strategy=config.training.eval_strategy,
        eval_steps=config.training.eval_steps,
        save_total_limit=config.training.save_total_limit,
        save_best=config.training.save_best,
        metric_for_best=config.training.metric_for_best,
        greater_is_better=config.training.greater_is_better,
        # Logging & tracking
        logging_steps=config.training.logging_steps,
        logging_first_step=config.training.logging_first_step,
        # Early stopping
        early_stopping=config.training.early_stopping,
        early_stopping_patience=config.training.early_stopping_patience,
        # Execution & validation
        seed=config.training.seed,
        deterministic=config.training.deterministic,
        gradient_checkpointing=config.training.gradient_checkpointing,
        max_train_samples=config.training.max_train_samples,
        max_eval_samples=config.training.max_eval_samples,
        validate_data=config.training.validate_data,
        # Use allow_invalid_samples to skip samples,
        # without all categories present in the schema.
        # Necessary for gliner2.5 training.
        allow_invalid_samples=True,
    )


def compute_evaluation_metrics(
    model: GLiNER2 | BaseGLiNER,
    eval_dataset: TrainingDataset,
    entity_descriptions: dict[str, str] | None = None,
) -> dict[str, float]:
    """Evaluate GLiNER model predictions and compute global confusion-based scores.

    When ``entity_descriptions`` is given, every sample is queried with all of
    these categories (as at test time), instead of the per-sample descriptions.

    Returns
    -------
    dict[str, float]
        Mapping of evaluation metric names to their float values.
    """
    total_true_positives = 0
    total_false_positives = 0
    total_false_negatives = 0
    total_clean_false_positives = 0
    for source_text, metadata in eval_dataset:
        raw_entities_dict = metadata.get("entities", {})
        queried_descriptions = entity_descriptions or metadata.get(
            "entity_descriptions", {}
        )
        # Keep (category, text) pairs, as in the test evaluation:
        # "GROMACS" predicted as MOL must not count as correct.
        # Format input: {"FFM": ["CHARMM36"], "SOFTNAME": ["GROMACS"]}
        # Format output: {("FFM", "CHARMM36"), ("SOFTNAME", "GROMACS")}
        groundtruth_entities = set()
        for category, entities in raw_entities_dict.items():
            groundtruth_entities.update((category, entity) for entity in entities)
        # Predict entities with the model.
        predictions, *_ = run_entities_extraction(
            model, source_text, queried_descriptions
        )
        predicted_entities = set()
        for category, entities in predictions.get("entities", {}).items():
            predicted_entities.update((category, entity["text"]) for entity in entities)
        # Compute intersection and differences between ground truth and predictions.
        true_positives = groundtruth_entities & predicted_entities
        false_positives = predicted_entities - groundtruth_entities
        false_negatives = groundtruth_entities - predicted_entities
        # Remove hallucinated false positives (not found in the text),
        # with the same check as the test evaluation.
        clean_false_positives = set()
        for category, mention in false_positives:
            if not check_hallucination(mention, category, source_text, "", ""):
                clean_false_positives.add((category, mention))
        # Accumulate sample-level confusion counts.
        total_true_positives += len(true_positives)
        total_false_positives += len(false_positives)
        total_false_negatives += len(false_negatives)
        total_clean_false_positives += len(clean_false_positives)

    # Compute global micro-averaged metrics from accumulated counts.
    computed_scores = compute_scores(
        tp=pd.Series([total_true_positives]),
        fp=pd.Series([total_false_positives]),
        fn=pd.Series([total_false_negatives]),
        fp_clean=pd.Series([total_clean_false_positives]),
    )
    # Extract scalar float metric values.
    return {
        f"eval_{metric_name}": float(metric_series.iloc[0])
        for metric_name, metric_series in computed_scores.items()
    }


def to_gliner_v1_example(example: InputExample, words_splitter) -> dict:
    """Convert a GLiNER2 InputExample to the GLiNER training format.

    Example:
        InputExample(text="CHARMM36 with GROMACS",
                     entities={"FFM": ["CHARMM36"], "SOFTNAME": ["GROMACS"]})
        -> {"tokenized_text": ["CHARMM36", "with", "GROMACS"],
            "ner": [[0, 0, "<FFM description>"], [2, 2, "<SOFTNAME description>"]],
            "ner_labels": ["<MOL description>", ..., "<STIME description>"]}

    Returns
    -------
    dict
        Example with word tokens, entity word spans and all queried labels.
    """
    # Running example:
    #   text = "CHARMM36 with GROMACS 2020.4"
    #   entities = {"FFM": ["CHARMM36"], "SOFTVERS": ["2020.4"]}
    # Split the text into words (the splitter yields (word, start, end)):
    # -> words = ["CHARMM36", "with", "GROMACS", "2020", ".", "4"]
    #              0           1       2          3       4    5
    words = [word for word, _start, _end in words_splitter(example.text)]
    spans = []
    for category, mentions in example.entities.items():
        label = example.entity_descriptions[category]
        for mention in mentions:
            # Split the mention the same way: "2020.4" -> ["2020", ".", "4"], size = 3
            mention_words = [word for word, _start, _end in words_splitter(mention)]
            size = len(mention_words)
            # Test each position of the text: does the mention start here?
            # Every occurrence is kept ("GROMACS" twice -> two spans), and only
            # whole words match ("PKA" is not found in the word "PKAs").
            for start in range(len(words) - size + 1):
                end = start + size - 1
                # start=0: words[0:3] = ["CHARMM36", "with", "GROMACS"] -> no
                # start=3: words[3:6] = ["2020", ".", "4"] -> yes, words 3 to 5
                if words[start : end + 1] == mention_words:
                    spans.append([start, end, label])
    # -> spans = [[0, 0, "<FFM description>"], [3, 5, "<SOFTVERS description>"]]
    return {
        "tokenized_text": words,
        "ner": spans,
        # Query all categories, even absent ones (negatives).
        "ner_labels": list(example.entity_descriptions.values()),
    }


def chunk_and_convert(dataset: TrainingDataset, model: BaseGLiNER) -> list[dict]:
    """Split texts into chunks of the model window and convert them to GLiNER v1.

    GLiNER v1 truncates texts longer than its window (`config.max_len`), losing
    the entities at the end: texts are split into chunks, as at inference.

    Returns
    -------
    list[dict]
        GLiNER v1 training examples, one per chunk (see `to_gliner_v1_example`).
    """
    # Same word splitter as the model, to count words and positions as it does.
    words_splitter = model.data_processor.words_splitter
    examples = []
    for example in dataset:
        # Split the text into chunks of at most `max_len` words, between sentences.
        chunks = split_text_into_chunks(
            example.text, model.config.max_len, words_splitter
        )
        for chunk in chunks:
            # Keep only those that appear in the chunk.
            chunk_example = replace(example, text=chunk)
            # Convert to GLiNER v1 examples.
            examples.append(to_gliner_v1_example(chunk_example, words_splitter))
    return examples


class ValidationMetricsCallback(TrainerCallback):
    """Add eval_f1 to the Trainer metrics, which only has eval_loss."""

    def __init__(self, model: BaseGLiNER, val_samples: list, entity_descriptions: dict):
        self.model = model
        self.val_samples = val_samples
        self.entity_descriptions = entity_descriptions
        self.history = []

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        """Compute validation metrics and store them in the history."""
        # Updated in place, before early stopping and best model selection read them.
        metrics.update(
            compute_evaluation_metrics(
                self.model, self.val_samples, self.entity_descriptions
            )
        )
        self.history.append({**metrics, "epoch": state.epoch})


def train_gliner_v1_model(
    model: BaseGLiNER,
    train_dataset: TrainingDataset,
    eval_dataset: TrainingDataset,
    training_config: TrainingConfig,
    entity_descriptions: dict[str, str],
) -> dict:
    """Train a GLiNER v1 model with the hyperparameters of the gliner2 config.

    Returns
    -------
    dict
        Training results, with the same keys as gliner2 ExtractorTrainer.train().
    """
    train_examples = chunk_and_convert(train_dataset, model)
    eval_examples = chunk_and_convert(eval_dataset, model)
    # Validation samples in the format of compute_evaluation_metrics.
    # Example: ("CHARMM36 with GROMACS", {"entities": {"FFM": ["CHARMM36"]}}).
    val_samples = [
        (example.text, {"entities": example.entities}) for example in eval_dataset
    ]
    metrics_callback = ValidationMetricsCallback(
        model, val_samples, entity_descriptions
    )
    # Same hyperparameters as gliner2 (see build_training_config).
    # Not available in GLiNER v1: gradient checkpointing and LoRA.
    args = TrainingArguments(
        output_dir=training_config.output_dir,
        num_train_epochs=training_config.num_epochs,
        max_steps=training_config.max_steps,
        per_device_train_batch_size=training_config.batch_size,
        per_device_eval_batch_size=training_config.eval_batch_size,
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        learning_rate=training_config.encoder_lr,
        others_lr=training_config.task_lr,
        others_weight_decay=training_config.weight_decay,
        warmup_ratio=training_config.warmup_ratio,
        warmup_steps=training_config.warmup_steps,
        lr_scheduler_type=training_config.scheduler_type,
        weight_decay=training_config.weight_decay,
        adam_beta1=training_config.adam_beta1,
        adam_beta2=training_config.adam_beta2,
        max_grad_norm=training_config.max_grad_norm,
        fp16=training_config.fp16,
        bf16=training_config.bf16,
        eval_strategy=training_config.eval_strategy,
        save_strategy=training_config.eval_strategy,
        save_total_limit=training_config.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model=training_config.metric_for_best,
        greater_is_better=training_config.greater_is_better,
        logging_steps=training_config.logging_steps,
        logging_first_step=training_config.logging_first_step,
        seed=training_config.seed,
        full_determinism=training_config.deterministic,
        dataloader_num_workers=training_config.num_workers,
        dataloader_pin_memory=training_config.pin_memory,
        report_to="none",
    )
    callbacks = [metrics_callback]
    if training_config.early_stopping:
        # After metrics_callback, which adds eval_f1.
        callbacks.append(EarlyStoppingCallback(training_config.early_stopping_patience))
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_examples,
        eval_dataset=eval_examples,
        data_collator=model._create_data_collator(),
        processing_class=model.data_processor.transformer_tokenizer,
        callbacks=callbacks,
    )
    train_output = trainer.train()
    # Save the best model where inference expects it (fold_<n>/best).
    model.save_pretrained(Path(training_config.output_dir) / "best")
    # Training loss entries only: [{"loss": 812.4, "epoch": 1.0, ...}, ...].
    train_history = [log for log in trainer.state.log_history if "loss" in log]
    return {
        "total_time_seconds": train_output.metrics["train_runtime"],
        "total_steps": trainer.state.global_step,
        "total_epochs": trainer.state.epoch,
        "train_metrics_history": train_history,
        "eval_metrics_history": metrics_callback.history,
    }


def train_gliner_model(
    model: GLiNER2 | BaseGLiNER,
    train_dataset: TrainingDataset,
    eval_dataset: TrainingDataset,
    training_config: TrainingConfig,
    entity_descriptions: dict[str, str] | None = None,
    logger: "loguru.Logger" = loguru.logger,
) -> dict:
    """
    Train the GLiNER/GLiNER2 model on the training and evaluation datasets.

    Returns
    -------
    dict
        Dictionary containing training results and metrics.
    """
    # Use GLiNER v1 training process.
    if isinstance(model, BaseGLiNER):
        results = train_gliner_v1_model(
            model, train_dataset, eval_dataset, training_config, entity_descriptions
        )
    # Use GLiNER2 training process.
    else:
        trainer = ExtractorTrainer(
            model,
            training_config,
            compute_metrics=partial(
                compute_evaluation_metrics, entity_descriptions=entity_descriptions
            ),
        )
        results = trainer.train(train_data=train_dataset, eval_data=eval_dataset)
        # Explicitly delete trainer to avoid memory leaks between folds.
        # Without this, VRAM was not fully released between folds,
        # causing out-of-memory errors on subsequent iterations.
        # Docs: https://stackoverflow.com/questions/1316767/how-can-i-explicitly-free-memory-in-python
        del trainer
    logger.success("✓ Training complete successfully!")
    # Identify best checkpoints for loss and F1 score across evaluation epochs.
    history = results.get("eval_metrics_history", [])
    best_loss = min(history, key=operator.itemgetter("eval_loss"), default={})
    best_f1 = max(history, key=operator.itemgetter("eval_f1"), default={})
    results.update(
        best_eval_loss=best_loss.get("eval_loss"),
        best_eval_loss_epoch=best_loss.get("epoch"),
        best_eval_f1=best_f1.get("eval_f1"),
        best_eval_f1_epoch=best_f1.get("epoch"),
    )
    logger.info(f"Duration: {results.get('total_time_seconds'):.2f} seconds")
    logger.info(f"Total steps: {results.get('total_steps')}")
    logger.info(f"Total epoch: {results.get('total_epochs')}")
    logger.info(
        f"Lowest loss: {int(results.get('best_eval_loss'))} "
        f"at epoch {results.get('best_eval_loss_epoch')}"
    )
    logger.info(
        f"Lowest eval F1: {results.get('best_eval_f1'):.2f} "
        f"at epoch {results.get('best_eval_f1_epoch')}"
    )
    logger.success(
        f"Best model saved to {training_config.output_dir}/best successfully!"
    )
    # Explicitly clear GPU memory to avoid memory leaks.
    # Docs: https://docs.pytorch.org/docs/2.14/generated/torch.cuda.memory.empty_cache.html
    torch.cuda.empty_cache()
    return results


def train_single_fold_process(
    fold_id: int,
    cfg: GLiNERConfig,
    train_data: TrainingDataset,
    val_data: TrainingDataset,
    output_dir: Path,
    result_queue: mp.Queue,
) -> None:
    """Execute training of an individual fold inside an isolated child process.

    Spawning an independent OS process for each fold guarantees that all PyTorch
    C++/CUDA runtime state, autograd computational graphs, and allocator caches
    are fully discarded upon process termination, completely preventing GPU VRAM
    accumulation across cross-validation folds.
    """
    # Load the GLiNER/GLINER2 model.
    model = load_model(cfg.model.name, adapter_path=None, device="cpu")
    # Build a fold-specific training configuration and logger.
    training_config = build_training_config(cfg, output_dir / f"fold_{fold_id}")
    training_config.output_dir = f"{output_dir}/fold_{fold_id}"
    logger_fold = create_logger(f"{training_config.output_dir}/logs/training.log")
    # Train the model for this fold.
    results = train_gliner_model(
        model=model,
        train_dataset=train_data,
        eval_dataset=val_data,
        training_config=training_config,
        entity_descriptions=cfg.categories,
        logger=logger_fold,
    )
    result_queue.put(results)


def save_training_history(
    results_list: list[dict],
    output_dir: Path,
    logger: "loguru.Logger" = loguru.logger,
) -> None:
    """Save raw training and evaluation results across all folds to JSON."""
    history_records = [
        {"fold": fold_id, **results}
        for fold_id, results in enumerate(results_list, start=1)
    ]
    output_path = output_dir / "training_history.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(history_records, file, indent=2)
    logger.success(f"Saved full training history to {output_path} successfully!")


def save_plot_training_curves(
    results_list: list[dict],
    model_name: str,
    output_dir: Path,
    cfg: GLiNERConfig,
    file_name: str = "training_and_metrics_curves.png",
    logger: "loguru.Logger" = loguru.logger,
) -> None:
    """Plot and save consolidated training loss and validation metrics curves."""
    figure, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)
    # Plot evloution of the loss over epochs.
    plot_loss_evolution(axes[0], results_list, cfg=cfg)
    # Plot evolution of validation metrics (F1, Precision, Recall) over epochs.
    plot_validation_metrics_evolution(axes[1], results_list, cfg=cfg)
    # Styling and layout adjustments
    # Compute total training duration across all folds.
    total_seconds = sum(
        results.get("total_time_seconds", 0) for results in results_list
    )
    minutes, seconds = divmod(int(total_seconds), 60)
    duration_string = f"{minutes}m {seconds}s" if minutes > 0 else f"{seconds}s"
    # Add the title summarizing the model and training duration.
    figure.suptitle(
        f"Model Training Overview: '{model_name}' | Runtime: {duration_string}",
        fontsize=12.5,
        fontweight="semibold",
        color="#0F172A",
        y=1.02,
    )
    plt.tight_layout()
    # Save the figure to the specified output directory.
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / file_name
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.success(
        f"Saved consolidated training & metrics plot to {plot_path} successfully!"
    )


def train_all_folds(
    cfg: GLiNERConfig, logger: "loguru.Logger" = loguru.logger
) -> list[dict]:
    """Execute complete nested K-fold training pipeline from a GLiNERConfig object.

    Returns
    -------
    list[dict]
        List of training results for each fold, containing metrics and loss history.

    Raises
    ------
    RuntimeError
        If a fold process dies without returning its results.
    """
    # Setup output directory: one sub-directory per training seed.
    # Example: results/gliner/models/gliner2-base-v1-finetuned/seed_42
    output_dir = (
        Path(cfg.model.output_dir)
        / cfg.model.experiment_name
        / f"seed_{cfg.training.seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    # Create dataset from annotation files
    dataset, selected_annotation_paths, urls = build_train_dataset(
        annotations_dir_path=cfg.data.annotations_path,
        entity_descriptions=cfg.categories,
        max_tokens=cfg.data.max_tokens,
        overlap_tokens=cfg.data.overlap_tokens,
        logger=logger,
    )
    # Validate dataset.
    dataset.validate(raise_on_error=True)
    # K-fold nested CV directly on the full dataset
    folds = k_fold_split(
        dataset,
        selected_annotation_paths,
        urls,
        cfg,
        output_dir,
        logger,
    )
    # Train a separate model for each fold and collect results.
    # Using "spawn" context ensures that each fold runs in a fresh process,
    # preventing GPU memory accumulation and OOM errors across folds.
    # Doc: https://britishgeologicalsurvey.github.io/science/python-forking-vs-spawn/
    ctx = mp.get_context("spawn")
    all_results = []
    for fold_id, (train_data, val_data) in enumerate(folds, start=1):
        logger.info(f"Starting training of fold {fold_id}/{cfg.data.cv_folds}.")
        # Spawn a new process for the current fold.
        result_queue = ctx.Queue()
        # Execute training.
        process = ctx.Process(
            target=train_single_fold_process,
            args=(fold_id, cfg, train_data, val_data, output_dir, result_queue),
        )
        process.start()
        # Wait for the fold result, but stop if the fold process died
        # (e.g. CUDA OOM): get() alone would wait forever.
        results = None
        while results is None:
            try:
                results = result_queue.get(timeout=60)
            except queue.Empty:
                if not process.is_alive():
                    break
        process.join()
        # Stop with an error, so Snakemake does not mark training as done.
        if results is None:
            msg = f"Fold {fold_id} failed (exitcode {process.exitcode})."
            logger.error(msg)
            raise RuntimeError(msg)
        # Append results to the overall list for plotting.
        all_results.append(results)

    # Save training history in JSON format.
    save_training_history(all_results, output_dir, logger=logger)
    # Save training (Loss, F1, and Precision) curves across all folds.
    save_plot_training_curves(
        all_results, cfg.model.name, output_dir, logger=logger, cfg=cfg
    )
    return all_results


def main(
    config_path: str | Path,
    model_name: str | None = None,
    experiment_name: str | None = None,
    seed: int | None = None,
) -> None:
    """Train GLINER2 model using the specified training configuration file.

    Raises
    ------
    SystemExit
        If the configuration cannot be loaded, so that Snakemake sees the failure.
    """
    # Initialize logger.
    logger = create_logger(level="DEBUG")
    logger.info("Starting GLiNER finetuning process.")
    # Load config.
    cfg = load_config(
        config_path,
        logger=logger,
        model_name=model_name,
        experiment_name=experiment_name,
        seed=seed,
    )
    if not cfg:
        logger.error("Failed to load training configuration.")
        logger.error("Exiting training process.")
        # Exit with an error code, otherwise Snakemake marks training as done.
        raise SystemExit(1)
    # Execute the training pipeline.
    train_all_folds(cfg, logger=logger)


@click.command()
@click.option(
    "--config-path",
    type=click.Path(exists=True, dir_okay=False),
    help="Path to the training config YAML file.",
)
@click.option(
    "--model-name",
    default=None,
    help="Pretrained model to fine-tune (overrides model.name in the YAML).",
)
@click.option(
    "--experiment-name",
    default=None,
    help="Experiment name, used as output folder (overrides the YAML).",
)
@click.option(
    "--seed",
    type=int,
    default=None,
    help="Training seed (overrides training.seed in the YAML).",
)
def run_main_from_cli(
    config_path: str | Path,
    model_name: str | None,
    experiment_name: str | None,
    seed: int | None,
) -> None:
    """Run the main function with config path from CLI."""
    # Load .env (e.g. HF_TOKEN for authenticated Hugging Face downloads).
    load_dotenv()
    main(config_path, model_name, experiment_name, seed)


if __name__ == "__main__":
    run_main_from_cli()
