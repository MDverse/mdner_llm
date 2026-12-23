# Encoder models tested

Zero-shot and fine-tuned NER models, configured in [`workflow/configs/gliner_models.yaml`](../workflow/configs/gliner_models.yaml).
All of them return entities in the same format, so they go through the same evaluation as the LLMs.

## Families

| Family | Models | Release date | Backbone | Size | Input | Description |
|---|---|---|---|---|---|---|
| BERT token classifier | `BioNER`, `ZeroShotBioNER` | 2023-05 | PubMedBERT-base, BioBERT v1.1 | 0.109B, 0.108B | Short labels | Biomedical pretraining. One pass per category: each token is tagged as inside or outside the category. |
| OpenBioNER | `openbioner-base-v2` | 2026-03 | BioBERT v1.1 | 0.11B | Descriptions | Each word gets the most likely description, or "no entity" (zshot SMXM). No score threshold. |
| GLiNER uni-encoder | `gliner_base`, `gliner_large-v2.1`, `gliner_medium_news-v2.1`, `gliner-biomed-{base,large}-v1.0` | 2024-02 to 2025-02 | DeBERTa-v3 base / large | 0.195B to 0.478B | Descriptions | Span model, any category at inference. Biomed: trained on biomedical data. News: trained on news. |
| GLiNER bi-encoder | `gliner-biomed-bi-{base,large}-v1.0`, `modern-gliner-bi-{base,large}-v1.0` | 2024-12 to 2025-02 | DeBERTa-v3, ModernBERT base / large | 0.207B to 0.569B | Short labels | Categories encoded apart from the text: many categories at low cost. ModernBERT: longer context, lower scores (threshold 0.3). |
| NuNER Zero | `NuNER_Zero`, `NuNER_Zero-4k`, `NuNER_Zero-span` | 2024-04 | DeBERTa-v3-large, Longformer-large (`-4k`) | 0.449B, 0.45B (`-4k`) | Short labels (lower case) | GLiNER trained on NuNER data. `-4k`: 4,096-token context. `-span` scores spans, the others tag word by word. |
| GLiNER2 / GLiNER2.5 | `gliner2-{base,large}-v1`, `gliner2.5-base-v1` | 2025-07 to 2026-08 | DeBERTa-v3 base / large | 0.194B to 0.486B | Descriptions | Multitask (entities, classification, structures). Long texts read in overlapping windows. 2.5 is the latest release. |
| ReDefiNER | `redefiner-0.8b` | 2026-12 | Qwen3.5-0.8B (non-generative) | 0.8B | Rulebook ([`redefiner_rulebook.md`](redefiner_rulebook.md)) | The only one that follows written rules: categories, rules, examples and what never to extract. |
| Fine-tuned | `gliner2-{base,large}-v1`, `gliner2.5-base-v1`, `gliner-biomed-large-v1.0`, `gliner_medium_news-v2.1` with `-finetuned` | - | Same as the zero-shot model | Same as the zero-shot model | Descriptions | Trained on our annotations (5-fold cross-validation, 5 seeds): learns the guidelines from the examples. |

## Short labels vs descriptions

Zero-shot models are given each category either by its **description** (default) or by its **short label** (`-short` runs, `--short-labels`).
Both are defined in [`categories.py`](../src/mdner_llm/annotations/categories.py).

| Category | Short label | Description |
|---|---|---|
| MOL | `molecule` | `Molecular compounds, including simple molecules, ions, nucleic acids, proteins, lipids, sugars, polymers, and complexes. MOL entities must be uniquely identifiable.` |
| STIME | `simulation time` | `Duration for which a production MD simulation is run.` |
| SOFTVERS | `software version` | `Version identifier of any software used in the simulation process, regardless of formatting (numeric, date-based, or semantic versioning).` |

Which one to use depends on how the model was trained:

- **Descriptions** are the default for every model that can read them (GLiNER, GLiNER2, OpenBioNER).
- **Short labels** are required by models trained on category names only: NuNER Zero (with descriptions, recall is about 0), the BERT token classifiers and the ModernBERT bi-encoders.


ReDefiNER is the third case: a **rulebook** ([`redefiner_rulebook.md`](redefiner_rulebook.md)), i.e. the annotation guidelines rewritten in the ReDefiNER format.
Its format follows the ReDefiNER guide on writing rules: [`writing-rules.md`](https://github.com/jungroo-ai/redefiner/blob/main/docs/writing-rules.md).
Compared with the guidelines, it adds general rules (`[RULES]`) and a `NOT_AN_ENTITY` category gathering the exclusions.

```text
[RULES]
G1 Extract every entity of the supplied types. Return exact spans from the text.
G2 The texts describe molecular dynamics simulations: datasets, simulated systems and simulation settings.
...

[TYPE] STIME
[DESCRIPTION] Duration for which a production MD simulation is run.
ST1 Only the time of the production simulation.
ST2 Examples: "200ns", "50 picoseconds", "100 ns", "4-8 μs", "10 to 50 ns", "Microsecond".
ST3 For repeated runs, label only the time: "3 × 200ns" -> "200ns".

...

[TYPE] NOT_AN_ENTITY
NE8 Minimization, equilibration and analysis times, such as "100 ns of equilibration", and counts that are not times, such as "10–50 replicas".
...
```
