# How molecules are classified?

The script [classify_molecules.py](../src/mdner_llm/normalization/classify_molecules.py) gives one category to each molecule entity (`MOL`) of the annotated datasets, and looks for its ID in ChEBI or PubChem. Results are saved in a JSON database.

**Categories:** `Protein`, `Lipid`, `Small molecule`, `Ion`, `Material and polymer`, `Carbohydrate`, `Nucleic acid`, `Gas, aerosol`, `PDB ID`, `Undefined`. Their definitions are in [molecule_category.py](../src/mdner_llm/models/molecule_category.py).

Here is the flowchart of the classification process:
```mermaid
flowchart TD
    A["<b>`MOL` entity to classify</b><br/>Examples: 'Lysozymes', '6LU7', 'P01116', 'Cholesterol','GIGAVLKVLTTGLPALISWIKRKRQQ'"]
    A --> B["<b>1. Normalize (case-sensitive)</b><br/>lowercase only if just the 1st letter is uppercase<br/>'Lysozymes' → 'lysozymes'<br/>'POPC' → 'POPC'"]
    B --> C["<b>2. Load database</b>"]

    C --> D{"<b>3. In database?</b><br/>exact name or name + 's'"}
    D -- "Yes:<br/> 'lysozyme'" --> D1["Assign existing category<br/>lysozymes → Protein"]

    D -- No --> E{"<b>4. Regex</b>"}
    E -- "PDB ID:<br/> '6LU7'" --> E1["Check with PDB API → save to DB"]
    E -- "UniProt ID:<br/> 'P01116'" --> E2["Check with UniProt API → save to DB"]
    E -- "No match:<br/> 'cholesterol'" --> F
    E -- "Sequence:<br/> 'GIG…QQ'" --> F

    F["<b>5. Ask an LLM or Jev</b><br/>classifies sequences + unmatched names with context (dataset descriptions)"]
    F --> G

    G{"<b>6. Category?</b><br/>Protein, Nucleic acid<br/>Lipid, Small molecule, Ion<br/>Carbohydrate, Material and polymer,<br/>Gas, aerosol, Undefined"}
    G -- "Protein / Nucleic Acid / Undefined" --> G1["Save to DB"]
    G -- "Lipid, Small molecule, Ion,<br/>Carbohydrate, Material and polymer,<br/>Gas, aerosol" --> H
    G -. "Sequence classified as<br/>neither Protein nor Nucleic acid" .- W1["⚠ Warning: inconsistent category"]
    W1 --> M["Manual curation"]

    H["<b>7. Identification</b><br/>query ChEBI / PubChem → add ID → save to DB"]

    %% ---------- JSON examples ----------
    J1["name: '6LU7'<br/>category: 'PDB ID'<br/>curation: ['PDB']<br/>date: '2026-11-30T19:29:14'"]
    J2["name: 'P00698'<br/>category: 'Protein'<br/>curation: ['UniProt']<br/>date: '2026-11-30T19:29:14'"]
    J3["name: 'GIGAV…RQQ'<br/>category: 'Protein'<br/>curation: ['REGEX', 'LLM']<br/>model_name: 'openai/gpt-6.1-terra'<br/>date: '2026-11-30T19:29:14'"]
    J4["name: 'cholesterol'<br/>category: 'Lipid'<br/>curation: ['LLM', 'ChEBI']<br/>chebi_id: 'CHEBI:16113'<br/>model_name: 'openai/gpt-6.1-terra'<br/>date: '2026-11-30T19:29:14'"]

    E1 -.- J1
    E2 -.- J2
    G1 -.- J3
    H -.- J4

    classDef step fill:#e8f1ff,stroke:#3b6fd8,color:#0b2a66
    classDef dec fill:#fff4e0,stroke:#d08a00,color:#5a3a00
    classDef out fill:#e9f8ee,stroke:#2e9b57,color:#0f4426
    classDef warn fill:#fdecea,stroke:#c0392b,color:#5a1a12
    classDef json fill:#f6f8fa,stroke:#8c959f,stroke-dasharray:4 3,color:#24292f,font-family:monospace,font-size:12px
    class A,B,C,F,H step
    class D,E,G dec
    class D1,E1,E2,G1 out
    class W1,M warn
    class J1,J2,J3,J4 json
```

## Usage

To characterize the molecules in our groundtruth annotations, two kinds of classifiers are available, chosen with `--model` (see [4. LLM or Jev](#4-llm-or-jev)):

| Classifier | `--model` | Answer | Speed |
|---|---|---|---|
| LLM | Any chat model of [OpenRouter](https://openrouter.ai/models) | One category, and a justification (written in the log) | Depends on the model |
| Jev | [Jev](https://openrouter.ai/docs/guides/community/jev) (`typesafe/jev-*`, e.g. `typesafe/jev-1.16`), a small decision model also available on [OpenRouter](https://openrouter.ai/models?q=jev) | Probability of "yes" for each category: the most probable one is kept | About 40x to 200x faster than an LLM |

With an LLM, run:

```sh
uv run classify-molecules \
    --annotations-path data/groundtruth \
    --db data/normalization/molecule_names_registry_llm.json \
    --model openai/gpt-6.1-terra \
    --prompt-path docs/mol_classification_prompt.md
```

With Jev, run:

```sh
uv run classify-molecules \
    --annotations-path data/groundtruth \
    --db data/normalization/molecule_names_registry_jev.json \
    --model typesafe/jev-1.16
```

> [!NOTE]
> - `OPENROUTER_API_KEY` must be in the `.env` file.
> - `--prompt-path` changes the [prompt template](mol_classification_prompt.md) (LLM only, Jev does not use it).
> - The log is written in `logs/molecule_classification/<annotations-path>_<timestamp>` (e.g. `logs/molecule_classification/groundtruth_2026-12-02.log`).

### Output

Each molecule is one entry of the JSON database. For example:

```json
{
  "name": "cholesterol",
  "category": "Lipid",
  "curation": ["LLM", "Chebi"],
  "model_name": "openai/gpt-6.1-terra",
  "chebi_id": "CHEBI:16113",
  "date": "2026-11-30T19:29:14"
}
```

```json
{
  "name": "P01116",
  "category": "Protein",
  "curation": ["Uniprot"],
  "model_name": "openai/gpt-6.1-terra",
  "date": "2026-11-30T19:29:20"
}
```

```json
{
  "name": "5'-GGTTGG-3'",
  "category": "Nucleic acid",
  "curation": ["REGEX", "LLM"],
  "model_name": "openai/gpt-6.1-terra",
  "date": "2026-11-30T19:29:30"
}
```

A field is only written when it is known. `curation` tells how the molecule was classified and identified:

| `curation` | Meaning | Field filled |
|---|---|---|
| `PDB` | The name is a PDB ID found in the [RCSB PDB](https://www.rcsb.org/) | |
| `Uniprot` | The name is a UniProt ID found in [UniProt](https://www.uniprot.org/) | |
| `REGEX` | The name is a sequence (always with `LLM` or `Jev`) | `model_name` |
| `LLM` | Category given by the LLM | `model_name` |
| `Jev` | Category given by Jev | `model_name` |
| `Chebi` | Name found in [ChEBI](https://www.ebi.ac.uk/chebi/) | `chebi_id` |
| `Pubchem` | Name found in [PubChem](https://pubchem.ncbi.nlm.nih.gov/) | `pubchem_id`, and `chebi_id` if PubChem links one |
| `manual` | Corrected by hand | |

## How it works

### 1. Normalize molecule name

**Why?** The same molecule can be written in several ways. Without normalization, it is counted and classified several times. In our datasets, `TARP γ-7` and `TARP gamma-7` are the same entity.

Each name goes through two steps: first it is cleaned, then it is normalized.

#### Cleaning: [`clean_text`](../src/mdner_llm/common.py)

It removes the differences in how characters are written, without changing the name itself:

| What `clean_text` does | Before | After |
|---|---|---|
| Apply NFKC (see below) | `Na⁺`, `RKIRRKFKK-NH₂` | `Na+`, `RKIRRKFKK-NH2` |
| Replace special dashes | `sars‑cov‑2` | `sars-cov-2` |
| Replace curly quotes | `5’-GCG-3’` | `5'-GCG-3'` |
| Remove extra spaces | `sodium   chloride ` | `sodium chloride` |

**What is NFKC?** It is a [standard Unicode form](https://apxml.com/courses/how-to-build-a-large-language-model/chapter-7-data-cleaning-preprocessing-pipelines/text-normalization-methods) that replaces different ways to write the same character by a single one:

| What NFKC replaces | Before | After |
|---|---|---|
| Subscripts and superscripts | `O₃`, `Ca²⁺` | `O3`, `Ca2+` |
| Special spaces | `sodium chloride` (non-breaking space) | `sodium chloride` (normal space) |
| Joined letters (ligatures) | `ﬁbrin` (one character for `fi`) | `fibrin` |
| Wide letters | `ＮａＣｌ` | `NaCl` |
| Special symbols and numbers | `Ⅱ`, `…`, `™` | `II`, `...`, `TM` |
| Letter + separate accent | `e` + `´` (2 characters) | `é` (1 character) |
| Twin characters | `µ` (micro sign) | `μ` (Greek letter) |

#### Normalizing: [`normalize_molecule_name`](../src/mdner_llm/normalization/classify_molecules.py)

Isolated Greek letters are written in full (`β-amylase` → `beta-amylase`). Then, the name is lowercased only if each of its words is lowercase or just capitalized. Other names are kept as they are:

| Before | After | Why |
|---|---|---|
| `Cholesterol` | `cholesterol` | Capital letter only because of the start of a sentence |
| `Lysozymes` | `lysozymes` | Same |
| `Villin Headpiece` | `villin headpiece` | Same, for each word |
| `POPC` | `POPC` | Acronym |
| `CaCl2` | `CaCl2` | Chemical formula |

**Why not lowercase everything?** The case carries meaning in chemistry: `CO` (carbon monoxide) and `Co` (cobalt) are two different molecules. Lowercasing everything would merge them.

#### Limits

- **Plurals are kept:** `lysozymes` and `lysozyme` stay two names. When the database is searched, a plural is found with its singular (`lysozymes` with `lysozyme`), but not the opposite.
- **Other case differences are kept:** `n-Octacosane` and `N-octacosane` stay two names, because a single uppercase letter can carry meaning.

These duplicates are merged by hand during the [manual review](#manual-review).

### 2. Already in the database?

A molecule is found if its name is a name of the database, or that name + `s` (`lysozymes` is found with `lysozyme`). It keeps its category and is never changed again: this also protects the molecules fixed by hand (`manual`).

### 3. Regex for IDs

| Type | Example | Category |
|---|---|---|
| PDB ID | `6LU7` (not `1000`: only digits) | `PDB ID` |
| UniProt ID | `P01116`, `P01116-2` (isoform) | `Protein` |

A name can have the right shape by chance, so the ID must also exist in the PDB or UniProt API. If the API is unreachable, the molecule is **skipped** and classified at the next run: an ID must not be sent to the LLM.

### 4. LLM or Jev

All the other molecule names go to the model given by `--model`. Any `typesafe/jev*` model is Jev, any other is an LLM.

#### LLM

All the other molecule names go to the LLM, with the text of at most 5 datasets that mention them as a **context** (to keep the prompt short). The answer must follow the schema [`MoleculeCategory`](../src/mdner_llm/models/molecule_category.py): a `justification` first (so the LLM reasons before choosing), then a `category`. [Instructor](https://python.useinstructor.com/) asks again up to 3 times if the answer is invalid. If the LLM or the API still fails, the molecule is not saved and is classified again at the next run.

The prompt asks for `Undefined` when the entity is not a molecule, when the descriptions are not enough, or when it is an **acronym with several meanings** (`PC`: phosphatidylcholine or polycarbonate). The database keeps one category per name for all the datasets, so the LLM must not choose from one context only.

#### Jev

[Jev](https://openrouter.ai/typesafe/jev-1.14) is a **decision model**, not a chat model: it does not write text, it gives a probability to each category and returns the most probable one. It is called with the [OpenRouter Decisions API](https://openrouter.ai/docs/guides/features/decisions) (one `choice` question). The options are the categories of [`CATEGORY_DEFINITIONS`](../src/mdner_llm/models/molecule_category.py) with their definitions, and the context is the same as for the LLM (at most 5 dataset descriptions).

Example of answer for `POPC`:

```json
{"type": "choice", "choice": "Lipid", "confidence": 1,
 "probabilities": {"Protein": 0, "Lipid": 1, "Small molecule": 0, "Ion": 0, "...": 0}}
```

The probabilities are written in the log (`DEBUG`), like the justification of the LLM. As for the LLM, if the API fails or Jev refuses to answer, the molecule is not saved and is classified again at the next run. Jev is faster and cheaper than an LLM (8 molecules: 4 s instead of 13 s with `google/gemma-4-31b-it`, $0.042 per million input tokens), but gives no justification.

### 5. Regex for Sequences (checked also by the model)

Sequences are recognized by regex, but their category is still given by the LLM. The regex is only used to check it.

**Why not trust the regex alone?** A regex only sees the letters, not the meaning:

- **Nucleic acid or protein?** `A`, `C`, `G`, `T` are both nucleotides and amino acids. `GCATGCATG` matches the nucleic acid regex, but it can be a peptide (Gly-Cys-Ala-Thr…). Only the dataset text tells which one it is.
- **Not a sequence at all:** a long name in upper case can match by chance (a code, an acronym).

The model has the descriptions of the datasets, so it decides. The regex is still a useful safety net: a sequence can only be `Protein` or `Nucleic acid`, so an LLM answer like `Small molecule` for `RKIRRKFKK-NH2` is surely wrong.

The regexes:

| Type | Example |
|---|---|
| Nucleic acid | `5'-GGTTGG-3'`, `[UG]12`, 9+ nucleotides (`ATCGGCTA…`) |
| Protein | 9+ amino acids in upper case (`RKIRRKFKK-NH2`), `(GVPGV)7` |

- **9+ letters:** shorter names are often acronyms made of amino acid letters (`DPPC`, `EGFR`).
- **Upper case for peptides:** common words use only amino acid letters (`palmitate`).
- **Nucleic acids are tested first:** `A`, `C`, `G`, `T` are also amino acids.

If the LLM disagrees with the regex, the molecule is saved with the LLM category, and the log shows a **warning** (`Protein` ↔ `Nucleic acid`: the regex may be wrong) or an **error** (any other category: impossible for a sequence).

### 6. Identification

Only for the categories other than `Protein` and `Nucleic acid`: a protein name has one entry per species, and short names match other chemicals (`PAH`, `T4`).

1. **ChEBI:** the name must be exactly the label or a synonym of a ChEBI term (case included). Terms whose label is a role (`inhibitor`, `agonist`, `antagonist`, `agent`, `activator`, `blocker`, `substrate`, `derivative`) are ignored.
2. **Else PubChem:** first compound with this name. Its ChEBI ID is also kept if PubChem links **exactly one**.

### 7. Save

- **After each new molecule**, so nothing is lost if the script stops.
- **`Undefined` molecules are saved too**, with a warning for manual review.
- **Failed model calls are not saved** (API error, or Jev refuses to answer): the molecule is classified again at the next run.


## Manual review

The log gives what to check:

- `WARNING`: `Undefined` molecules (with the dataset URL in `DEBUG`), and sequences classified differently from their regex.
- `ERROR`: sequences classified in a non-sequence category and for unreachable PDB/Uniprot APIs.
- `DEBUG`: the justification of the LLM, or the probabilities of Jev, for each molecule.
- At the end: number of molecules added, per source (`LLM`, `Jev`, `PDB`, `Uniprot`, `REGEX`) and per category.

To fix a molecule, edit the JSON and add `"manual"` to its `curation`.

## Known limits

- **Ions without charge:** authors write `Na` or `Cl` for Na⁺ and Cl⁻, but ChEBI gives the neutral atom (`Na` → [CHEBI:26708](https://www.ebi.ac.uk/chebi/CHEBI:26708) instead of [CHEBI:29101](https://www.ebi.ac.uk/chebi/CHEBI:29101)).
- **Duplicates:** plurals and case variants are not merged automatically (see [Step 0](#step-0-normalization-of-the-mol-entities)).
