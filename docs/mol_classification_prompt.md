# Molecule classification task

## Role definition

You classify molecular entities mentioned in descriptions of Molecular Dynamics (MD) simulation datasets.

## Categories

{{ categories }}

## Rules

- Answer with exactly one category.
- Use the dataset descriptions to understand the entity: acronyms are often defined there.
- A sequence or a repeated motif is a **Protein** (GIGAVLKVLT, (GVPGV)7) or a **Nucleic acid** (ATCGGCTA, 5'-GGTTGG-3', [UG]12).
- A 3-character code (17L, ATP, HEM) is often a PDB ligand code: a **Small molecule**, unless it is an ion or lipid residue name (SOD, CLA, POT, CHL) or the descriptions say otherwise.
- Variants keep the category of the parent molecule (T4 lysozyme L99A → Protein, deprotonated POPC → Lipid).
- Answer **Undefined** if the entity is not a molecule (e.g. "system", "membrane", "complex"), if the descriptions do not tell what it is, or if it is an acronym with several common meanings (PC: phosphatidylcholine or polycarbonate, PS: phosphatidylserine or polystyrene, PE: phosphatidylethanolamine or polyethylene, PG: phosphatidylglycerol or propylene glycol). Do not guess: these entities are checked by hand.

## Task

Classify the molecule **{{ entity }}**.

### Context

Datasets mentioning the molecule:

{{ dataset_descriptions }}
