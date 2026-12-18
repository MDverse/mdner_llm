"""Categories of the MOL entities, and the answer expected from the LLM."""

from typing import Literal

from pydantic import BaseModel, Field

# Definition of each category that the LLM can choose, given in its prompt.
CATEGORY_DEFINITIONS = {
    "Protein": (
        "proteins, enzymes, receptors, antibodies, peptides (including lipopeptides), "
        "protein complexes or domains, viral proteins and capsids, "
        "amino acid sequences (e.g. RKIRRKFKK) or repeated motifs (e.g. (GVPGV)7)"
    ),
    "Lipid": "lipids, fatty acids, phospholipids, sterols, lipid acronyms (POPC)",
    "Small molecule": "drugs, ligands, inhibitors, solvents, organic compounds",
    "Ion": "ions and salts (Na+, CaCl2, ammonium salts)",
    "Material, polymer": (
        "polymers, copolymers, surfaces, crystals, zeolites, nanomaterials, hydrates"
    ),
    "Carbohydrate": "sugars, mono/oligo/polysaccharides, glycans",
    "Nucleic acid": (
        "DNA, RNA, oligonucleotides, G-quadruplexes, aptamers, "
        "nucleotide sequences (e.g. 5'-GGTTGG-3') or repeated motifs (e.g. [UG]12)"
    ),
    "Gas, aerosol": "gases and aerosols (air, atmospheric aerosols)",
    "Undefined": "not a molecule, or not enough information",
}


class MoleculeCategory(BaseModel):
    """Category of a molecular entity, as answered by the LLM."""

    justification: str = Field(
        ..., description="One sentence explaining the choice, using the context."
    )
    category: Literal[
        "Protein",
        "Lipid",
        "Small molecule",
        "Ion",
        "Material, polymer",
        "Carbohydrate",
        "Nucleic acid",
        "Gas, aerosol",
        "Undefined",
    ] = Field(..., description="Category of the entity, 'Undefined' if unsure.")
