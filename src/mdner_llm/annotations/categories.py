"""Module for defining entity categories."""

CATEGORIES = {
    "MOL": (
        "Molecular compounds, including simple molecules, ions, nucleic acids,"
        " proteins, lipids, sugars, polymers, and complexes. MOL entities must"
        " be uniquely identifiable."
    ),
    "FFM": (
        "Any force field or molecular model used to describe interatomic or"
        " intermolecular interactions, including all-atom force fields,"
        " coarse-grained models, and solvent/water models. Both the name and,"
        " when available, the version are annotated."
    ),
    "SOFTNAME": (
        "Name of any software used for simulation, visualization, or analysis,"
        " including packages for MD, modeling, trajectory processing, and"
        " other computational tasks in the simulation workflow."
    ),
    "SOFTVERS": (
        "Version identifier of any software used in the simulation process,"
        " regardless of formatting (numeric, date-based, or semantic"
        " versioning)."
    ),
    "STEMP": (
        "Thermal conditions under which a simulation is conducted, including"
        " any explicitly stated temperature value, with or without units."
    ),
    "STIME": "Duration for which a production MD simulation is run.",
}

BLACKLIST = {
    "MOL": {
        "dna",
        "ion",
        "ions",
        "ligand",
        "ligands",
        "lipid",
        "lipids",
        "membrane",
        "protein",
        "proteins",
        "rna",
        "salt",
        "water",
        "waters",
    },
    "SOFTNAME": {"software", "tool", "unknown"},
    "SOFTVERS": {"version"},
    "FFM": {"ffm", "forcefield"},
    "STIME": {"duration", "time"},
    "STEMP": {"temp", "temperature"},
}

# Short entity type names, used instead of the category descriptions
# for models trained on short labels (e.g. bi-encoders, NuNER Zero).
SHORT_LABELS = {
    "MOL": "molecule",
    "FFM": "force field or model",
    "SOFTNAME": "software name",
    "SOFTVERS": "software version",
    "STEMP": "simulation temperature",
    "STIME": "simulation time",
}

# Titles of the figures with one panel per category, in the order of CATEGORIES.
CATEGORY_TITLES = {
    "MOL": "Molecule name (MOL)",
    "FFM": "Force field and model (FFM)",
    "SOFTNAME": "Software name (SOFTNAME)",
    "SOFTVERS": "Software version (SOFTVERS)",
    "STEMP": "Simulation temperature (STEMP)",
    "STIME": "Simulation time (STIME)",
}
