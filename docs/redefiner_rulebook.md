[RULES]
G1 Extract every entity of the supplied types. Return exact spans from the text.
G2 The texts describe molecular dynamics simulations: datasets, simulated systems and simulation settings.
G3 A span never starts or ends with a space, a punctuation mark or a parenthesis.
G4 Keep each span as short as the entity: leave out generic words around it, such as "the", "software", "force field", "water model", "version", "release" or "temperature of".

[TYPE] MOL
[DESCRIPTION] Molecular compounds, including simple molecules, ions, nucleic acids, proteins, lipids, sugars, polymers, and complexes. MOL entities must be uniquely identifiable.
MO1 Examples: "sodium chloride", "ethanol", "ammonia", "Na⁺", "L-alanine", "POPC".
MO2 A molecule name has at least 2 characters.
MO3 Label singular and plural forms alike: "alkane" and "alkanes".
MO4 Label a chemical formula or an abbreviation apart from the full name: "coronavirus 2019-nCoV protease Mpro" -> "coronavirus 2019-nCoV protease", "Mpro".
MO5 Label amino acid and nucleic acid sequences.
MO6 Label database identifiers of molecules, such as PDB and UniProt IDs: "2RH1", "Q29537".
MO7 Label each component of a complex or mixture apart, without connectors or assembly words: "TLR4/MD-2 complex" -> "TLR4", "MD-2".

[TYPE] FFM
[DESCRIPTION] Any force field or molecular model used to describe interatomic or intermolecular interactions, including all-atom force fields, coarse-grained models, and solvent/water models. Both the name and, when available, the version are annotated.
FF1 Examples: "CHARMM36", "CHARMM C36m", "AMBER99SB", "GROMOS53a6", "GROMOS96 43A1", "Poger GROMOS 53A6_L".
FF2 The span keeps the version of the force field: "charmm36 (v. june 2015)".
FF3 Label water and solvent models: "TIP3P", "SPC/E".
FF4 A force field written right before a water or solvent model is one span: "CHARMM TIP3P water model" -> "CHARMM TIP3P".
FF5 Leave out the generic words: "TIP3P water" -> "TIP3P"; "the CHARMM36 force field" -> "CHARMM36".

[TYPE] SOFTNAME
[DESCRIPTION] Name of any software used for simulation, visualization, or analysis, including packages for MD, modeling, trajectory processing, and other computational tasks in the simulation workflow.
SN1 Examples: "GROMACS", "VMD", "NAMD", "PyMOL", "PLUMED", "COLVAR", "CHARMM-Gui", "Jupyter", "Autodock", "CHARMM", "AMBER22".
SN2 Generic words stay out of the span unless they are part of the official name: "GROMACS software" -> "GROMACS".

[TYPE] SOFTVERS
[DESCRIPTION] Version identifier of any software used in the simulation process, regardless of formatting (numeric, date-based, or semantic versioning).
SV1 A software version follows the name of its software.
SV2 Examples: "v5.0", "2020.4", "5.1.4".
SV3 Keep the numeric and symbolic parts, prefixes and suffixes: "1.2.3-beta", "v5.1.2".
SV4 Leave out the words around the version: "release 2023.1" -> "2023.1"; "software (v. 2016.4)" -> "v. 2016.4".

[TYPE] STEMP
[DESCRIPTION] Thermal conditions under which a simulation is conducted, including any explicitly stated temperature value, with or without units.
TE1 Only temperatures that set or control the simulation conditions.
TE2 Examples: "300K", "500 degrees Celsius", "room temperature", "body temperature".
TE3 The unit is optional when the context shows that the number is the simulation temperature: "simulated at 298" -> "298".
TE4 Leave out the words around the value: "a temperature of 310 K" -> "310 K"; "heated to 350 K" -> "350 K".

[TYPE] STIME
[DESCRIPTION] Duration for which a production MD simulation is run.
ST1 Only the time of the production simulation.
ST2 Examples: "200ns", "50 picoseconds", "100 ns", "4-8 μs", "10 to 50 ns", "Microsecond".
ST3 For repeated runs, label only the time: "3 × 200ns" -> "200ns".

[TYPE] NOT_AN_ENTITY
NE1 Generic words for molecules: "protein", "proteins", "lipid", "lipids", "phospholipid", "DNA", "RNA", "sugar", "water", "ions", "compounds", "binding protein", "ions in solvent".
NE2 Residues of a molecule, such as "Lys-353".
NE3 Isolated chemical elements, atoms and chemical groups: "carbon", "hydrogen", "selenium", "Se", "Te", "H", "methylene".
NE4 Generic words for force fields and models alone: "force field", "model", "the force field".
NE5 Generic words for software alone: "software", "tool", "program", "the simulation software".
NE6 Algorithms such as "SHAKE" and "RESP", programming languages such as "Python", "C++" and "Fortran", and computers such as "Anton".
NE7 Vague versions such as "latest version".
NE8 Minimization, equilibration and analysis times, such as "100 ns of equilibration", and counts that are not times, such as "10–50 replicas".
NE9 Vague durations: "several hours of computation", "long simulations".
NE10 Temperatures measured or reported as results, not set for the simulation: "measured as a function of temperature 293.15–313.15 K", "temperature of fusion 70°C".
NE11 Vague temperatures: "heated up", "at low temperature".

[RULES]
C1 The version written with a force field is part of the FFM span, never a SOFTVERS.
