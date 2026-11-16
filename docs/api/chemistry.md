# API Reference: Chemistry and Preparation

Residue chemistry used by the detectors, custom residues, ligand perception,
and input preparation. To add a non-standard residue, edit
`kinship/chemistry/custom_residues.py`; see
[Preparing your system](../getting-started/preparing-inputs.md#non-standard-residues).

## CustomResidue

::: kinship.chemistry.residue_spec.CustomResidue
    options:
      show_source: true

## Chemistry registry

::: kinship.chemistry.registry.ResidueChemistry
    options:
      show_source: true

::: kinship.chemistry.registry.ChemistryRegistry
    options:
      show_source: true

## Ligand perception

::: kinship.chemistry.ligand.perceive_ligand
    options:
      show_source: true

::: kinship.chemistry.ligand.perceive_ligands
    options:
      show_source: true

## Preparation

Chain IDs and prepped coordinate files, as contact analysis writes them.

::: kinship.preparation.prep_topology.labelled_universe
    options:
      show_source: true

::: kinship.preparation.prep_topology.coordinate_file
    options:
      show_source: true

::: kinship.preparation.prep_topology.assign_chain_ids
    options:
      show_source: true

::: kinship.preparation.prep_topology.needs_chain_assignment
    options:
      show_source: true
