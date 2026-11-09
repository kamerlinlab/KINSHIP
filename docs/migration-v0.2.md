# Migration to the unified architecture

This release intentionally changes lower-level data APIs. The user-facing
`KINNetwork`, `KIFNetwork`, and `WatConNetwork` names remain.

## Interaction endpoints

Construct interactions with `Endpoint` values:

```python
from kinship import Endpoint, Interaction, InteractionType, MoleculeKind

interaction = Interaction(
    Endpoint(MoleculeKind.PROTEIN, "ARG", 42, "A", "sidechain"),
    Endpoint(MoleculeKind.NUCLEIC_ACID, "DG", 8, "B", "base"),
    InteractionType.HBOND,
)
```

Use `interaction.endpoint1`, `interaction.endpoint2`, and `interaction.key`.
Residue numbers and node IDs come from the endpoint: `endpoint.number` and
`endpoint.node_id()`. `Endpoint.from_residue()` infers `MoleculeKind` when
building from residue-like fields.

## Contact results

Import the canonical class from `kinship.contacts.contact_result` or the public
`kinship.contacts` package. Score observations are tied to
`InteractionKey`; use `canonical_scores`, `add_score_channel()`, and
`get_score_channel()`.

## Multiple inputs

Use `InputSource` and `InputCollection`, then either call
`PreparationPipeline.prepare()` explicitly or pass the collection to a
network's `analyze_contacts()` method.

## Networks

Network interaction and score properties are derived from
`network.results`, a mapping of source IDs to `ContactResult`. Add existing
results with `add_result()`. KIN/KIF/WatCon convenience methods call the same
infrastructure.

## Conservation

Replace ambiguous “shared network” selection with an explicit strategy:
identity, sequence/MSA, structural, or spatial site. Existing KIN MSA and
WatCon spatial workflows are represented by `SequenceConservation` and
`SpatialSiteConservation`.

## Visualization

Call `network.visualize(path)`. An aligned `KINNetwork` also needs `structure=`.
Every network now uses the same molecule-aware projection.

## Ligands, waters, and score columns

- `ContactAnalyzer.analyze(ca_only=...)` was removed and raises `TypeError`.
  Ligands are analyzed only when named: `analyze(..., ligands=["ATP"])`.
  Residues that are not protein, nucleic acid, water, or a named ligand are
  left out with a warning.
- `ContactAnalyzer.analyze_complex()` and
  `LigandInteractionResult.to_interaction_network()` were removed. Run
  `LigandInteractionAnalyzer` yourself and merge
  `result.to_contact_result()` into a geometric result.
- `to_contact_result(ligand_resnum=..., ligand_chain=...)` is now
  `to_contact_result(min_energy=-0.5, ligand_residue=None)`. The ligand
  endpoint is the analyzed residue; contact atoms are in `metadata`; energies
  are the `"sapt_energy"` score channel.
- Named ligand endpoints have kind `ligand` and part `whole`.
- The water shell is every water within `water_shell_radius` of a protein,
  nucleic-acid, or named-ligand atom (it was a sphere around the protein
  center). Custom `water_names` are used by every detector and by WatCon.
- Fix periodic boundaries before analysis: molecules must be whole on every
  frame. Split molecules are not detected and give wrong contacts.
- Score columns are named by interaction token in every path.
  `filter_by_occupancy` and `filter_by_type` match columns by position.
- `KIFNetwork.calculate_residue_importance()` keys residues by
  `NAME-NUM-CHAIN`.
- `WatConNetwork` edge counts gain a `"water-ligand"` category.
- Fast trajectory analysis raises `ValueError` when two named ligands share a
  residue number (for example one ATP 401 in each chain).
- PyMOL ligand centers are named `lig_NAME_NUM_CHAIN` and select the chain, so
  load the prepped file when KINSHIP assigned chains.
- In an aligned KIN, a ligand copy outside the structure's main chain has
  position `("ligand", label, chain)`; `SharedContact` gains `pdb_chains`.
- Prepped PQR files keep 4-letter residue names (they were cut to 3).
- Fast clustered water mode now keeps protein, nucleic-acid, and ligand
  contacts with each other, as individual mode does; it used to keep only
  water-site contacts plus π contacts. `water_contacts_only=True` drops
  them in both fast modes (it was ignored there). π and cation–π contacts
  are kept only between analyzed solute residues.
- `active_region` now limits the waters only. Protein, nucleic-acid, and
  ligand contacts with each other cover the whole system (they were limited
  to atoms inside the region). `active_region_selections()` returns
  `(water, hbond)` selections and `solute_heavy_selection()` no longer takes
  a region.
- `WatConNetwork.add_structure` takes `water_contacts_only` (default False,
  every contact). A single structure used to keep only water contacts.
- Single-frame and detailed analysis find water contacts by heavy-atom
  distance when the waters have no hydrogens, alongside the other contacts.
- `KINNetwork.align()` reads sequences with MDAnalysis (any topology). Two
  structures get a pairwise BLOSUM62 alignment with free end gaps; three or
  more use MUSCLE (also found next to the running Python). `aligner="muscle"`
  uses MUSCLE for two structures. It takes `selections=`.
  `KINNetwork.compare()` lists contacts side by side; `SharedContact` gains
  `pdb_names` and `occupancies`, and its type is the most frequent
  interaction on those positions. `subtract()` reads coordinates from the
  prepped file when a topology has none and superposes by MSA column.
- Aligned residues are identified by chain and number. Residue maps from
  `sequence_from_topology` are `(name, number, chain)`; maps without the
  chain still work when no number repeats. `ResidueMapper.column`,
  `map_residue` and `residue_name` take `chain=`, and a number in more
  than one aligned chain needs it. KIN leaves out contacts with residues in
  chains that were not aligned (they used to borrow the aligned chain's
  columns), projects each residue onto its own chain, and superposes
  `subtract()` on the aligned chain. `MSAAligner.align` runs MUSCLE's
  `-align` (its `super3` argument is now `super5=False`).
  `SequenceMapping` reads residue maps from each topology and takes
  `chain=` and `aligner=`.
- WatCon conserved residue–water edges match protein residues through the
  superposition pairing (`residue_correspondence`), so homologs and point
  mutants share edges; keys are in the reference structure's numbering.
  Unpaired residues are `("unaligned", structure, name, number, chain)`.
  `analyze_spatial_conservation(match_residues=False)` restores matching by
  name, number and chain.
- Superposition (`superposition_transform`, `StructuralAligner`, WatCon)
  pairs CA atoms by residue number only when the residue type agrees at 90%
  of the shared numbers, as for the same protein with point mutations or
  missing residues. Otherwise, as for homologs whose numbers overlap, it
  pairs them by the same BLOSUM62 alignment. It used to pair by number
  whenever 3 numbers were shared, and its sequence fallback used
  Biopython's default scoring, where every gap is free.
- PyMOL interaction scripts put water contacts (named `water_interaction*`)
  and water-site spheres in a `Water_Interactions` group and the rest in
  `Solute_Interactions`, both inside `All_Interactions`.
- `ProteinPathNetwork.from_structure`/`from_network`/`from_kin` take
  `ligands=` to add ligand nodes, which are never ranked. Without it, contacts
  with ligands are left out with a warning.
