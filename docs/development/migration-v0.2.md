# Migration to the unified architecture

This release intentionally changes lower-level data APIs. The user-facing
`KINNetwork`, `KIFNetwork`, and `WatConNetwork` names remain.

## Interaction endpoints

Construct interactions with `Endpoint` values:

```python
from kinship import Endpoint, Interaction, InteractionType, MoleculeKind

interaction = Interaction(
    Endpoint(MoleculeKind.PROTEIN, "ARG", 42, "A", "sc"),
    Endpoint(MoleculeKind.NUCLEIC_ACID, "DG", 8, "B", "bs"),
    InteractionType.HBOND,
)
```

Use `interaction.endpoint1`, `interaction.endpoint2`, and `interaction.key`.
Residue numbers and node IDs come from the endpoint: `endpoint.number` and
`endpoint.node_id()`. `Endpoint.from_residue()` infers `MoleculeKind` when
building from residue-like fields.

## Contact results

Import the canonical class with `from kinship import ContactResult` (or
`from kinship.core import ContactResult`). Score observations are tied to
`InteractionKey`; use `canonical_scores`, `add_score_channel()`, and
`get_score_channel()`.

## Multiple inputs

Add each structure or trajectory with the network's `add_structure()` or
`add_trajectory()`, or run `ContactAnalyzer.analyze(topology, trajectory)`
and attach the result with `add_result()`.

## Networks

Network interaction and score properties are derived from
`network.results`, a mapping of source IDs to `ContactResult`. Add existing
results with `add_result()`, or build a network from one result with
`KINNetwork.from_result(result)`, `KIFNetwork.from_result(result,
target_values=...)`, or `WatConNetwork.from_result(result)`. KIN/KIF/WatCon convenience methods call the same
infrastructure. `InteractionNetwork` is the base of `KINNetwork`,
`KIFNetwork`, `WatConNetwork`, and `ProteinPathNetwork`.

## Conservation

Conservation is by identity (`analyze_conservation("identity")`), by
alignment column on an aligned `KINNetwork` (sequence alignment, or
`align(aligner="structure")` for a CE structural alignment), or by spatial
water site (`analyze_conservation("spatial")`).

## Visualization

Call `network.visualize(path)`. An aligned `KINNetwork` also needs `structure=`.
Every network now uses the same molecule-aware projection. KIN, KIF, and
WatCon `visualize()` return the paths written; their options are
keyword-only, and unknown ones raise `TypeError`. For a `ContactResult`, use
`write_dual_pymol("contacts.pml", interactions=result.interactions)` or
`export_interactions_to_pymol(result.interactions, "contacts.pml")`.

## Removed names

| Removed | Use instead |
|---------|-------------|
| `SequenceConservation`, `analyze_conservation("sequence")` | `kin.align()`, then `kin.find_conserved_interactions()` |
| `StructuralConservation`, `analyze_conservation("structural")` | `kin.align(aligner="structure")`, then `kin.find_conserved_interactions()` |
| `analyze_conservation("spatial_site")` | `analyze_conservation("spatial")` |
| `PreparationPipeline`, `InputSource`, `InputCollection`, `PreparedSource`, `PreparedDataset` | `add_structure()` / `add_trajectory()`, or `ContactAnalyzer.analyze()` |
| `kinship.preparation.mapping` (`SequenceMapping`, `StructuralMapping`, `IdentityMapping`, `SpatialMapping`, `CompositeMapping`) | `KINNetwork.align()`, `kinship.alignment.superpose()`, or a conservation strategy |
| `InteractionNetwork.prepare()`, `analyze_contacts()`, `ContactAnalyzer.analyze_collection()`, `ContactResultCollection` | One `analyze()` call per source; a network holds the results |
| `KINSHIPNetwork` (and its `set_scores`, `compare_to`, `merge_with`) | `kinship.core.InteractionNetwork` |
| `kinship.scoring` (`KIN_PRESET`, `KIF_PRESET`, `WATCON_PRESET`, `ScoreStrategy`) | Each network's own scorer |
| `kinship.alignment.structural` (`StructuralAligner`, `StructuralAlignmentResult`, `superposition_transform`, `superposition_transform_for_pairs`, `residue_correspondence`) | `kinship.alignment.superpose()` (`.rotation`, `.translation`, `.residues`, `.apply()`) and `fit()` |
| `export_network_to_pymol`, `export_full_network_to_pymol`, `export_contact_result_to_pymol`, `export_water_network_to_pymol` | `network.visualize()`, `write_dual_pymol()`, or `export_interactions_to_pymol()` |
| `export_conserved_network_to_pymol`, `KINNetwork.visualize(mode=..., min_structures=...)` | `kin.visualize(path, structure=..., min_conservation=...)`; `min_conservation=0.0` for every shared contact |
| `dual_pymol_paths` | The list returned by `write_dual_pymol()` |
| `kinship.contacts.network_convert` (`to_kin_network`, `to_kif_network`, `to_watcon_network`) and `ContactResult.to_kin_network()`, `to_kif_network()`, `to_watcon_network()` | `KINNetwork.from_result(result, name=None)`, `KIFNetwork.from_result(result, target_values=None, name=None)`, `WatConNetwork.from_result(result, name=None)` |
| `from kinship.contacts import InteractionType, ContactResult, save, load, DEFAULT_WATER_NAMES`, or detector classes | `from kinship import InteractionType, ContactResult`; `from kinship.core.serialization import save, load` (or `result.save()` / `ContactResult.load()`); `from kinship.core.endpoints import DEFAULT_WATER_NAMES`; `from kinship.contacts.detectors import ...` |
| Re-exports from `kinship.contacts.fast` | Import from the module that defines the name, for example `kinship.contacts.fast.trajectory` |
| `from kinship import X` for anything other than `ContactAnalyzer`, `ContactResult`, `Endpoint`, `Interaction`, `InteractionNetwork`, `InteractionType`, `KIFNetwork`, `KINNetwork`, `MoleculeKind`, `ProteinPathNetwork`, `WatConNetwork` | The subpackage that holds it: `kinship.analysis` (`RegressionAnalyzer`, `ClassificationAnalyzer`, `analyze_regression`, `analyze_classification`), `kinship.analysis.conservation` (`IdentityConservation`, ...), `kinship.visualization` (`export_*`, `subtract_networks`, `add_networks`, `intersect_networks`, `NetworkOperationResult`), `kinship.water` (`WaterSite`, `WaterSiteResult`), `kinship.ligand` (`LigandInteractionAnalyzer`, `APNetPredictor`, `SAPTComponents`) |
| `from kinship.watcon import WaterSite, WaterSiteResult` | `from kinship.water import WaterSite, WaterSiteResult` |
| `ProteinPathNetwork` `residues=` and `require=` (on `to_networkx`, `rank_nodes`, `classify_nodes`, `visualize`), `focused_interactions()`, and the `visualize` options `endpoints`, `min_hops`, `maximal_only`, `exclude_seeds` | `visualize(pairs=itertools.combinations(seeds, 2))` or `get_shortest_paths(a, b)` for how residues connect; `communication_profile(sinks=seeds)` for how the protein reaches them |
| `kinship.protein_path.shortest_paths` (`seed_pair_geodesics`, `seed_pair_shortest_paths`, `select_paths_for_pymol`, `shortest_path_via_node`, `shortest_paths_through_residues`, `shortest_path_subgraph_for_residues`) | `get_shortest_paths()` / `representative_pair_paths()`; `resolve_residue_nodes` is now in `kinship.protein_path.residues` |
| `kinship.protein_path.representative_paths` | `distal_paths`, or `communication_paths(sinks, path_mode="distal")` |

## Moved modules

| Old | New |
|-----|-----|
| `kinship.contacts.interaction_types` | `kinship.core.interaction_types` |
| `kinship.contacts.contact_result` | `kinship.core.contact_result` |
| `kinship.contacts.serialization` | `kinship.core.serialization` |
| `kinship.contacts.constants` | `kinship.core.constants` |
| `kinship.watcon.coordinates` | `kinship.water.coordinates` |
| `kinship.watcon.watcon_clustering` | `kinship.water.clustering` |
| `kinship.watcon.density` | `kinship.water.density` |
| `WaterSite`, `WaterSiteResult` (in `kinship.watcon.models`) | `kinship.water.models` |
| `abort_if_too_many_waters`, `water_molecule_count`, `inspect_water_trajectory` (in `kinship.contacts.fast.active_region`) | `kinship.water.limits` |
| `assign_ligand_trajectory_atoms` (in `kinship.contacts.contact_result`) | `kinship.watcon.ligand_atoms` |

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
- WatCon conserved residue–water edges match protein residues through the
  superposition pairing (`Superposition.residues`), so homologs and point
  mutants share edges; keys are in the reference structure's numbering.
  Unpaired residues are `("unaligned", structure, name, number, chain)`.
  `analyze_spatial_conservation(match_residues=False)` restores matching by
  name, number and chain.
- Superposition (`kinship.alignment.superpose`) pairs CA atoms by residue number only when the residue type agrees at 90%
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
- Fast trajectory contacts record the parts that formed them (`mc`, `sc`, or
  `wc` when several did). Every contact other than a hydrogen bond used to be
  `sc-sc`, and a hydrogen bond kept the parts of its last observation. Keys
  of fast results change accordingly, so results saved before this change
  do not match new ones contact for contact.
- The van der Waals detector counts a C-terminal `OXT` as main chain only;
  it was in both parts, so a contact through it alone was `wc`.
- `ContactResult.get_scores_for_contact()` takes `res1_part` and
  `res2_part`, and warns, listing the candidates, when several contacts
  match.

## Nucleic acids

- Every MDAnalysis nucleic-acid residue name, plus the AMBER RNA terminals
  (`A5`, `A3`, `AN`, ...), is registered with full atom roles. Names such as
  `DA5` or `RU` used to get van der Waals contacts only. Selections use the
  registry instead of MDAnalysis's `nucleic` keyword, so an unregistered
  nucleotide (a modified base) is left out with a warning.
- `basepair` needs at least two base–base hydrogen bonds (4.0 Å, 120°)
  instead of two polar atoms within 3.5 Å, so stacked neighbors are no
  longer reported as pairs. `basestacking` now checks the angle between the
  base planes, which it used to skip. Both report part `bs` instead of
  `"base"`.
- Nucleotide parts are `bb` (phosphate backbone: P, its oxygens, O5′, O3′),
  `su` (sugar: C1′–C5′, O4′, O2′), and `bs` (base), instead of protein's
  `mc` and `sc`. A van der Waals contact touching more than one part is `wc`.
- Hydrogen bonds between nucleotides that involve the sugar or backbone are
  reported as `hbond`; they were skipped. Ligand–nucleobase
  π–π and cation–π are detected; the warning that they were not is gone.
- `sequence_from_topology` returns a `StructureSequence` (`protein`,
  `nucleic`, `residue_map`) instead of a `(sequence, residue_map)` tuple.
  `KINNetwork.align()` aligns nucleic acid as its own block after the
  protein. Superposition anchors are protein CA and nucleic-acid C4′ atoms.
