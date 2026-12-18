# Contacts module architecture

`kinship.contacts` turns a structure or trajectory into one
[`ContactResult`](architecture.md#contactresult). Everything downstream (KIN,
KIF, WatCon, PPN, network operations) reads that result. This page
describes how the module is laid out and how one `analyze()` call runs.

## Files

```
kinship/contacts/
├── contact_analyzer.py   ContactAnalyzer: setup, mode choice, single-frame and detailed paths
├── options.py            AnalysisOptions: every analyze() option, and warnings for unused ones
├── selections.py         Which residues are analyzed: macromolecule, named ligands, waters
├── trajectory_run.py     Shared by both trajectory paths: scratch folder, water density sites,
│                         frame blocks, worker processes
├── scorers.py            BinaryScorer, SigmoidScorer, get_scorer()
├── hydrogen_utils.py     require_hydrogens(), hydrogens bonded to a donor
├── geometry_utils.py     Angle helpers for the π detectors
├── legacy_loaders.py     load_kin_pdb, load_kin_md, load_kif, load_legacy
├── detectors/            Detailed path: one InteractionDetector per interaction type
└── fast/                 Fast trajectory path (fast=True)
```

Residue chemistry lives outside this package, in `kinship.chemistry`:
`registry.py` holds protein, nucleic-acid, and water atom roles,
`ligand.py` perceives roles for named ligands, and `custom_residues.py`
adds non-standard protein residues.

## One analyze() call

```mermaid
flowchart TD
    call["analyze(topology, trajectory, ...)"] --> opts[AnalysisOptions]
    opts --> setup["_analyze_universe: shared setup"]
    setup --> mode{frames / fast?}
    mode -->|1 frame| single[_analyze_single_frame]
    mode -->|fast=False or nucleic acid| detailed[_analyze_trajectory]
    mode -->|fast=True| fast[fast.trajectory.analyze_trajectory_fast]
    single --> result[ContactResult]
    detailed --> result
    fast --> result
    result --> mark[mark_ligand_endpoints, metadata]
```

`analyze()` packs its keyword arguments into a frozen `AnalysisOptions` and
opens a Universe. `_analyze_universe()` then does the setup every mode
shares:

1. `require_hydrogens`: a structure without hydrogens is rejected.
2. Chain IDs. When some are missing, `prep_topology.assign_chain_ids` labels
   them and writes `<stem>_prepped.pdb` beside the topology, or
   `<stem>_prepped.pqr` for a fast trajectory whose topology carries charges.
   The Universe is reopened from that file, and its path is stored in
   `result.metadata["prepped_pdb"]`.
3. Ligands. `LigandSpec.parse(ligands)` reads the `ligands=` argument,
   `perceive_ligands` assigns atom roles, and `install_ligand_chemistry`
   attaches them to the Universe so every detector sees them. Residues that are
   not protein, nucleic acid, water, or a named ligand are left out with a
   warning.
4. Mode. One frame is `single-frame`. A trajectory with `fast=False`, or one
   that contains nucleic acid, is `detailed`. Otherwise it is fast, with
   `individual` or `clustered` waters. `options.warn_unused(mode)` warns about
   options the mode ignores.

After the mode returns, `mark_ligand_endpoints` sets ligand endpoints to kind
`ligand` and adds any `ligand_label`, and the ligand names are written to
`result.metadata["ligands"]`.

## Single frame and the detailed path

Both run `_contacts_on_current_frame()` on each frame:

1. **Candidate atoms.** `_candidate_atoms` takes CA, backbone O, C4′, or P for
   each protein or nucleic-acid residue, every heavy atom of named ligands,
   and the analyzed water heavy atoms.
2. **Candidate pairs.** `_get_candidate_pairs` keeps residue pairs whose
   candidate atoms are within `max_ca_distance` (default 20 Å). Protein pairs
   in the same chain must be at least `min_sequence_separation` (default 3)
   apart. Pairs with a water are labelled `WAT`, others `PROT`.
3. **Detectors.** A `PROT` pair goes through `_detect_interactions`, which runs
   the detectors in priority order (base pair, base stacking, salt bridge,
   hydrogen bond, metal coordination, halogen bond, cation–π, π–π,
   hydrophobic) and runs van der Waals only when none of them found a
   contact. A `WAT` pair uses only the hydrogen-bond and metal-coordination
   detectors. Waters without hydrogens fall back to a heavy-atom distance
   search (`_detect_all_water_contacts`).

`_annotate_interaction_endpoints` then adds chain, coordinate, and water
identity to each endpoint.

A single frame gives a `ContactResult` with `scores=None`; every contact has
occupancy 1.

The detailed trajectory path (`_analyze_trajectory`) splits the strided frames
into blocks with `trajectory_run.split_frames` and runs `_detect_frame_block`
on each, in this process or in worker processes (`run_frame_blocks`).
`ContactPresence` (in `fast/result_builder.py`) collects the frames each
contact appears on. Scores are binary, 1 on frames where the contact is
detected; a sigmoid scorer is ignored here with a warning. In clustered water
mode, `find_density_sites` finds sites on the aligned, strided trajectory and
`_waters_to_sites` replaces each water with its site (`WCL`).

## Detectors

Each detector subclasses `InteractionDetector` (`detectors/base.py`) and
implements:

```python
@property
def interaction_type(self) -> InteractionType: ...

@property
def default_cutoff(self) -> float: ...

def detect(self, res1_num, res2_num, universe, chain1="", chain2="") -> Optional[List[Interaction]]: ...
```

`detect` looks at one residue pair on the current frame and returns
`Interaction` objects or `None`. Helpers in `base.py` select residue atoms
(cached on the Universe), look up ligand or nucleic-acid chemistry
(`self._chemistry(...)`), and label parts (`chemistry_part`). Protein atom
roles come from the tables in `kinship.chemistry.registry`.

| Detector | Type | Default criterion |
|---|---|---|
| `SaltBridgeDetector` | `saltbridge` | Opposite charges within 4.5 Å, including the C-terminal carboxylate and the charged N-terminal amine |
| `HydrogenBondDetector` | `hbond` | Donor–acceptor ≤ 3.5 Å, D–H–A angle within 45° of 180° |
| `CationPiDetector` | `cationpi` | Cation to ring center ≤ 6.0 Å, angles within 30° |
| `MetalCoordinationDetector` | `metal` | Ligand metal to an O, S, or N lone pair ≤ 3.0 Å |
| `HalogenBondDetector` | `halogenbond` | Ligand C–X···A: X···A ≤ 4.0 Å, C–X···A 165° and X···A–Y 120°, each ± 30° |
| `PiPiDetector` | `pipi` | Ring centers ≤ 7.2 Å, stacked or T-shaped |
| `HydrophobicDetector` | `hydrophobic` | Non-polar carbons within 4.0 Å |
| `BasePairDetector` | `basepair` | Base polar atoms within 3.5 Å |
| `BaseStackingDetector` | `basestacking` | Base ring centers within 5.5 Å |
| `VanDerWaalsDetector` | `vdw` | Any atoms within 4.5 Å; fallback only |

`ContactAnalyzer(interaction_types=[...])` builds only the listed detectors.

## Fast trajectory path

`fast/trajectory.py:analyze_trajectory_fast` needs topology charges. It
identifies residues by number, so a named ligand must not share a residue
number with another residue.

| Step | Module |
|---|---|
| Residue names, aromatic and cationic residues, π–π and cation–π candidate pairs | `frame_geometry.build_residue_context` |
| Water density sites (clustered mode), on the aligned, strided trajectory | `trajectory_run.find_density_sites` |
| Hydrogen bonds for the whole trajectory, once, with MDAnalysis, by frame | `hbonds.map_hbonds(with_frames=True)` |
| Atom roles (hydrophobic carbon, positive, negative) for per-frame type checks | `roles.atom_role_bits` |
| Per-run settings sent to workers | `config.FastConfig` |
| Per-frame residue-pair scores from a capped neighbor search | `pairs.py`, `frame_geometry.score_frame_pairs` |
| π–π and cation–π on candidate pairs, with the detailed detectors | `frame_geometry.detect_frame_geometry` |
| Running totals in memory, per-frame hits on disk | `hits.py` |
| Water contact IDs and remapping waters to sites | `water.py`, `active_region.py` |
| Per-frame type bits and the label (`core/type_bits.py`) | `result_builder.build_fast_result` |
| Build the `ContactResult` | `result_builder.build_fast_result` |

`score_residue_pairs` also returns each pair's type flags for the frame:
`hydrophobic` when two `roles.ROLE_HYDROPHOBIC` atoms are within the
hydrophobic detector's cutoff, `saltbridge` when a positive and a negative
atom are within the salt-bridge detector's cutoff. The flags travel with the
contact's hits in the hit log and come back per frame for kept contacts, with
the scores. `build_fast_result` ORs them with the frames of the pair's
H-bonds and of its π–π, cation–π, metal, and halogen-bond detections, sets
`vdw` on present frames with nothing else, stores the bits in the `"types"`
channel, and labels the contact with `type_bits.summary_type`.
`classification.classify_fast_pair` (residue roles, H-bond on any frame) is
used only for traces without per-frame flags. `interaction_types` only
removes π–π and cation–π on the fast path.

`tests/test_fast_detailed_parity.py` runs both paths on the adk test
trajectory (binary, every frame, `min_mean_score=0.0`, `merge_types=True`)
and requires the same residue pairs, presence, per-frame type bits, labels,
and parts, with and without `ignore_vdw_in_label`. A change to either path's
detection or part rules must keep it passing.

The detailed path builds the same channel: each contact's own type where it
is present, or, with `merge_types=True`, the OR of a residue pair's contacts
(`result_builder.merge_detailed_by_pair`).

Parts are carried as bits (`pairs.PART_BITS`) and OR-ed over frames and
workers: `score_residue_pairs` marks the parts of atoms within
`pairs.PART_CUTOFF` of the other residue (or of the closest atoms), each
geometric detection keeps the parts its detector reports, and the H-bond
index keeps the parts of every donor and acceptor seen. Salt bridges and
hydrophobic contacts keep the parts of the atoms that formed them
(`PairTrace.type_parts`), as the detailed detectors report them: side chain,
or main chain for a charged terminus. Each hit in the log also carries the
parts in contact on its frame (`hits.pack_parts`: first residue in the low
nibble, second in the high), and kept contacts get them per frame
(`PairTrace.frame_parts`). `build_fast_result` takes each side's parts from
the labelled type only: the H-bond index, `type_parts`, or the detection's
parts. For `vdw` it uses the per-frame parts of the frames whose only type is
`vdw` (`vdw_frame_parts`), the frames where the detailed path records a van
der Waals contact. It labels each side with its one part, or `wc` when it has
several. `merge_detailed_by_pair` follows the same rule: it uses the parts of
the labelled type's detailed rows, or `wc` when they disagree.

With sigmoid scoring, each residue pair's score on a frame is the sum of
`1 / (1 + exp(steepness * (d - midpoint)))` over atom pairs within the scorer
cutoff. With either scorer, contacts whose mean score is below
`AnalysisOptions.min_mean_score` (default `MIN_MEAN_CONTACT_SCORE` in
`core/constants.py`) are dropped and not reloaded from the hit logs.

Frames are split into one block per worker. Each block writes its own hit
log in the run's scratch folder (`trajectory_run.run_directory`), which is
removed on success and kept, with its path printed, on failure.

## Scorers

`get_scorer("binary" | "sigmoid", **kwargs)` builds the scorer.

| Scorer | Parameters | Score |
|---|---|---|
| `BinaryScorer` | `cutoff=4.5` | 1 when the closest distance ≤ cutoff, else 0 |
| `SigmoidScorer` | `midpoint=4.0`, `steepness=5.0`, `cutoff=6.0` | Sum over atom pairs within cutoff of `1 / (1 + e^(k(d − m)))` |

The sigmoid scorer applies only to the fast trajectory path. Single frames
have no scores, and the detailed trajectory path is always binary.

## Score columns

Every path names score columns with `interaction.key.to_token()`, so each
column maps to exactly one interaction. `ContactResult.validate()` rejects
duplicate interaction identities and a column count that differs from the
interaction count. The legacy KIN and KIF loaders follow the same rule.
