# Interaction types

Every contact KINSHIP reports has one of ten types. This page gives the
criteria each detector uses, how the fast trajectory path differs, and how the
parts of a residue are labelled. How detection is organized in the code is in
[Contacts module](../development/contacts-module.md).

## Types and criteria

These are the criteria of the detailed detectors, used for single structures
and for trajectories with `fast=False`.

| Type | Name in results | Criterion (defaults) |
|---|---|---|
| Salt bridge | `saltbridge` | Oppositely charged atoms within 4.5 Å. Positive: Lys, Arg, protonated His (HIP/HSP), the charged N-terminal amine, and ligand ammonium, amidinium, guanidinium, imidazolium nitrogens. Negative: Asp, Glu, deprotonated Cys, phosphoresidues, the C-terminal carboxylate, nucleic-acid phosphates, and ligand carboxylate, phosphate, sulfonate oxygens. |
| Hydrogen bond | `hbond` | Donor–acceptor distance ≤ 3.5 Å and donor–hydrogen–acceptor angle within 45° of linear. A donor without hydrogen coordinates is skipped. |
| Metal coordination | `metal` | A named ligand's metal atom within 3.0 Å of an O, S, or Se, or of an N without hydrogen and with fewer than three heavy neighbors, on any residue, waters included. The protein backbone N never coordinates. Coordination geometry is not checked. |
| Halogen bond | `halogenbond` | A ligand Cl, Br, or I bonded to carbon (C–X), within 4.0 Å of an acceptor A (the same lone-pair atoms as metal coordination, on a non-water residue) bonded to a heavy atom Y, with C–X···A within 30° of 165° and X···A–Y within 30° of 120°. F is not a donor. |
| Cation–π | `cationpi` | Cation within 6.0 Å of an aromatic ring center, above or below the ring plane (within 30°). For Arg, the guanidinium plane must also be stacked or T-shaped against the ring (within 30°). |
| π–π stacking | `pipi` | Aromatic ring centers within 7.2 Å, unless both rings lie edge-on to the line between their centers (side by side in one plane, both within 30°). `PiPiDetector(detailed_classification=True)` labels each contact `stacked_face_to_face`, `stacked_offset`, `t_shaped`, or `intermediate` in its metadata. Aromatic: Phe, Tyr, Trp, His, phosphotyrosine, and planar 5- and 6-membered ligand rings. |
| Hydrophobic | `hydrophobic` | Non-polar side-chain carbons of two hydrophobic residues within 4.0 Å. Hydrophobic: Ala, Val, Leu, Ile, Pro, Phe, Cys, Met, Trp, and ligand carbons bonded only to carbon and hydrogen (and Cl, Br, I). Disulfide-bonded cysteines are excluded. |
| Base pairing | `basepair` | At least two hydrogen bonds between the bases of two nucleotides: donor–acceptor within 4.0 Å and D–H···A at least 120°, each donor counted once (with its closest acceptor). These are DSSR's tolerances, looser than `hbond`'s because base pairs stretch in simulations. Stacked neighbors have no base–base hydrogen bonds, so they are not pairs. The contact's metadata lists the bonds, for example `["N1-N3", "N2-O2", "N4-O6"]` for G·C. |
| Base stacking | `basestacking` | Base ring centers 3.0–5.5 Å apart with best-fit ring planes within 35° of parallel. Includes stacking across strands. |
| Van der Waals | `vdw` | Any heavy atoms within 4.5 Å, when no other type was found for the pair. |

The detectors run in the order base pairing, base stacking, salt bridge,
hydrogen bond, metal coordination, halogen bond, cation–π, π–π, hydrophobic. A residue pair can have several
contacts of different types, for example a salt bridge and a hydrogen bond.
Van der Waals is a fallback: it is reported only when no other type was found.

`ContactAnalyzer(interaction_types=[...])` limits detection to the listed types.

### Which pairs are checked

Before the detectors run, residue pairs are chosen by distance. A pair is
checked when its representative atoms (CA or backbone O for protein, C4′ or P
for nucleic acid, any heavy atom for ligands and waters) are within 20 Å
(`max_ca_distance`). Two protein residues in the same chain must be at least
3 residues apart in sequence (`min_sequence_separation`), so neighbors along
the chain are not reported.

## Waters

A water contact is a hydrogen bond between a water and a solute residue or
another water, found with the hydrogen-bond detector, or a water coordinating
a named ligand's metal (`metal`). When the waters in a structure have no
hydrogens, a heavy-atom distance search finds the hydrogen bonds instead;
metal coordination is found the same way either way.

## Ligands and nucleic acids

Ligand atom roles (donor, acceptor, positive, negative, aromatic, hydrophobic,
halogen-bond donor, metal) are worked out from the ligand's bonds and
hydrogens, and every detector uses them. See
[Ligands](../user-guide/ligands.md).

The halogen-bond and metal criteria are PLIP's (Salentin et al., *Nucleic
Acids Res.* 2015, 43:W443), which take the halogen-bond geometry from
Auffinger et al. (*PNAS* 2004, 101:16789) and the metal distance from
Harding (*Acta Cryst. D* 2001, 57:401).

Nucleic-acid atom roles come from `kinship/chemistry/registry.py`, under PDB
(`DA`, `A`), AMBER (`DA5`, `DA3`, `DAN`, `A5`, `A3`, `AN`), GROMACS (`RA`,
`RA5`, `RA3`, `RAN`), and CHARMM (`ADE`, `CYT`, `GUA`, `THY`, `URA`) names.
Terminal nucleotides donate hydrogen bonds from their 5′ and 3′ hydroxyls
(`HO5'`/`H5T`, `HO3'`/`H3T`). Modified nucleotides (PSU, 5MC, ...) are not
registered yet and are left out with a warning.

Protein–nucleic acid pairs can form hydrogen bonds, salt bridges with the
phosphates, π stacking with the bases, and hydrophobic contacts with the
thymine methyl. Named ligands stack on bases (π–π, cation–π) as they do on
protein rings. Between two nucleotides, hydrogen bonds between bases are
reported as base pairs, and those involving the sugar-phosphate backbone
(2′-hydroxyl, phosphate, terminal hydroxyls) as `hbond`. Salt bridges and
hydrophobic contacts are not scored between nucleotides: they carry no
cations, and base stacking covers the thymine methyls.

## Residue parts

Each side of a contact records which part of the residue is involved:

| Part | Meaning |
|---|---|
| `mc` | Protein main chain (backbone N, CA, C, O, and the C-terminal oxygens, named OXT, O1/O2, OC1/OC2, or OT1/OT2 by force field) |
| `sc` | Protein side chain |
| `bb` | Nucleotide phosphate backbone (P, its oxygens, O5′, O3′) |
| `su` | Nucleotide sugar (C1′–C5′, O4′, O2′) |
| `bs` | Nucleotide base |
| `wc` | More than one part of the residue (van der Waals contacts) |
| `whole` | The whole residue (named ligands) |

Parts are part of a contact's identity: a main chain–main chain hydrogen bond
and a main chain–side chain hydrogen bond between the same two residues are
two contacts.

## Overlapping contacts

A contact is identified by its two residues, its type, and the part of each
residue involved. Because the detectors run independently, the same physical
contact can pass more than one detector and be reported as two contacts:

- **Salt bridge and hydrogen bond.** An Arg or Lys side chain hydrogen-bonded
  to a carboxylate or phosphate is a charge-assisted hydrogen bond. When it is
  close and well aligned, it passes both the salt-bridge test (charged atoms
  within 4.5 Å, no angle) and the hydrogen-bond test (donor–acceptor ≤ 3.5 Å,
  near-linear angle). The salt bridge is the looser test, so in a trajectory
  the hydrogen-bond frames are nearly a subset of the salt-bridge frames. For
  an Arg–phosphate pair in one protein–DNA trajectory, 43% of frames had the
  salt bridge, 40% the hydrogen bond, and 40% both.
- Other specific types can coincide the same way, for example a hydrogen bond
  and cation–π between an Arg and a base.

Not every pair of types between two residues overlaps. Contacts through
**different parts** are different contacts: an Arg against a nucleotide's
phosphate (`sc-bb`) and against its base (`sc-bs`) are two contacts. A **van
der Waals** contact never overlaps a specific contact of the same residue
pair. vdW is a per-frame fallback, recorded only in frames where no other
type was found for that pair, so it marks a different state: touching, with
no specific contact.

On the fast trajectory path, and on the detailed path with
`merge_types=True`, each residue pair is one contact, so contacts do not
overlap there. Which types it had on each frame is kept in its per-frame
types (see [Per-frame types](#per-frame-types-and-the-label)).

KIF and WatCon importance tables merge overlapping contacts into one row by
default, keeping each contact's score. See
[Importance table](../user-guide/kif.md#importance-table).

### Atoms are not part of a contact's identity

Two interactions of one type between the same parts are one contact, whatever
atoms form them. Arg NH1→OP1 and NH2→OP2 are one `hbond` contact, and in a
trajectory the contact is present in a frame if any such pair is. Per frame,
the hydrogen-bond detector reports one contact per pair of parts, and the
salt-bridge detector uses the closest pair of charged atoms. Separating
contacts by atom would split one contact into several that switch on and off
as a side chain rotates, each correlating more weakly with a target than the
contact as a whole. The atoms that form a contact are therefore not recorded.
The exceptions are the ligand atom of a WatCon water–ligand contact (see
[Ligands and waters](../user-guide/watcon.md#ligands-and-waters)) and the
atoms of an AP-Net ligand contact, which are kept in the contact's metadata
without changing its identity.

## The fast trajectory path

Trajectories use a faster path by default (`fast=True`). It needs a topology
with charges, and it types contacts differently:

| Type | Fast path |
|---|---|
| Hydrogen bond | MDAnalysis hydrogen-bond analysis over the whole trajectory, once, with the detailed detector's criteria: donor–acceptor ≤ 3.5 Å and angle ≥ 135°. Donors are N, O, S with a hydrogen within 1.4 Å; acceptors are oxygens and atoms with a charge below −0.5, except nitrogens that carry a hydrogen; massless virtual sites are skipped. |
| Salt bridge | On each frame, a positive and a negative atom within 4.5 Å: the detailed detector's charged side-chain atoms, a ligand's charged atoms, the C-terminal carboxylate (O with OXT, O1/O2, OC1/OC2, or OT1/OT2), and the N of a charged N-terminus (a residue with H1–H3, HT1–HT3, or HN1–HN3) |
| Hydrophobic | On each frame, side-chain carbons (not CA or C) of two hydrophobic residues, or a ligand's non-polar atoms, within 4.0 Å |
| π–π, cation–π | The detailed detectors, on each frame, for aromatic and cationic candidate pairs |
| Metal coordination, halogen bond | The detailed detectors, on each frame, for that frame's contacts of a ligand with metal atoms or halogen-bond donors that are within the detector cutoff. A water within 3.0 Å of a metal coordinates it. |
| Base pairing, base stacking | Not detected; nucleic-acid trajectories always use the detailed path |
| Van der Waals | Any other close pair (`vdw`) |

Main-chain atoms, other than the charged termini (the C-terminal
carboxylate and the N-terminal amine), are never hydrophobic or charged, so a main-chain contact is never a hydrophobic
contact or a salt bridge.

On the fast path, each residue pair is one contact, typed from its frames
(see below). Its parts are those of the atoms that formed its labelled type
on any frame (`wc` when several did): the hydrogen-bonding atoms, the atoms
the geometric detector reports, the charged or non-polar atoms of a salt
bridge or hydrophobic contact (main chain for a terminus), or, for
`vdw`, the atoms within 4.5 Å of the other residue on the frames with no
more specific type. Its other types keep
their frames in the `"types"` channel but not their parts (see
[Labels on the fast and detailed paths](#labels-on-the-fast-and-detailed-paths)).
`interaction_types` only turns those four geometric types off.
See [Trajectory analysis](../user-guide/trajectory.md) for when to use each
path.

## Per-frame types and the label

Every trajectory result has a `"types"` score channel
(`result.score_channels["types"]`), with the same shape as the scores. Each
value is an integer whose bits (`kinship.core.type_bits.TYPE_BITS`) are the
types found for that contact on that frame, and 0 where the contact is
absent. `vdw` is set only on frames with no more specific type. Several
specific types can share a frame, for example `hbond` and `hydrophobic`.

A frame counts once, for its top type in this order: base pair, base
stacking, salt bridge, hydrogen bond, metal coordination, halogen bond,
cation–π, π–π, hydrophobic, van der Waals. A contact's type is the one that
tops the most of its frames; a tie goes to the higher priority. With
`analyze(..., ignore_vdw_in_label=True)`, it is the most common type other
than `vdw` whenever the contact has one, and `vdw` only when it has nothing
else.

```python
result.type_fractions()            # per contact, fraction of frames topped by each type
result.type_fractions(count="any") # every type on a frame counts
result.type_timeline(res1_num=20, res2_num=281, all_types=True)  # "hbond+hydrophobic", "vdw", "", ...
result.relabel_types(ignore_vdw=True)  # copy with labels drawn again; no re-analysis
```

The frames where `type_timeline` changes value are the transitions between
interaction types. The detailed path without `merge_types` keeps one contact
per type, so each of its contacts has only its own type in the channel.

## Labels on the fast and detailed paths

With binary scoring the two trajectory paths find the same types on the
same frames. They report them at different granularity:

| | Detailed (default) | Detailed, `merge_types=True` | Fast |
|---|---|---|---|
| Contacts per residue pair | One per type and pair of parts | One | One |
| Type | The type its detector found | The type that tops the most frames | The type that tops the most frames |
| Parts | The parts that formed that type | The parts that formed the labelled type, `wc` when several did | The parts that formed the labelled type, `wc` when several did |
| Occupancy | Frames with that type between those parts | Frames with any type | Frames with any type |
| Other types of the pair | Separate contacts | In the `"types"` channel | In the `"types"` channel |

Only the detailed path's default output tells you which part formed each
type. For example, it can show that a hydrogen bond goes through the main
chain while the hydrophobic contact of the same pair goes through the side
chain. The one-contact-per-pair results keep every type's frames in the
`"types"` channel, but parts only for the label. They take those parts the
same way, so fast and `merge_types=True` give the same contact, type, and
parts for every pair:

- A specific type (hydrogen bond, salt bridge, hydrophobic, π–π, and so on)
  takes the parts of the atoms that formed it, over every frame where it was
  found.
- `vdw` takes the parts of the heavy atoms within 4.5 Å of the other
  residue, over the frames where van der Waals is the only type. Those are
  the frames where the detailed path records a `vdw` contact.

`relabel_types()` changes only the type, because a result does not store the
parts of the other types. A contact relabelled from `vdw` to `hydrophobic`
keeps its `vdw` parts. If you need the parts of the new label, pass
`ignore_vdw_in_label=True` to `analyze()` instead.

The detailed contacts of one pair can share frames. `vdw` never shares a
frame with a specific type, and the `mc`, `sc`, and `wc` van der Waals
contacts of a pair never share one either. Specific types can share a frame,
and so can hydrogen bonds through different parts. So adding up a pair's
detailed occupancies can exceed the pair's occupancy. The one-contact
results count each frame once, for its top type (`type_fractions()`), so
they never overcount. Use `type_fractions(count="any")` to get the
detailed-style figure for each type.

**Example: Leu115–HL4 in a lactonase trajectory** (binary, stride 10)

| Result | Contacts | Occupancy |
|---|---|---|
| Detailed | `hbond` `mc`–`whole` | 10.0% |
| | `hydrophobic` `sc`–`whole` | 29.7% |
| | `vdw` `sc`–`whole` | 12.0% |
| | `vdw` `wc`–`whole` | 0.5% |
| Detailed, `merge_types=True` | `hydrophobic` `sc`–`whole` | 46.2% |
| Fast | `hydrophobic` `sc`–`whole` | 46.2% |

The detailed occupancies add up to 52.2%. The pair is in contact on 46.2% of
frames: on about 6% the main-chain hydrogen bond and the side-chain
hydrophobic contact are both present. For the fast contact,
`type_fractions()` gives hbond 0.217, hydrophobic 0.513, vdw 0.271, which is
10.0%, 23.7%, and 12.5% of all frames. The hydrogen-bond frames that were also
hydrophobic count as hydrogen bonds. `type_fractions(count="any")` gives
hydrophobic 0.643 (29.7%), as on the detailed path. Both one-contact
results are `sc` because the label, hydrophobic, formed only through the
side chain. Neither records the hydrogen bond's main-chain part, which only
the detailed default shows.

Which output to use:

- Use the detailed default to see which part of a residue forms each type.
- Use fast or `merge_types=True` for one contact per pair, with occupancies
  that add up correctly, for example as features for KIF.
- To see what share of a pair's frames each type takes, and when it switches
  between types, use `type_fractions()` and `type_timeline()` on either
  one-contact result.

## Scores

| Scoring | Score per frame | Where it applies |
|---|---|---|
| `binary` | 1 when the contact is detected, else 0 | Everywhere |
| `sigmoid` | Sum over atom pairs within 6 Å of `1 / (1 + exp(5 (d − 4)))` | Fast trajectory path only |

A single structure has no per-frame scores; every contact has occupancy 1. The
detailed trajectory path always scores 1 or 0, and warns if sigmoid scoring
was requested. Sigmoid parameters are set with
`ContactAnalyzer(scoring="sigmoid", midpoint=4.0, steepness=5.0, cutoff=6.0)`.

## Names used by KIN and KIF files

Legacy files name types in several ways. `InteractionType.from_string`
accepts these aliases:

| Type | Accepted names |
|---|---|
| `saltbridge` | `saltbr`, `salt_bridge`, `salt-bridge` |
| `hbond` | `h_bond`, `hydrogen_bond`, `hydrogenbond` |
| `hydrophobic` | `hydro` |
| `pipi` | `pi_pi`, `pi-pi`, `pi_stacking` |
| `cationpi` | `cation_pi`, `cation-pi`, `cat_pi` |
| `halogenbond` | `halogen_bond`, `halogen-bond`, `halogen`, `xbond` |
| `metal` | `metal_coordination`, `metal-coordination`, `metalcoordination` |
| `basepair` | `base_pair`, `base-pair` |
| `basestacking` | `base_stacking`, `base-stacking` |
| `vdw` | `van_der_waals`, `vanderwaals`, `other` |
