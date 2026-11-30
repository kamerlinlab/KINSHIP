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
| Salt bridge | `saltbridge` | Oppositely charged atoms within 4.5 Å. Positive: Lys, Arg, protonated His (HIP/HSP), and ligand ammonium, amidinium, guanidinium, imidazolium nitrogens. Negative: Asp, Glu, deprotonated Cys, phosphoresidues, the C-terminal carboxylate, nucleic-acid phosphates, and ligand carboxylate, phosphate, sulfonate oxygens. |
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
| `mc` | Main chain (protein backbone N, CA, C, O; nucleotide sugar-phosphate backbone) |
| `sc` | Side chain (protein), or base (nucleotide) |
| `wc` | Both main chain and side chain (van der Waals contacts) |
| `whole` | The whole residue (named ligands) |

Parts are part of a contact's identity: a main chain–main chain hydrogen bond
and a main chain–side chain hydrogen bond between the same two residues are
two contacts.

## The fast trajectory path

Trajectories use a faster path by default (`fast=True`). It needs a topology
with charges, and it types contacts differently:

| Type | Fast path |
|---|---|
| Hydrogen bond | MDAnalysis hydrogen-bond analysis over the whole trajectory, once: donor–acceptor ≤ 3.0 Å and angle ≥ 150°. Donors are N, O, S with a hydrogen; acceptors are oxygens and atoms with a charge below −0.5; massless virtual sites are skipped. |
| Salt bridge | The two residues carry opposite charges (from residue and ligand roles) |
| Hydrophobic | Both residues are hydrophobic |
| π–π, cation–π | The detailed detectors, on each frame, for aromatic and cationic candidate pairs |
| Metal coordination, halogen bond | The detailed detectors, on each frame, for that frame's contacts of a ligand with metal atoms or halogen-bond donors that are within the detector cutoff. A water within 3.0 Å of a metal coordinates it. |
| Base pairing, base stacking | Not detected; nucleic-acid trajectories always use the detailed path |
| Van der Waals | Any other close pair (`vdw`) |

On the fast path, each residue pair has one type. A pair detected on any
frame as metal coordination, a halogen bond, π–π, or cation–π takes the first
of these, in that order; other pairs are typed from residue roles.
`interaction_types` only turns those four geometric types off.
See [Trajectory analysis](../user-guide/trajectory.md) for when to use each
path.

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
