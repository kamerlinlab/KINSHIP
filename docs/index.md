# KINSHIP

<p align="center">
  <img src="images/kinship_toc.png" alt="KINSHIP: a protein surrounded by water molecules, branching into KIF, KIN, WatCon, and PPN" width="400">
</p>

KINSHIP analyzes non-covalent interaction networks in macromolecules, including proteins, nucleic acids, including nearby waters and
ligands. It brings
[KIN](https://github.com/kamerlinlab/KIN) (Key Interaction Networks),
[KIF](https://github.com/kamerlinlab/KIF) (Key Interactions Finder), and
[WatCon](https://doi.org/10.1021/jacsau.5c00447) together into one unified software for comprehensive interaction analysis.

[Install](getting-started/installation.md){ .md-button .md-button--primary }
[Quick start](getting-started/quickstart.md){ .md-button }

## High-level usage guide

| Question | Analysis | Page |
|---|---|---|
| Which noncovalent interactions are present in a structure/trajectory? | Contact analysis | [Contacts](user-guide/contacts.md), [Trajectories](user-guide/trajectory.md) |
| Which contacts are conserved across homologs, and which differ? | Shared networks (KIN) | [Shared networks](user-guide/kin.md) |
| Which contacts guide a conformational change or separate two states? | Key interactions (KIF) | [Key interactions](user-guide/kif.md) |
| Where are conserved water locations, and which residues interact most strongly with water molecules? | Water networks (WatCon) | [Water networks](user-guide/watcon.md) |
| Which residues carry communication from distal sites to a functional site? | Protein paths | [Protein paths](user-guide/protein-path.md) |
| What interactions occur involving a ligand, and how strongly does a ligand interact each residue? | Ligand contacts and AP-Net energies | [Ligands](user-guide/ligands.md) |
| How do two networks differ? | Network operations | [Network operations](user-guide/network-operations.md) |

## How it fits together

```mermaid
flowchart LR
    input["Structure or<br/>Trajectory"] --> analyzer["ContactAnalyzer"]
    analyzer --> result["ContactResult"]
    result --> kin["KINNetwork"]
    result --> kif["KIFNetwork"]
    result --> watcon["WatConNetwork"]
    result --> path["ProteinPathNetwork"]
    kin --> out["Tables, Graph mMtrics,<br/>PyMOL Scripts"]
    kif --> out
    watcon --> out
    path --> out
```

`ContactAnalyzer` finds the contacts in a structure or trajectory and returns a
`ContactResult`. Every network is built from those results, so a network can
be created directly from MDAnalysis-readable inputs or from contacts computed and saved earlier. Every network has the same graph metrics and
writes PyMOL scripts with `visualize()`.

## What's new?

| | KIN | KIF | WatCon | KINSHIP |
|---|---|---|---|---|
| Contact detection | MDAnalysis | PyContact | Water hydrogen bonds | Built in, fast or detailed |
| Interaction types | 6 | 4 | Water contacts | 6, plus base pairing and base stacking |
| Molecules | Protein | Protein | Protein, water | Protein, DNA/RNA, named ligands, water, water sites |
| Scoring | Binary | Continuous | Continuous | Binary or continuous |
| Conservation across homologs | Sequence alignment | — | — | Sequence or structural alignment |
| Conserved water sites | — | — | Yes | Yes |
| Regression and classification | — | Yes | — | Yes, for contacts and water sites |
| Graph metrics | — | — | Yes | Every network |
| Network set operations | Manual | Manual | — | Built in, alignment-aware |
| Protein path communication | — | — | — | Yes |
| Ligand SAPT0 energies | — | — | — | AP-Net |

Contacts are computed directly when a network is built, so no contact file
needs to be written first (although contacts can be saved for faster analyses later). PyMOL output uses the same format and colors for
every network.

## Before you start

Read [Preparing your system](getting-started/preparing-inputs.md). 

Non-comprehensive specifics to keep in mind:
* Structures require hydrogens
* Trajectories need whole molecules (fix periodic
boundaries first)
* Ligands are analyzed only when named with `ligands=`
* Fast trajectory path requires a topology with charges.

## Citation

If you use KINSHIP, please cite the relevant literature.

**KIN**

> Yehorova, D., Crean, R. M., Kasson, P. M., & Kamerlin, S. C. L. "Key Interaction Networks: Identifying Evolutionarily Conserved Non-Covalent Interaction Networks Across Protein Families."

> Yehorova, D., Crean, R. M., Kasson, P. M., & Kamerlin, S. C. L. (2024). "Friends and relatives: insight into conformational regulation from orthologues and evolutionary lineages using KIF and KIN." *Faraday Discussions*, 252, 341–353.

**KIF**

> Crean, R. M., et al. "Key Interactions Finder (KIF): A program to identify the key molecular interactions that regulate protein conformational changes."

**WatCon**

> Brownless, A-L. R., Harrison-Rawn, T., & Kamerlin, S. C. L. "WatCon: A Python Tool for Analysis of Conserved Water Networks Across Protein Families." <https://doi.org/10.1021/jacsau.5c00447>

The methods behind protein path communication are cited on the
[Protein paths](user-guide/protein-path.md#references) page.
