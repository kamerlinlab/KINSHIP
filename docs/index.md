# KINSHIP

KINSHIP analyzes non-covalent interaction networks in proteins, and the waters,
ligands, and nucleic acids around them. It brings
[KIN](https://github.com/kamerlinlab/KIN) (Key Interaction Networks),
[KIF](https://github.com/kamerlinlab/KIF) (Key Interactions Finder), and
[WatCon](https://doi.org/10.1021/jacsau.5c00447) together on one contact model,
and adds new analyses built on it.

[Install](getting-started/installation.md){ .md-button .md-button--primary }
[Quick start](getting-started/quickstart.md){ .md-button }

## What it answers

| Question | Analysis | Page |
|---|---|---|
| Which contacts does this structure or trajectory make? | Contact analysis | [Contacts](user-guide/contacts.md), [Trajectories](user-guide/trajectory.md) |
| Which contacts are conserved across homologs, and which differ? | Shared networks (KIN) | [Shared networks](user-guide/kin.md) |
| Which contacts track a conformational change, or separate two states? | Key interactions (KIF) | [Key interactions](user-guide/kif.md) |
| Where are the conserved waters, and which residues are hydrated? | Water networks (WatCon) | [Water networks](user-guide/watcon.md) |
| Which residues carry communication from distal sites to a functional site? | Protein paths | [Protein paths](user-guide/protein-path.md) |
| What does a ligand contact, and how strongly does it bind each residue? | Ligand contacts and AP-Net energies | [Ligands](user-guide/ligands.md) |
| What changed between two networks? | Network operations | [Network operations](user-guide/network-operations.md) |

## How it fits together

```mermaid
flowchart LR
    input["structure or<br/>trajectory"] --> analyzer["ContactAnalyzer"]
    analyzer --> result["ContactResult"]
    result --> kin["KINNetwork"]
    result --> kif["KIFNetwork"]
    result --> watcon["WatConNetwork"]
    result --> path["ProteinPathNetwork"]
    kin --> out["tables, graph metrics,<br/>PyMOL scripts"]
    kif --> out
    watcon --> out
    path --> out
```

`ContactAnalyzer` finds the contacts in a structure or trajectory and returns a
`ContactResult`. Every network is built from those results, so a network can
be created directly from files (it runs the analysis itself) or from contacts
you computed and saved earlier. Every network has the same graph metrics and
writes PyMOL scripts with `visualize()`.

## What's new compared with KIN, KIF, and WatCon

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
needs to be written first. PyMOL output uses the same format and colors for
every network.

## Before you start

Read [Preparing your system](getting-started/preparing-inputs.md). In short:
structures need hydrogens, trajectories need whole molecules (fix periodic
boundaries first), ligands are analyzed only when named with `ligands=`, and
the fast trajectory path needs a topology with charges.

## Citation

If you use KINSHIP, please cite the papers for the analyses you use.

**KIN**

> Yehorova, D., Crean, R. M., Kasson, P. M., & Kamerlin, S. C. L. "Key Interaction Networks: Identifying Evolutionarily Conserved Non-Covalent Interaction Networks Across Protein Families."

> Yehorova, D., Crean, R. M., Kasson, P. M., & Kamerlin, S. C. L. (2024). "Friends and relatives: insight into conformational regulation from orthologues and evolutionary lineages using KIF and KIN." *Faraday Discussions*, 252, 341–353.

**KIF**

> Crean, R. M., et al. "Key Interactions Finder (KIF): A program to identify the key molecular interactions that regulate protein conformational changes."

**WatCon**

> Brownless, A-L. R., Harrison-Rawn, T., & Kamerlin, S. C. L. "WatCon: A Python Tool for Analysis of Conserved Water Networks Across Protein Families." <https://doi.org/10.1021/jacsau.5c00447>

The methods behind protein path communication are cited on the
[Protein paths](user-guide/protein-path.md#references) page.
