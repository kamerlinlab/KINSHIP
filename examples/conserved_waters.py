#!/usr/bin/env python
"""Conserved water sites across homologous PDBs, with MSA and PyMOL output.

Usage:
    python conserved_waters.py /path/to/pdbs --chain A --min-conservation 0.6 -o results
"""

from __future__ import annotations

import argparse
from pathlib import Path

from kinship.alignment.msa import align_sequences
from kinship.alignment.residue_mapping import ResidueMapper
from kinship.alignment.sequence_utils import sequence_from_topology
from kinship.watcon.conservation import _endpoint_site
from kinship.watcon.coordinates import export_sites_to_pdb
from kinship.watcon.watcon_network import WatConNetwork
from kinship.visualization.pymol_export import export_interactions_to_pymol


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdbs", nargs="+", help="PDB files, or a directory of PDBs")
    parser.add_argument("--chain", default="A", help="Chain used for the MSA (default: A)")
    parser.add_argument("--min-conservation", type=float, default=0.6)
    parser.add_argument(
        "--site-cutoff",
        type=float,
        default=1.5,
        help="Radius (Å) for mapping waters and contacts onto HDBSCAN sites",
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("watcon_conservation"))
    parser.add_argument("--muscle", default="muscle", help="MUSCLE executable")
    return parser.parse_args()


def collect_pdbs(inputs):
    paths = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            paths.extend(sorted(path.glob("*.pdb")))
        else:
            paths.append(path)
    if len(paths) < 2:
        raise SystemExit("Need at least two PDB files")
    return paths


def main():
    args = parse_args()
    pdbs = collect_pdbs(args.pdbs)
    names = [path.stem for path in pdbs]
    reference = names[0]
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"MSA on {len(pdbs)} structures (chain {args.chain})...")
    read = {path.stem: sequence_from_topology(str(path), chain=args.chain) for path in pdbs}
    msa = align_sequences(
        {name: sequence for name, (sequence, _) in read.items()},
        muscle_exe=args.muscle,
    )
    # Residue maps let the mapper look residues up by PDB chain and number.
    mapper = ResidueMapper(
        msa,
        reference=reference,
        pdb_residue_mappings={name: residues for name, (_, residues) in read.items()},
    )
    print(f"  alignment length {msa.alignment_length}")

    print("Detecting waters...")
    watcon = WatConNetwork("conserved_waters")
    for path in pdbs:
        watcon.add_structure(path.stem, topology=str(path))

    print(f"Superposing onto {reference} and clustering with HDBSCAN...")
    spatial = watcon.analyze_spatial_conservation(
        site_cutoff=args.site_cutoff,
        min_conservation=args.min_conservation,
    )
    sites = {
        site_id: site
        for site_id, site in spatial.sites.items()
        if site.occupancy >= args.min_conservation
    }
    print(f"  {len(sites)} conserved sites, {len(spatial.conserved_edges)} conserved water edges")

    hydrated = {}
    for edge, score in spatial.edge_conservation.items():
        if score < args.min_conservation:
            continue
        for endpoint in edge[:-1]:
            if endpoint[0] != "residue":
                continue
            _kind, _resname, resid, chain = endpoint
            column = mapper.column(reference, int(resid), chain=chain)
            if column is None:
                continue
            hydrated[column] = max(hydrated.get(column, 0.0), score)

    print("Conserved hydration on the reference sequence (MSA column: score):")
    for column, score in sorted(hydrated.items()):
        print(f"  {column}: {score:.2f}")

    sites_pdb = args.output / "conserved_water_sites.pdb"
    export_sites_to_pdb(sites.values(), str(sites_pdb))

    ref_water_contacts = [
        interaction
        for interaction in watcon.structures[reference]
        if interaction.endpoint1.is_water or interaction.endpoint2.is_water
    ]
    scores = {}
    for interaction in ref_water_contacts:
        site_id = (
            _endpoint_site(interaction, 1, spatial.sites, args.site_cutoff)
            if interaction.endpoint1.is_water
            else _endpoint_site(interaction, 2, spatial.sites, args.site_cutoff)
        )
        if site_id is not None:
            scores[interaction.key] = spatial.site_conservation.get(site_id, 0.0)

    pml = args.output / "conserved_waters.pml"
    export_interactions_to_pymol(
        ref_water_contacts,
        str(pml),
        scores=scores,
        min_score=args.min_conservation,
    )

    print(f"Wrote {sites_pdb}")
    print(f"Wrote {pml}")
    print(f"In PyMOL: load {pdbs[0]}; load {sites_pdb}; @{pml}")


if __name__ == "__main__":
    main()
