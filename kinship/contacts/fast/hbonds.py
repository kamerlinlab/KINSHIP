"""Hydrogen-bond indexing for fast trajectory analysis."""

from typing import Dict, Tuple

from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import (
    HydrogenBondAnalysis as HBA,
)


HbondMap = Dict[Tuple[int, int], Tuple[str, str]]


def _parts_by_residue(universe, observations) -> HbondMap:
    hbond_map: HbondMap = {}
    for observation in observations:
        donor = universe.atoms[int(observation[1])]
        acceptor = universe.atoms[int(observation[3])]
        pair, parts = zip(
            *sorted(
                [
                    (donor.resid, "mc" if donor.name == "N" else "sc"),
                    (
                        acceptor.resid,
                        "mc" if acceptor.name in ("O", "OXT") else "sc",
                    ),
                ]
            )
        )
        hbond_map[pair] = parts
    return hbond_map


def determine_hbond_pairs(universe, stride: int = 1) -> HbondMap:
    """Index protein H-bond residue pairs over the selected frames."""
    universe.atoms.guess_bonds()
    hbonds = HBA(universe=universe)
    hbonds.hydrogens_sel = hbonds.guess_hydrogens("protein")
    hbonds.acceptors_sel = hbonds.guess_acceptors("protein")
    hbonds.run(frames=list(range(0, len(universe.trajectory), stride)))
    return _parts_by_residue(universe, hbonds.results.hbonds)


def determine_water_region_hbond_pairs(
    universe,
    water_names,
    solvate_protein: bool,
    stride: int = 1,
    solvate_radius: float = 8.0,
) -> HbondMap:
    """Index H-bonds in protein plus the configured water region."""
    waters = " ".join(str(name) for name in water_names)
    if solvate_protein:
        selection = (
            f"(protein or (resname {waters} and "
            f"sphzone {solvate_radius} protein))"
        )
    else:
        # Preserve the permissive selection used by the original fast path.
        selection = f"(protein or (resname {waters})"

    hbonds = HBA(universe=universe)
    hbonds.hydrogens_sel = hbonds.guess_hydrogens(selection)
    hbonds.acceptors_sel = hbonds.guess_acceptors(selection)
    hbonds.run(frames=list(range(0, len(universe.trajectory), stride)))
    return _parts_by_residue(universe, hbonds.results.hbonds)
