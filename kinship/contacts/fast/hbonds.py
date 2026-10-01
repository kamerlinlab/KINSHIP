"""Hydrogen-bond indexing for fast trajectory analysis."""

from typing import Dict, Tuple

import numpy as np
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import (
    HydrogenBondAnalysis as HBA,
)


HbondMap = Dict[Tuple[int, int], Tuple[str, str]]


def _named_selection(atoms) -> str:
    """Unique ``resname``/``name`` selection, or empty when the group is empty."""
    if len(atoms) == 0:
        return ""
    terms = {
        f"(resname {resname} and name {name})"
        for resname, name in zip(atoms.resnames, atoms.names)
    }
    return " or ".join(sorted(terms))


def _collect_hbonds(universe, selection: str, stride: int, n_jobs: int = 1, frames=None):
    """Run H-bond analysis without requiring a bond table.

    A prepped PQR has charges but no connectivity. ``HydrogenBondAnalysis``
    indexes ``bonded_atoms[0]`` for every guessed hydrogen, including waters,
    and raises when ``guess_bonds`` left any of them unbonded. Passing
    ``donors_sel`` makes donor-hydrogen pairs distance-based instead.
    """
    atoms = universe.select_atoms(selection)
    if len(atoms) == 0 or not hasattr(atoms, "masses") or not hasattr(atoms, "charges"):
        return []
    hydrogens = atoms[
        (atoms.masses > 0.9) & (atoms.masses < 1.1) & (atoms.charges > 0.3)
    ]
    acceptors = atoms[atoms.charges < -0.5]
    hydrogen_indices = set(int(index) for index in hydrogens.indices)
    donors = atoms[
        ~np.isin(atoms.indices, np.fromiter(hydrogen_indices, dtype=int, count=len(hydrogen_indices)))
    ]
    hydrogen_sel = _named_selection(hydrogens)
    acceptor_sel = _named_selection(acceptors)
    donor_sel = _named_selection(donors)
    if not hydrogen_sel or not acceptor_sel or not donor_sel:
        return []
    hbonds = HBA(
        universe=universe,
        donors_sel=donor_sel,
        hydrogens_sel=hydrogen_sel,
        acceptors_sel=acceptor_sel,
    )
    run_kwargs = {
        "frames": list(range(0, len(universe.trajectory), stride)) if frames is None else list(frames)
    }
    if n_jobs != 1:
        from MDAnalysis.analysis.backends import BackendMultiprocessing

        from kinship.contacts.fast.parallel import _worker_init

        class _QuietPool(BackendMultiprocessing):
            """Multiprocessing pool whose workers exit without a SystemExit traceback."""

            def apply(self, func, computations):
                from multiprocessing import Pool

                with Pool(processes=self.n_workers, initializer=_worker_init) as pool:
                    return pool.map(func, computations)

        run_kwargs["n_workers"] = int(n_jobs)
        run_kwargs["backend"] = _QuietPool(int(n_jobs))
        run_kwargs["unsupported_backend"] = True
    hbonds.run(**run_kwargs)
    return hbonds.results.hbonds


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


def _map_hbonds(universe, selection: str, stride: int, n_jobs: int) -> HbondMap:
    """Index residue pairs in blocks so the observation table is not the whole trajectory."""
    hbond_map: HbondMap = {}
    frames = list(range(0, len(universe.trajectory), stride))
    parallel = n_jobs != 1 and len(frames) > 1
    if parallel:
        print(f"Initiating {int(n_jobs)} parallelized workers")
    block = 500
    try:
        for start in range(0, len(frames), block):
            observations = _collect_hbonds(
                universe, selection, stride, n_jobs=n_jobs, frames=frames[start:start + block]
            )
            hbond_map.update(_parts_by_residue(universe, observations))
    finally:
        if parallel:
            print("Halting parallelized workers")
    return hbond_map


def determine_hbond_pairs(universe, stride: int = 1, n_jobs: int = 1) -> HbondMap:
    """Index protein H-bond residue pairs over the selected frames."""
    return _map_hbonds(universe, "protein", stride, n_jobs)


def determine_water_region_hbond_pairs(
    universe,
    water_names,
    solvate_protein: bool,
    stride: int = 1,
    solvate_radius: float = 8.0,
    n_jobs: int = 1,
) -> HbondMap:
    """Index H-bonds in protein plus the configured water region."""
    waters = " ".join(str(name) for name in water_names)
    if solvate_protein:
        selection = (
            f"(protein or (resname {waters} and "
            f"sphzone {solvate_radius} protein))"
        )
        water_selection = f"resname {waters} and sphzone {solvate_radius} protein"
    else:
        # Preserve the permissive selection used by the original fast path.
        selection = f"(protein or (resname {waters})"
        water_selection = f"resname {waters}"

    from kinship.contacts.fast.active_region import abort_if_water_group_too_large

    abort_if_water_group_too_large(
        universe, universe.select_atoms(water_selection, updating=True)
    )
    return _map_hbonds(universe, selection, stride, n_jobs)
