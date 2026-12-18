"""Custom protein residues. This is the only file to edit to add one.

Add one ``CustomResidue(...)`` per residue name to ``CUSTOM_RESIDUES`` below.
KINSHIP then treats that name as protein everywhere: it is recorded as a
protein endpoint, kept in contact analysis, ProteinPath, alignment, and
sequence separation, written with its one-letter code in sequences, and
typed by the detectors from the atoms you list.

Steps
-----
1. Find the residue name and atom names in your topology (PDB/GRO/PSF).
   Names must match it exactly; residue names are upper-cased for you.
2. The residue needs protein backbone atoms named N, CA, C, and O.
3. If it behaves like a residue KINSHIP already knows, set ``like=`` to that
   residue. All of its roles and atom names are copied. Atom names copied
   this way must exist in your residue, so use ``like=`` only when the side
   chain atoms carry the same names (for example a renamed histidine, or
   norleucine, ``like="LEU"``, whose hydrophobic role needs no atom names).
4. For any role that differs, set that field. A field you set replaces the
   copied one; an empty value (``""``, ``[]``, ``{}``, ``False``) removes it.
5. Run your analysis. KINSHIP warns when a residue in the structure lacks a
   backbone atom or a heavy atom named here.

Fields
------
name                  Residue name in the topology, for example ``"ALY"``.
one_letter            Letter written in sequences and MSAs, usually the parent
                      amino acid (``"K"`` for acetyllysine).
like                  Built-in residue (or one listed above in this file) to copy.
salt_bridge_positive  Charged atoms of a cationic side chain, ``"NZ"``.
salt_bridge_negative  Charged atoms of an anionic side chain, ``"OD1 OD2"``.
hbond_donors          Each side-chain donor mapped to its hydrogens,
                      ``{"NZ": ["HZ1", "HZ2"]}``. Backbone N–H is already included.
                      Hydrogen names are tried first; if none is found, hydrogens
                      bonded to the donor are found by distance. Hydrogen bonds
                      need hydrogens in the structure.
hbond_acceptors       Side-chain acceptor atoms, ``"OH"``. Backbone O is already included.
aromatic_rings        One entry per ring: three ring atoms that define its plane,
                      ``["CG CE1 CE2"]``. Used for π–π and as the ring for cation–π.
cation_atom           The atom used as the cation in cation–π, ``"NZ"``. Only
                      ``like="ARG"`` also gets arginine's guanidinium-plane check.
hydrophobic           True if the side-chain carbons make hydrophobic contacts.
replace               True to override a residue KINSHIP already defines, for
                      example to treat every HIS in your system as HIP.

Atom lists may be one string (``"OD1 OD2"``) or a list (``["OD1", "OD2"]``).

Example entries::

    # Norleucine: hydrophobic like leucine.
    CustomResidue("NLE", one_letter="L", like="LEU"),

    # N6-acetyllysine: neutral amide N–H donor, carbonyl acceptor.
    CustomResidue(
        "ALY",
        one_letter="K",
        hbond_donors={"NZ": ["HZ"]},
        hbond_acceptors="OH",
        hydrophobic=True,
    ),

    # Every HIS in this system is doubly protonated.
    CustomResidue("HIS", one_letter="H", like="HIP", replace=True),

Which detectors use these fields
--------------------------------
Single structures and ``fast=False`` trajectories use every field. Fast
trajectories use the role of each field to label salt bridges, hydrophobic
contacts, π–π, and cation–π the same way, but take hydrogen bonds from
MDAnalysis geometry rather than ``hbond_donors`` and ``hbond_acceptors``.

Entries here live in the package source, so a KINSHIP update can conflict
with them. Keep a copy of your list.
"""

from kinship.chemistry.residue_spec import CustomResidue

CUSTOM_RESIDUES = [
    # Add CustomResidue(...) entries here.
    # Modified, metal-coordinating aspartate (deprotonated; OD1/OD2 as in ASP).
    CustomResidue("ASX", one_letter="D", like="ASP"),
]
