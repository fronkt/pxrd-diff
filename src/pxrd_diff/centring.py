"""Primitive candidate cells for a classically indexed conventional cell (JAC R2 amendment A6).

The classical indexer returns the conventional cell of the lattice it finds. The model is trained on
the stored MP-20 cells, which are primitive, and is given the atom list of the stored cell. For a
centred lattice the conventional cell is k = 2 (A, B, C, I), 3 (R, hexagonal setting) or 4 (F) times
the primitive cell, so it cannot hold that atom list at the right density.

primitive_candidates() turns one indexed cell into primitive candidates using no reference
structure: the multiplicity k is the allowed one whose primitive volume V/k is closest, in log
ratio, to the volume estimated from the given atom list (per-element volumes fitted on the training
split, analysis/z_from_volume.json); every centring of the crystal system with that k gives one
candidate, Niggli-reduced and de-duplicated. The crystal system is the one the indexer was given or
predicted, so the indexer arms receive nothing they did not receive before.
"""
from __future__ import annotations

import numpy as np
from pymatgen.core import Lattice

H = 0.5
# Rows = primitive basis vectors in fractional coordinates of the conventional cell.
CENTRING_BASIS = {
    "P": np.eye(3),
    "I": np.array([[-H, H, H], [H, -H, H], [H, H, -H]]),
    "F": np.array([[0, H, H], [H, 0, H], [H, H, 0]]),
    "C": np.array([[H, H, 0], [-H, H, 0], [0, 0, 1]]),
    "A": np.array([[1, 0, 0], [0, H, H], [0, -H, H]]),
    "B": np.array([[H, 0, H], [0, 1, 0], [-H, 0, H]]),
    "R": np.array([[2 / 3, 1 / 3, 1 / 3], [-1 / 3, 1 / 3, 1 / 3], [-1 / 3, -2 / 3, 1 / 3]]),  # obverse
}
MULTIPLICITY = {"P": 1, "I": 2, "F": 4, "C": 2, "A": 2, "B": 2, "R": 3}
# Centrings each crystal system admits (the conventional settings the indexer returns). With the
# system given (true crystal system), hexagonal is hP only and trigonal is hP or hR.
ALLOWED = {"cubic": "PIF", "tetragonal": "PI", "orthorhombic": "PCABIF", "hexagonal": "P",
           "trigonal": "PR", "monoclinic": "PCAI", "triclinic": "P"}
# With the system unknown the indexer reports the metric symmetry of its cell; a hexagonal metric
# is shared by hP and hR (rhombohedral lattices in the hexagonal setting), so it admits both.
METRIC_ALLOWED = {**ALLOWED, "hexagonal": "PR"}


def same_lattice(a: Lattice, b: Lattice, ltol: float = 0.02, atol: float = 1.0) -> bool:
    """True if b is a, possibly in another basis (pymatgen find_mapping, lengths 2 %, angles 1 deg).

    JAC R3 (Phase 20) fix: find_mapping alone also accepts a SUB-lattice of a. It searches a's lattice
    vectors for three with b's lengths and angles and rejects only a singular choice, not one of
    determinant other than +-1, so a cubic P cell a = 3.12 A "equalled" the 4.41 A / 60 deg primitive
    cell of the F lattice with a = 6.24 A (twice its volume). Equal lattices have equal volumes, so the
    volumes must agree first (within 3 x ltol); then any mapping has determinant +-1."""
    if abs(a.volume / b.volume - 1.0) > 3 * ltol:
        return False
    return a.find_mapping(b, ltol=ltol, atol=atol) is not None


def reduced(lat: Lattice) -> Lattice:
    """Niggli-reduced cell in the canonical orientation, as the Phase 19 dataset stores it."""
    return Lattice.from_parameters(*lat.get_niggli_reduced_lattice().parameters)


def choose_multiplicity(conv_volume: float, centrings: str, est_volume: float) -> int:
    ks = sorted({MULTIPLICITY[c] for c in centrings})
    return min(ks, key=lambda k: abs(np.log(conv_volume / k / est_volume)))


def primitive_candidates(params, system: str, est_volume: float,
                         table: dict = ALLOWED) -> tuple[int, list[dict]]:
    """(k, [{"centring", "params"}]) for one indexed conventional cell; params Niggli-reduced.

    table = ALLOWED when the crystal system was given, METRIC_ALLOWED when it was inferred from the
    cell metric (unknown-system indexer)."""
    conv = Lattice.from_parameters(*params)
    k = choose_multiplicity(conv.volume, table[system], est_volume)
    out: list[dict] = []
    kept: list[Lattice] = []
    for c in table[system]:
        if MULTIPLICITY[c] != k:
            continue
        p = reduced(Lattice(CENTRING_BASIS[c] @ conv.matrix))
        if any(same_lattice(p, q) for q in kept):
            continue
        kept.append(p)
        out.append({"centring": c, "params": [round(float(x), 5) for x in p.parameters]})
    return k, out


def estimated_volume(species, element_volumes: dict) -> float:
    """Cell volume predicted from the atom list (sum of per-element volumes, A^3)."""
    return float(sum(element_volumes[str(s)] for s in species))
