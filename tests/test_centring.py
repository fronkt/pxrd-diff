"""A6: conventional indexed cell -> primitive candidates (src/pxrd_diff/centring.py)."""
import sys
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pxrd_diff.centring import (ALLOWED, METRIC_ALLOWED, primitive_candidates,  # noqa: E402
                                reduced, same_lattice)

EV = {"Cu": 11.8, "Fe": 11.8, "Na": 23.5, "Cl": 30.7, "Si": 20.0, "O": 7.3, "Al": 16.6, "Bi": 33.0}


def _vol(species):
    return sum(EV[s] for s in species)


def _prim(struct: Structure) -> Lattice:
    return reduced(struct.get_primitive_structure().lattice)


def _check(conv_struct, system, table=ALLOWED, k_expected=None):
    prim = conv_struct.get_primitive_structure()
    k, cands = primitive_candidates(list(conv_struct.lattice.parameters), system, _vol(
        [str(s) for s in prim.species]), table)
    if k_expected is not None:
        assert k == k_expected, (k, k_expected)
    assert any(same_lattice(Lattice.from_parameters(*c["params"]), _prim(conv_struct)) for c in cands)
    for c in cands:   # every candidate has the primitive volume
        assert abs(Lattice.from_parameters(*c["params"]).volume / prim.lattice.volume - 1) < 1e-3
    return k, cands


def test_fcc_cubic_k4():
    s = Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.61), ["Cu"], [[0, 0, 0]])
    k, cands = _check(s, "cubic", k_expected=4)
    assert len(cands) == 1 and cands[0]["centring"] == "F"


def test_rocksalt_k4_two_species():
    s = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    _check(s, "cubic", k_expected=4)


def test_bcc_k2():
    s = Structure.from_spacegroup("Im-3m", Lattice.cubic(2.87), ["Fe"], [[0, 0, 0]])
    k, cands = _check(s, "cubic", k_expected=2)
    assert cands[0]["centring"] == "I"


def test_c_centred_orthorhombic_candidates_include_c():
    s = Structure.from_spacegroup("Cmcm", Lattice.orthorhombic(3.1, 9.6, 4.2), ["Si", "O"],
                                  [[0, 0.1, 0.25], [0, 0.4, 0.25]])
    k, cands = _check(s, "orthorhombic", k_expected=2)
    assert 1 < len(cands) <= 4 and "C" in {c["centring"] for c in cands}


def test_rhombohedral_hex_setting_k3_given_and_metric():
    s = Structure.from_spacegroup("R-3m", Lattice.hexagonal(4.55, 11.86), ["Bi"], [[0, 0, 0.234]])
    _check(s, "trigonal", k_expected=3)
    # unknown system: the indexer reports the hexagonal metric; METRIC_ALLOWED admits hR
    _check(s, "hexagonal", table=METRIC_ALLOWED, k_expected=3)


def test_primitive_lattice_unchanged():
    # CsCl-type AlCu (a ~ 2.95 A; the volume rule needs a physical cell volume)
    s = Structure.from_spacegroup("Pm-3m", Lattice.cubic(2.95), ["Al", "Cu"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    k, cands = _check(s, "cubic", k_expected=1)
    assert len(cands) == 1 and cands[0]["centring"] == "P"
    assert np.allclose(sorted(cands[0]["params"][:3]), [2.95, 2.95, 2.95], atol=1e-4)
