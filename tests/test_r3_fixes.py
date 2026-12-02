"""JAC R3 (Phase 20) fixes: metric-tensor check (M1) and volume_correct_k bookkeeping (V1)."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pxrd_diff.eval import metric_tensor_positive_definite  # noqa: E402


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("lp", [
    (4.0, 4.0, 4.0, 90, 90, 90),        # cubic
    (3.0, 3.0, 5.0, 90, 90, 120),       # hexagonal
    (5.0, 6.0, 7.0, 80, 95, 105),       # triclinic
    (4.0, 5.0, 6.0, 90, 90, 170),       # extreme but real
    (4.0, 4.0, 4.0, 109.47, 109.47, 109.47),  # primitive cell of bcc
])
def test_real_cells_pass_and_match_pymatgen_volume(lp):
    assert metric_tensor_positive_definite(lp)
    a, b, c, al, be, ga = lp
    ca, cb, cg = (math.cos(math.radians(x)) for x in (al, be, ga))
    v = a * b * c * math.sqrt(1 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg)
    assert Lattice.from_parameters(*lp).volume == pytest.approx(v, rel=1e-6)


@pytest.mark.parametrize("lp", [
    (4.0, 4.0, 4.0, 120, 120, 120),     # flat: det G = 0
    (4.0, 4.0, 4.0, 170, 170, 170),     # impossible
    (4.0, 5.0, 6.0, 30, 30, 100),       # each angle in range, together impossible
    (4.0, 5.0, 6.0, 0, 90, 90),
    (0.0, 5.0, 6.0, 90, 90, 90),
])
def test_impossible_cells_fail(lp):
    assert not metric_tensor_positive_definite(lp)


def test_pymatgen_silently_flattens_an_impossible_cell():
    """The reason for the check: from_parameters does not raise, it returns a degenerate cell."""
    lat = Lattice.from_parameters(4.0, 5.0, 6.0, 30, 30, 100)
    assert abs(lat.volume) < 1e-6 * 4.0 * 5.0 * 6.0 or not np.allclose(lat.angles, (30, 30, 100), atol=0.5)


def test_is_valid_lattice_uses_the_metric_check():
    s03 = _load_script("03_sample.py")
    assert s03.is_valid_lattice(np.array([4.0, 4.0, 4.0, 90, 90, 90]))
    assert not s03.is_valid_lattice(np.array([4.0, 5.0, 6.0, 30, 30, 100]))


def test_same_lattice_rejects_a_sublattice():
    """find_mapping alone maps the F-lattice primitive cell into a cubic P cell of half its volume."""
    from pxrd_diff.centring import reduced, same_lattice
    prim_f = reduced(Lattice.from_parameters(4.41289, 4.41289, 4.41289, 60, 60, 60))   # a_conv = 6.2408
    sub = Lattice.cubic(3.1204)                                                       # half the volume
    assert sub.find_mapping(prim_f, ltol=0.02, atol=1.0) is not None             # the pymatgen behaviour
    assert not same_lattice(sub, prim_f)
    other_basis = Lattice(np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]]) @ prim_f.matrix)  # det 1
    assert same_lattice(reduced(other_basis), prim_f)


def test_volume_correct_k_reports_the_factor():
    s09 = _load_script("09_index_benchmark.py")
    lat = Lattice.cubic(4.0)                                   # 64 A^3
    out, k = s09.volume_correct_k(lat, 4)                      # 16 A^3/atom >= 9
    assert k == 1 and out.volume == pytest.approx(64.0)
    out, k = s09.volume_correct_k(lat, 10)                     # 6.4 -> k = 2 (12.8)
    assert k == 2 and out.volume == pytest.approx(128.0, rel=1e-6)
    assert s09.volume_correct(lat, 10).volume == pytest.approx(out.volume)
