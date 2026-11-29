"""Why the indexer arm scores below the null arm: a cell / atom-count mismatch for centred lattices.

The classical indexer returns (and was benchmarked against) the CONVENTIONAL cell
(scripts/09_index_benchmark.py compares with get_conventional_standard_structure()). The
dataset cell is the stored MP-20 cell, which is primitive for 994 of the 1000 test materials,
and the sampler takes its atom count from the dataset cell. For a centred lattice (A/B/C/I, R, F)
the indexer arm therefore asks the model to fill a cell k = 2, 3 or 4 times the primitive volume
with the primitive atom count; no such structure can match. scripts/03_sample.py has done this in
every version of the indexer arm (hat5032 v1, R1 v22, Phase 18 v30, Phase 19 G4).

Sections (n = 1000 test materials; arms pooled over seeds 0-2, paper matcher):
  1. match rate by k = V(indexed cell) / V(dataset cell), all Phase 19 arms + the Phase 18 indexer;
  2. k by the true lattice centring (space-group letter of the stored structure);
  3. a no-truth fix, checked offline: pick k from the composition-estimated volume
     (z_from_volume.json element volumes) among the centrings the crystal system allows, convert
     the conventional cell to each primitive candidate with that k, Niggli-reduce, and count how
     often a candidate equals the dataset cell (Lattice.find_mapping, ltol 0.02, atol 1 deg).

Usage: python indexer_breakdown.py REPO OUT_JSON
"""
from __future__ import annotations

import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1])
P19, P18 = REPO / "paper/phase19_results", REPO / "paper/phase18_results"
SEEDS = (0, 1, 2)
GIVEN = REPO / "paper/phase9_results/index_benchmark_v2_native.json"       # indexer arm
UNKNOWN = REPO / "paper/phase15_results/index_cells_test1000_unknown.json"  # indexer-unknown arm
EV = json.loads((REPO / "paper/submissions/JAC-R2/analysis/z_from_volume.json").read_text())[
    "summary"]["element_volumes_A3"]

H = 0.5
CENT = {  # rows = primitive basis vectors in conventional fractional coordinates
    "P": np.eye(3),
    "I": np.array([[-H, H, H], [H, -H, H], [H, H, -H]]),
    "F": np.array([[0, H, H], [H, 0, H], [H, H, 0]]),
    "C": np.array([[H, H, 0], [-H, H, 0], [0, 0, 1]]),
    "A": np.array([[1, 0, 0], [0, H, H], [0, -H, H]]),
    "B": np.array([[H, 0, H], [0, 1, 0], [-H, 0, H]]),
    "R": np.array([[2 / 3, 1 / 3, 1 / 3], [-1 / 3, 1 / 3, 1 / 3], [-1 / 3, -2 / 3, 1 / 3]]),  # obverse
}
MULT = {"P": 1, "I": 2, "F": 4, "C": 2, "A": 2, "B": 2, "R": 3}
ALLOWED = {"cubic": "PIF", "tetragonal": "PI", "orthorhombic": "PCABIF", "hexagonal": "P",
           "trigonal": "PR", "monoclinic": "PCAI", "triclinic": "P"}


def same_cell(a: Lattice, b: Lattice) -> bool:
    return a.find_mapping(b, ltol=0.02, atol=1.0) is not None


def k_bin(v_idx: float, v_ds: float) -> str:
    k = v_idx / v_ds
    return next((f"k={t}" for t in (1, 2, 3, 4) if abs(k / t - 1) < 0.03), "other")


def load(fmt: str):
    rows = {}
    for s in SEEDS:
        for line in Path(fmt.format(s=s)).read_text().splitlines():
            r = json.loads(line)
            rows[(r["material_id"], r["seed"])] = r
    return rows


test = pd.read_csv(REPO / "data/raw/test.csv").head(1000)
ds = {mid: Structure.from_str(cif, "cif") for mid, cif in zip(test["material_id"], test["cif"])}
given = {r["mid"]: r for r in json.loads(GIVEN.read_text())["rows"]}
unknown = {r["mid"]: r for r in json.loads(UNKNOWN.read_text())["rows"]}
out = {}

# ---- 1. match rate by k ---------------------------------------------------------------
kb = {m: ("not indexed" if not given.get(m, {}).get("pred_params")
          else k_bin(Lattice.from_parameters(*given[m]["pred_params"]).volume, s.lattice.volume))
      for m, s in ds.items()}
arms = {f"p19_{a}": load(str(P19 / f"p19_{a}_s{{s}}.per_sample.jsonl"))
        for a in ("indexer", "indexer_unknown", "oracle", "learned", "null")}
arms["v30_indexer (Phase 18)"] = load(str(P18 / "v30_indexer_s{s}.per_sample.jsonl"))
GROUPS = ("k=1", "k=2", "k=3", "k=4", "other", "not indexed")
sec1 = {g: {"materials": sum(v == g for v in kb.values())} for g in GROUPS}
for a, rows in arms.items():
    hit, n = Counter(), Counter()
    for (m, _), r in rows.items():
        n[kb[m]] += 1
        hit[kb[m]] += bool(r["match"])
    for g in GROUPS:
        sec1[g][a] = round(100 * hit[g] / n[g], 1) if n[g] else None
out["match_by_k"] = sec1

# ---- 2. k by true centring ------------------------------------------------------------
sec2 = defaultdict(Counter)
n_prim = 0
for m, s in ds.items():
    sga = SpacegroupAnalyzer(s, symprec=0.01)
    n_prim += len(sga.find_primitive()) == len(s)
    sec2[sga.get_space_group_symbol()[0]][kb[m]] += 1
out["k_by_centring"] = {c: dict(v) for c, v in sorted(sec2.items())}
out["stored_cell_primitive"] = n_prim

# ---- 3. offline check of the no-truth centring fix ------------------------------------
def fix_check(cells: dict, system_key: str) -> dict:
    t = Counter()
    for m, s in ds.items():
        r = cells.get(m)
        if not r or not r.get("pred_params"):
            t["not_indexed"] += 1
            continue
        true = s.lattice.get_niggli_reduced_lattice()
        conv = Lattice.from_parameters(*r["pred_params"])
        allowed = ALLOWED[r[system_key]]
        t["as_run_cell_correct"] += same_cell(conv.get_niggli_reduced_lattice(), true)
        v_est = sum(EV[str(sp)] for sp in s.species)            # composition only
        k = min({MULT[c] for c in allowed}, key=lambda k: abs(np.log(conv.volume / k / v_est)))
        cands = []
        for c in allowed:
            if MULT[c] == k:
                p = Lattice(CENT[c] @ conv.matrix).get_niggli_reduced_lattice()
                if not any(same_cell(p, q) for q in cands):
                    cands.append(p)
        t[f"n_candidates={len(cands)}"] += 1
        t["fixed_cell_correct"] += any(same_cell(p, true) for p in cands)
        t["upper_bound_any_centring"] += any(
            same_cell(Lattice(CENT[c] @ conv.matrix).get_niggli_reduced_lattice(), true) for c in allowed)
    return dict(sorted(t.items()))


out["fix_check"] = {"given_system": fix_check(given, "system"),
                    "unknown_system": fix_check(unknown, "pred_system")}

Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
names = list(arms)
print(f"{'group':12s} {'mats':>5s} " + " ".join(f"{a[:18]:>18s}" for a in names))
for g, r in sec1.items():
    print(f"{g:12s} {r['materials']:5d} " + " ".join(
        f"{'-' if r[a] is None else r[a]:>18}" for a in names))
print("stored MP-20 cell is primitive:", n_prim, "/ 1000")
print("k by true centring:", out["k_by_centring"])
print("fix check:", json.dumps(out["fix_check"], indent=1))
