"""JAC R3 (Phase 20) P1: polymorphs (CPU, descriptive; registered before running: Phase 20, PREREGISTRATION.md).

Subsets of the first 1000 MP-20 test structures:
  poly : the reduced formula also occurs in the MP-20 training set (another MP entry = another polymorph);
  same : poly AND some training entry of that formula has the same number of atoms in its stored cell
         (identical cell contents, so the null-pattern input cannot tell the two apart);
  rest : formula absent from training.
Per arm (learned, null, oracle, A6 indexer, A6 indexer unknown; three seeds pooled; paper matcher flags from
per_sample.jsonl): match rate per subset, and McNemar learned vs null (paired by structure and seed).
For learned and null on the poly rows: does the selected structure match a TRAINING polymorph of the same formula
(paper matcher settings) instead of the test structure?
The test-set pairs with identical cell contents are listed individually.

Usage: python paper/submissions/JAC-R3/analysis/p1_polymorphs.py  (writes p1_polymorphs.json beside this file)
"""
from __future__ import annotations

import json
import warnings
from collections import defaultdict
from pathlib import Path

import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from scipy.stats import binomtest

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[4]
RES = ROOT / "paper/phase19_results"
OUT = Path(__file__).with_name("p1_polymorphs.json")
ARMS = ["p19_learned", "p19_null", "p19_oracle", "p19a6_indexer", "p19a6_indexer_unknown"]
SEEDS = (0, 1, 2)
MATCHER = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=False, scale=True,
                           attempt_supercell=True)


def flags(arm):
    out = {}
    for sd in SEEDS:
        for line in open(RES / f"{arm}_s{sd}.per_sample.jsonl"):
            r = json.loads(line)
            out[(r["material_id"], sd)] = bool(r["match"])
    return out


def mcnemar(a, b, keys):
    n10 = sum(a[k] and not b[k] for k in keys)
    n01 = sum(b[k] and not a[k] for k in keys)
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return {"learned_only": n10, "null_only": n01, "p_exact": float(p)}


def main():
    test = pd.read_csv(ROOT / "data/raw/test.csv").head(1000)
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    n_test = {m: len(Structure.from_str(c, "cif")) for m, c in zip(test["material_id"], test["cif"])}
    train_by_formula = defaultdict(list)
    for f, c in zip(train["pretty_formula"], train["cif"]):
        train_by_formula[f].append(c)
    train_natoms = {f: {len(Structure.from_str(c, "cif")) for c in cs} for f, cs in train_by_formula.items()}

    subset = {}
    for m, f in zip(test["material_id"], test["pretty_formula"]):
        if f not in train_by_formula:
            subset[m] = "rest"
        else:
            subset[m] = "same" if n_test[m] in train_natoms[f] else "poly_diff_count"
    poly_ids = {m for m, s in subset.items() if s != "rest"}
    same_ids = {m for m, s in subset.items() if s == "same"}
    rest_ids = {m for m, s in subset.items() if s == "rest"}

    F = {arm: flags(arm) for arm in ARMS}
    keysets = {sub: [(m, sd) for m in ids for sd in SEEDS]
               for sub, ids in (("poly", poly_ids), ("same", same_ids), ("rest", rest_ids))}
    rates = {sub: {arm: round(100 * sum(F[arm][k] for k in ks) / len(ks), 1) for arm in ARMS} | {"n_structures": len(ks) // 3}
             for sub, ks in keysets.items()}
    mcn = {sub: mcnemar(F["p19_learned"], F["p19_null"], ks) for sub, ks in keysets.items()}

    # Training-polymorph capture on the poly rows
    formula = dict(zip(test["material_id"], test["pretty_formula"]))
    train_structs = {f: [Structure.from_str(c, "cif") for c in train_by_formula[f]]
                     for f in {formula[m] for m in poly_ids}}
    capture = {}
    for arm in ("p19_learned", "p19_null"):
        tally = defaultdict(int)
        for sd in SEEDS:
            for line in open(RES / f"{arm}_s{sd}.structs.jsonl"):
                r = json.loads(line)
                m = r["material_id"]
                if m not in poly_ids:
                    continue
                pred = Structure.from_str(r["cif"], "cif")
                hit_train = False
                for t in train_structs[formula[m]]:
                    try:
                        if MATCHER.fit(pred, t):
                            hit_train = True
                            break
                    except Exception:
                        pass
                hit_test = F[arm][(m, sd)]
                tally["test_and_train" if hit_test and hit_train else "test_only" if hit_test
                      else "train_only" if hit_train else "neither"] += 1
                if m in same_ids:
                    tally["same:" + ("train_only" if hit_train and not hit_test else
                                     "test" if hit_test else "neither_or_both")] += 1
        capture[arm] = dict(sorted(tally.items()))
        print(arm, capture[arm], flush=True)

    # test-set pairs with identical cell contents
    groups = defaultdict(list)
    for m in test["material_id"]:
        groups[(formula[m], n_test[m])].append(m)
    pairs = {f"{k[0]} ({k[1]} atoms)": {m: {arm: [F[arm][(m, sd)] for sd in SEEDS] for arm in ARMS} for m in ms}
             for k, ms in groups.items() if len(ms) >= 2}

    out = {"subsets": {"poly": len(poly_ids), "same": len(same_ids), "rest": len(rest_ids)},
           "match_rate_pct": rates, "mcnemar_learned_vs_null": mcn,
           "train_polymorph_capture_poly_rows": capture, "test_pairs_identical_contents": pairs,
           "matcher": "ltol 0.2, stol 0.3, angle_tol 5, attempt_supercell, scale (paper matcher)"}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("subsets", "match_rate_pct", "mcnemar_learned_vs_null")}, indent=1))


if __name__ == "__main__":
    main()
