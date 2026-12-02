"""A6 indexer arms (primitive candidate cells): the registered k-split plus two post-hoc splits.

Registered with A6 (PREREGISTRATION.md, commit fbc7097): the paper-matcher rates and McNemar pairs are in
r2_stats.py; this script adds the k-split, where k = V(cell as indexed) / V(stored cell), the same
grouping as indexer_breakdown.py, for the A6 arms beside the as-run arms and the oracle.

Post hoc (labelled as such in the paper):
  - recovered: patterns where a candidate cell equals the stored cell (find_mapping, 2 %, 1 deg)
    versus not, A6 against the oracle on the same structure-seeds;
  - estimated Z_f (Q3): an A6 match counts only if Z_f estimated from the indexed cell's volume
    with the per-element volumes equals the true Z_f in that cell (z_from_volume.json
    z_est_idx_cell == z_target_idx), i.e. the cell contents would have been right without being given.

Usage: python a6_analysis.py REPO OUT_JSON
"""
from __future__ import annotations

import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd
from pymatgen.core import Lattice, Structure

warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
from stats_ci import mcnemar, wilson   # noqa: E402
from pxrd_diff.centring import reduced, same_lattice   # noqa: E402

P19 = REPO / "paper/phase19_results"
SEEDS = (0, 1, 2)
ANA = REPO / "paper/submissions/JAC-R2/analysis"
z = {r["mid"]: r for r in json.loads((ANA / "z_from_volume.json").read_text())["rows"]}
given = {r["mid"]: r for r in json.loads((REPO / "paper/phase9_results/index_benchmark_v2_native.json").read_text())["rows"]}
a6cells = {m: {r["mid"]: r for r in json.loads((P19 / f"index_cells_a6_{m}.json").read_text())["rows"]}
           for m in ("given", "unknown")}
test = pd.read_csv(REPO / "data/raw/test.csv").head(1000)
ds = {mid: Structure.from_str(cif, "cif") for mid, cif in zip(test["material_id"], test["cif"])}


def load(tag):
    rows = {}
    for s in SEEDS:
        for line in (P19 / f"{tag}_s{s}.per_sample.jsonl").read_text().splitlines():
            r = json.loads(line)
            rows[(r["material_id"], r["seed"])] = r
    return rows


def kbin(m):
    r = given.get(m)
    if not r or not r.get("pred_params"):
        return "not indexed"
    k = Lattice.from_parameters(*r["pred_params"]).volume / ds[m].lattice.volume
    return next((f"k={t}" for t in (1, 2, 3, 4) if abs(k / t - 1) < 0.03), "other")


def recovered(mode, m):
    cands = a6cells[mode][m]["candidates"]
    true = reduced(ds[m].lattice)
    return any(same_lattice(Lattice.from_parameters(*c["params"]), true) for c in cands)


arms = {t: load(t) for t in ("p19a6_indexer", "p19a6_indexer_unknown", "p19_indexer",
                             "p19_indexer_unknown", "p19_oracle", "p19_learned")}
keys = sorted(arms["p19_oracle"])
out = {}

# ---- registered: k-split -------------------------------------------------------------------
kb = {m: kbin(m) for m in ds}
GROUPS = ("k=1", "k=2", "k=3", "k=4", "other", "not indexed")
sec = {}
for g in GROUPS:
    ks = [k for k in keys if kb[k[0]] == g]
    sec[g] = {"materials": len({k[0] for k in ks}),
              **{a: round(100 * sum(bool(rows[k]["match"]) for k in ks) / len(ks), 1) if ks else None
                 for a, rows in arms.items()}}
out["match_by_k_registered"] = sec

# ---- post hoc: recovered vs not --------------------------------------------------------------
rec = {}
for mode, tag in (("given", "p19a6_indexer"), ("unknown", "p19a6_indexer_unknown")):
    flag = {m: recovered(mode, m) for m in ds}
    res = {}
    for name, sel in (("cell recovered", True), ("cell not recovered", False)):
        ks = [k for k in keys if flag[k[0]] == sel]
        a6 = sum(bool(arms[tag][k]["match"]) for k in ks)
        orc = sum(bool(arms["p19_oracle"][k]["match"]) for k in ks)
        both = sum(bool(arms[tag][k]["match"]) and bool(arms["p19_oracle"][k]["match"]) for k in ks)
        res[name] = {"materials": sum(v == sel for v in flag.values()), "pairs": len(ks),
                     "a6_pct": round(100 * a6 / len(ks), 1), "oracle_pct": round(100 * orc / len(ks), 1),
                     "a6_only": a6 - both, "oracle_only": orc - both}
    out[f"recovered_split_{mode}_posthoc"] = res

# ---- post hoc: estimated Z_f (Q3) for the given-system A6 arm -------------------------------
def z_ok(m):
    r = z[m]
    return bool(r.get("indexed") and r.get("idx_cell_whole") and r.get("z_est_idx_cell") == r.get("z_target_idx"))


for tag in ("p19a6_indexer",):
    x = sum(bool(arms[tag][k]["match"]) and z_ok(k[0]) for k in keys)
    p, lo, hi = wilson(x, len(keys))
    out[f"{tag}_match_with_estimated_Z_posthoc"] = dict(x=x, n=len(keys), pct=round(p, 2), ci=[round(lo, 2), round(hi, 2)])

# ---- per-system rates (post hoc), A6 arms ------------------------------------------------------
system = {m: r["system"] for m, r in z.items()}
nsys = Counter(system[m] for m in ds)
out["by_system_posthoc"] = {
    tag: {s: round(100 * sum(bool(arms[tag][k]["match"]) for k in keys if system[k[0]] == s) / (3 * nsys[s]), 1)
          for s in ("cubic", "hexagonal", "trigonal", "tetragonal", "orthorhombic", "monoclinic", "triclinic")}
    for tag in ("p19a6_indexer", "p19a6_indexer_unknown")}

Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
