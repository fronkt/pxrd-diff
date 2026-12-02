"""JAC R3 (Phase 20) V1b, post hoc (after V1): the rows whose A6 candidates change when built from the raw cell.

V1 found that volume_correct() (reference conventional-cell atom count, 9 A^3/atom floor) rescaled 253 of 961
given-system cells, and that 09c candidates built from the raw cells contain the stored cell for 661 patterns
against 509 as run. This script characterises those rows; it is labelled post hoc everywhere it is quoted.
  * why the cells were rescaled: V(true conventional) / n_conv for rows where the RAW cell is strict-correct;
  * the benchmark rows the raw cell gains / loses;
  * on the changed rows: candidate-equals-stored as run / from raw; true-cell, learned-cell and A6 match rates;
    the A6 rate on rows whose candidates equal the stored cell, by number of candidates (to read a projection).

Usage: python paper/submissions/JAC-R3/analysis/v1b_changed_rows.py MODE   (given | unknown)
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
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "src"))
from pxrd_diff.centring import (ALLOWED, METRIC_ALLOWED, estimated_volume,  # noqa: E402
                                primitive_candidates, reduced, same_lattice)

mode = sys.argv[1]
KEY = {"given": ("system", ALLOWED), "unknown": ("pred_system", METRIC_ALLOWED)}[mode]
A6 = {"given": "index_cells_a6_given.json", "unknown": "index_cells_a6_unknown.json"}[mode]
ARM = {"given": "p19a6_indexer", "unknown": "p19a6_indexer_unknown"}[mode]


def flags(arm):
    f = {}
    for sd in (0, 1, 2):
        for line in open(ROOT / f"paper/phase19_results/{arm}_s{sd}.per_sample.jsonl"):
            x = json.loads(line)
            f[(x["material_id"], sd)] = bool(x["match"])
    return f


def strict(p, true):
    lat = Lattice.from_parameters(*p)
    tp = np.array(sorted(true.abc) + sorted(true.angles))
    pp = np.array(sorted(lat.abc) + sorted(lat.angles))
    return abs(lat.volume - true.volume) / true.volume < 0.05 and np.mean(np.abs(tp[:3] - pp[:3])) < 0.3


rows = []
for s in (0, 250, 500, 750):
    rows += json.loads((HERE / f"v1/{mode}_{s}.json").read_text())["rows"]
test = pd.read_csv(ROOT / "data/raw/test.csv").head(1000)
structs = {m: Structure.from_str(c, "cif") for m, c in zip(test["material_id"], test["cif"])}
EV = json.loads((ROOT / "paper/submissions/JAC-R2/analysis/z_from_volume.json").read_text())["summary"][
    "element_volumes_A3"]
a6 = {r["mid"]: r for r in json.loads((ROOT / "paper/phase19_results" / A6).read_text())["rows"]}
F = {"a6": flags(ARM), "oracle": flags("p19_oracle"), "learned": flags("p19_learned")}

gain, lose, vpa_rescaled_correct = [], [], []
changed = []
eq_rate_by_K = defaultdict(lambda: [0, 0])
for r in rows:
    m = r["mid"]
    conv = SpacegroupAnalyzer(structs[m], symprec=0.01).get_conventional_standard_structure()
    true = conv.lattice
    pub_ok = r["vol_err"] < 0.05 and r["len_mae"] < 0.3
    raw_ok = strict(r["raw_params"], true)
    if raw_ok and not pub_ok:
        gain.append(m)
    if pub_ok and not raw_ok:
        lose.append(m)
    if raw_ok and r["vc_k"] > 1:
        vpa_rescaled_correct.append(true.volume / len(conv))
    est = estimated_volume(structs[m].species, EV)
    _, c_raw = primitive_candidates(r["raw_params"], r[KEY[0]], est, KEY[1])
    c_pub = a6[m]["candidates"]
    st = reduced(structs[m].lattice)
    eq_pub = any(same_lattice(Lattice.from_parameters(*c["params"]), st) for c in c_pub)
    eq_raw = any(same_lattice(Lattice.from_parameters(*c["params"]), st) for c in c_raw)
    if eq_pub:
        for sd in (0, 1, 2):
            eq_rate_by_K[len(c_pub)][0] += F["a6"][(m, sd)]
            eq_rate_by_K[len(c_pub)][1] += 1
    if r["vc_k"] > 1:
        changed.append(dict(mid=m, eq_pub=eq_pub, eq_raw=eq_raw, K_raw=len(c_raw), k=r["vc_k"]))

ch = changed
def rate(arm, ids):
    ks = [(m, sd) for m in ids for sd in (0, 1, 2)]
    return round(100 * sum(F[arm][k] for k in ks) / max(len(ks), 1), 1)

newly = [c["mid"] for c in ch if c["eq_raw"] and not c["eq_pub"]]
lost = [c["mid"] for c in ch if c["eq_pub"] and not c["eq_raw"]]
eqK = {K: round(100 * a / b, 1) for K, (a, b) in sorted(eq_rate_by_K.items())}
proj = sum(eqK.get(c["K_raw"], 0) / 100 * 3 for c in ch if c["eq_raw"] and not c["eq_pub"])
out = {
    "mode": mode,
    "benchmark_raw_gains": len(gain), "benchmark_raw_losses": len(lose),
    "rescaled_but_raw_correct": len(vpa_rescaled_correct),
    "true_conv_V_per_atom_of_those": {"median": round(float(np.median(vpa_rescaled_correct)), 2) if vpa_rescaled_correct else None,
                                      "max": round(float(np.max(vpa_rescaled_correct)), 2) if vpa_rescaled_correct else None},
    "changed_rows": len(ch), "changed_k_counts": dict(Counter(c["k"] for c in ch)),
    "changed_eq_stored_as_run": sum(c["eq_pub"] for c in ch), "changed_eq_stored_from_raw": sum(c["eq_raw"] for c in ch),
    "newly_recovered": len(newly), "recovery_lost": len(lost),
    "newly_recovered_K_raw": dict(Counter(c["K_raw"] for c in ch if c["mid"] in set(newly))),
    "rates_on_changed_rows_pct": {"a6_as_run": rate("a6", [c["mid"] for c in ch]),
                                  "true_cell": rate("oracle", [c["mid"] for c in ch]),
                                  "learned_cell": rate("learned", [c["mid"] for c in ch])},
    "rates_on_newly_recovered_pct": {"a6_as_run": rate("a6", newly), "true_cell": rate("oracle", newly),
                                     "learned_cell": rate("learned", newly)},
    "a6_rate_where_candidate_equals_stored_by_K_pct": eqK,
    "post_hoc_projection_extra_matches": round(proj, 0),
    "post_hoc_projection_note": "newly recovered rows x A6 as-run rate on recovered rows with the same number of "
                                "candidates; not a measurement",
}
(HERE / f"v1b_changed_rows_{mode}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
