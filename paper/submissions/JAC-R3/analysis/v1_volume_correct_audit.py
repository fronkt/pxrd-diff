"""JAC R3 (Phase 20) V1: what volume_correct() and the reference atom count contribute (CPU).

Registered before running (Phase 20, PREREGISTRATION.md). Inputs: the instrumented reruns of
scripts/09_index_benchmark.py in v1/ (given: --system-mode given, topk 1; unknown: --system-mode unknown
--unknown-rule dewolff), 4 shards each of 250 rows, which record per row the factor k applied by
volume_correct (`vc_k`), the indexer's cell before it (`raw_params`) and the reference conventional-cell
atom count it used (`n_conv_atoms`).

1. Reproduction: each row's pred_params must equal the stored file's (1e-3); otherwise report and stop.
2. Stand-alone benchmark: rows with k > 1, strict matches with k > 1, and the strict rate / length MAE
   when the raw cell is graded instead (no atom count used).
3. A6 arms: rebuild the 09c candidates from the raw cells; rows whose candidate set changes; count of
   "candidate equals stored cell" (published 509 given / 465 unknown); A6-arm matches (3 seeds) in the
   changed rows = the most the A6 result can move. Decision rule: < 54 structure-seeds per arm -> keep.

Usage: python paper/submissions/JAC-R3/analysis/v1_volume_correct_audit.py
"""
from __future__ import annotations

import json
import sys
import warnings
from collections import Counter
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

STORED = {"given": ROOT / "paper/phase9_results/index_benchmark_v2_native.json",
          "unknown": ROOT / "paper/phase15_results/index_cells_test1000_unknown.json"}
A6 = {"given": ROOT / "paper/phase19_results/index_cells_a6_given.json",
      "unknown": ROOT / "paper/phase19_results/index_cells_a6_unknown.json"}
A6_ARM = {"given": "p19a6_indexer", "unknown": "p19a6_indexer_unknown"}
KEY = {"given": ("system", ALLOWED), "unknown": ("pred_system", METRIC_ALLOWED)}
BOUND = 54          # registered: 1.8 points of 3000 structure-seeds


def merged(mode):
    rows = []
    for s in (0, 250, 500, 750):
        rows += json.loads((HERE / f"v1/{mode}_{s}.json").read_text())["rows"]
    return rows


def sorted_params(lat):
    return np.array(sorted(lat.abc) + sorted(lat.angles))


def strict(pred: Lattice, true: Lattice):
    tp, pp = sorted_params(true), sorted_params(pred)
    len_mae = float(np.mean(np.abs(tp[:3] - pp[:3])))
    vol_err = abs(pred.volume - true.volume) / true.volume
    return (vol_err < 0.05 and len_mae < 0.3), len_mae


def main():
    test = pd.read_csv(ROOT / "data/raw/test.csv").head(1000)
    structs = {m: Structure.from_str(c, "cif") for m, c in zip(test["material_id"], test["cif"])}
    true_conv = {m: SpacegroupAnalyzer(s, symprec=0.01).get_conventional_standard_structure().lattice
                 for m, s in structs.items()}
    EV = json.loads((ROOT / "paper/submissions/JAC-R2/analysis/z_from_volume.json").read_text())[
        "summary"]["element_volumes_A3"]
    report = {}
    for mode in (sys.argv[1:] or ["given", "unknown"]):
        rows = merged(mode)
        stored = {r["mid"]: r for r in json.loads(STORED[mode].read_text())["rows"]}
        mism = [r["mid"] for r in rows if r["mid"] not in stored or
                np.max(np.abs(np.array(r["pred_params"]) - np.array(stored[r["mid"]]["pred_params"]))) > 1e-3]
        missing = sorted(set(stored) - {r["mid"] for r in rows})
        rep = {"rows_rerun": len(rows), "rows_stored": len(stored), "pred_params_mismatch": len(mism),
               "mismatch_examples": mism[:10], "rows_missing_in_rerun": len(missing)}
        if mism or missing:
            report[mode] = rep
            print(mode, "REPRODUCTION FAILED", rep, flush=True)
            continue

        # 2. stand-alone benchmark
        kc = Counter(r["vc_k"] for r in rows)
        pub_ok = [r for r in rows if r["vol_err"] < 0.05 and r["len_mae"] < 0.3]
        raw_ok, raw_mae = 0, []
        for r in rows:
            ok, mae = strict(Lattice.from_parameters(*r["raw_params"]), true_conv[r["mid"]])
            raw_ok += ok
            raw_mae.append(mae)
        rep.update({
            "vc_k_counts": dict(sorted(kc.items())),
            "strict_published_pct": round(100 * len(pub_ok) / 1000, 1),
            "strict_published_with_k_gt1": sum(r["vc_k"] > 1 for r in pub_ok),
            "strict_raw_cell_pct": round(100 * raw_ok / 1000, 1),
            "len_mae_published": round(float(np.mean([r["len_mae"] for r in rows])), 4),
            "len_mae_raw": round(float(np.mean(raw_mae)), 4),
        })

        # 3. A6 candidates from the raw cells
        key, table = KEY[mode]
        a6 = {r["mid"]: r for r in json.loads(A6[mode].read_text())["rows"]}
        changed, eq_pub, eq_raw = set(), 0, 0
        for r in rows:
            m = r["mid"]
            est = estimated_volume(structs[m].species, EV)
            k_raw, c_raw = primitive_candidates(r["raw_params"], r[key], est, table)
            c_pub = a6[m]["candidates"]
            same = (len(c_raw) == len(c_pub) and all(
                any(same_lattice(Lattice.from_parameters(*x["params"]), Lattice.from_parameters(*y["params"]))
                    for y in c_pub) for x in c_raw))
            if not same:
                changed.add(m)
            true = reduced(structs[m].lattice)
            eq_pub += any(same_lattice(Lattice.from_parameters(*c["params"]), true) for c in c_pub)
            eq_raw += any(same_lattice(Lattice.from_parameters(*c["params"]), true) for c in c_raw)
        flags = {}
        for sd in (0, 1, 2):
            for line in open(ROOT / f"paper/phase19_results/{A6_ARM[mode]}_s{sd}.per_sample.jsonl"):
                x = json.loads(line)
                flags[(x["material_id"], sd)] = bool(x["match"])
        at_risk = sum(flags.get((m, sd), False) for m in changed for sd in (0, 1, 2))
        total = sum(flags.values())
        rep.update({
            "a6_rows_candidates_changed_by_raw_cell": len(changed),
            "a6_rows_changed_with_k_gt1": sum(1 for r in rows if r["mid"] in changed and r["vc_k"] > 1),
            "a6_candidate_equals_stored_published_recount": eq_pub,
            "a6_candidate_equals_stored_from_raw": eq_raw,
            "a6_arm_matches_total": total,
            "a6_arm_matches_in_changed_rows": at_risk,
            "a6_rate_published_pct": round(100 * total / 3000, 1),
            "a6_rate_if_all_changed_lost_pct": round(100 * (total - at_risk) / 3000, 1),
            "decision": "keep (bound < 54)" if at_risk < BOUND else "STOP: ask the author (bound >= 54)",
        })
        report[mode] = rep
        print(mode, json.dumps(rep, indent=1), flush=True)
    out = HERE / "v1_volume_correct_audit.json"
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(report)
    out.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
