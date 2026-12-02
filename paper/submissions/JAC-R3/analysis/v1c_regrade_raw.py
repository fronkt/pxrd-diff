"""JAC R3 (Phase 20) V1c: the stand-alone indexing benchmark graded on the indexer's own cells.

Registered rule (Phase 20, V1, PREREGISTRATION.md): if the raw-cell strict rate differs from the published one by more
than 0.5 point, Section 3.6 and Figure 2 report the raw-cell numbers. V1 found 49.5 % against 48.8 % with the
system given, so this script regrades both modes from the instrumented reruns in v1/, with the grading of
scripts/09_index_benchmark.py (strict: volume error < 5 % and mean sorted-length error < 0.3 A against the
conventional standard cell; consistent: >= 90 % of lines indexed and volume ratio within 0.08 of 1, 2, 3, 4, 6 or 8),
using `raw_params` (no atom count) and, as a check, `pred_params` (must reproduce the published file).

Writes index_benchmark_r3_raw_{given,unknown}.json (benchmark format: overall, per_system, rows) and
index_r3_raw_unknown_vs_given.json (paired comparison) beside this file.

Usage: python paper/submissions/JAC-R3/analysis/v1c_regrade_raw.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.stats import binomtest

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts/09_index_benchmark.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
PUBLISHED = {"given": ROOT / "paper/phase9_results/index_benchmark_v2_native.json",
             "unknown": ROOT / "paper/phase15_results/index_cells_test1000_unknown.json"}


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def grade(r, true_lat, params):
    lat = Lattice.from_parameters(*params)
    tp, pp = B.sorted_params(true_lat), B.sorted_params(lat)
    vr = true_lat.volume / lat.volume
    ratio = vr if vr >= 1 else 1.0 / vr
    near_int = min(abs(ratio - k) for k in (1, 2, 3, 4, 6, 8))
    out = dict(r)
    out.update(pred_params=[round(float(x), 4) for x in lat.parameters],
               len_mae=round(float(np.mean(np.abs(tp[:3] - pp[:3]))), 4),
               ang_mae=round(float(np.mean(np.abs(tp[3:] - pp[3:]))), 3),
               vol_err=round(float(abs(lat.volume - true_lat.volume) / true_lat.volume), 4),
               vol_ratio=round(float(vr), 3),
               consistent=bool(r["indexed_frac"] >= 0.9 and near_int < 0.08))
    return out


def aggregate(rows, systems, mode):
    success = lambda x: x["vol_err"] < 0.05 and x["len_mae"] < 0.3
    by = {r["mid"]: r for r in rows}
    per = defaultdict(list)
    for mid, s in systems.items():
        per[s].append(by.get(mid))
    summary = {}
    for s in B.SYSTEMS:
        recs = per.get(s, [])
        if not recs:
            continue
        ok = [r for r in recs if r is not None]
        mean = lambda key: round(float(np.mean([r[key] for r in ok])), 4) if ok else float("nan")
        summary[s] = dict(n=len(recs), n_indexed=len(ok),
                          strict_pct=round(100 * sum(success(r) for r in ok) / len(recs), 1),
                          consistent_pct=round(100 * sum(r["consistent"] for r in ok) / len(recs), 1),
                          len_mae=mean("len_mae"), ang_mae=mean("ang_mae"),
                          system_correct_pct=round(100 * sum(r["system_correct"] for r in ok) / len(recs), 1))
    n = len(systems)
    k = sum(success(r) for r in rows)
    overall = dict(n=n, n_indexed=len(rows), system_mode=mode, overall_strict_pct=round(100 * k / n, 1),
                   overall_strict_ci95=wilson(k, n),
                   overall_consistent_pct=round(100 * sum(r["consistent"] for r in rows) / n, 1),
                   overall_len_mae=round(float(np.mean([r["len_mae"] for r in rows])), 4),
                   system_correct_pct=round(100 * sum(r["system_correct"] for r in rows) / n, 1))
    return overall, summary, {r["mid"] for r in rows if success(r)}


def main():
    test = pd.read_csv(ROOT / "data/raw/test.csv").head(1000)
    systems, true = {}, {}
    for m, c in zip(test["material_id"], test["cif"]):
        sga = SpacegroupAnalyzer(Structure.from_str(c, "cif"), symprec=0.01)
        systems[m] = sga.get_crystal_system()
        true[m] = sga.get_conventional_standard_structure().lattice
    solved = {}
    report = {}
    for mode in ("given", "unknown"):
        rows = []
        for s in (0, 250, 500, 750):
            rows += json.loads((HERE / f"v1/{mode}_{s}.json").read_text())["rows"]
        pub = json.loads(PUBLISHED[mode].read_text())["overall"]
        o_chk, _, _ = aggregate([grade(r, true[r["mid"]], r["pred_params"]) for r in rows], systems, mode)
        assert o_chk["overall_strict_pct"] == pub["overall_strict_pct"], (mode, o_chk, pub)
        raw_rows = [grade(r, true[r["mid"]], r["raw_params"]) for r in rows]
        overall, per_system, solved[mode] = aggregate(raw_rows, systems, mode)
        overall.update(graded_cell="raw indexer cell (no volume_correct, no atom count)",
                       published_strict_pct=pub["overall_strict_pct"], published_len_mae=pub["overall_len_mae"],
                       published_consistent_pct=pub["overall_consistent_pct"])
        (HERE / f"index_benchmark_r3_raw_{mode}.json").write_text(
            json.dumps(dict(overall=overall, per_system=per_system, rows=raw_rows), indent=1))
        report[mode] = dict(overall=overall, per_system=per_system)
    paired = sorted(solved["given"] | solved["unknown"])
    gains = len(solved["unknown"] - solved["given"])
    losses = len(solved["given"] - solved["unknown"])
    comp = dict(strict_given=len(solved["given"]), strict_unknown=len(solved["unknown"]),
                unknown_gains=gains, unknown_losses=losses,
                mcnemar_p=float(binomtest(gains, gains + losses, 0.5).pvalue), n_either=len(paired))
    (HERE / "index_r3_raw_unknown_vs_given.json").write_text(json.dumps(comp, indent=1))
    report["unknown_vs_given"] = comp
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
