"""Phase 19 results table for the R2 manuscript (Table 2) and the per-system split, from the released files.

Per arm (pooled over seeds 0-2, n = 3000 structure-seeds): paper-matcher match with Wilson 95 % CI and
per-seed rates, DiffCSP-matcher match (pooled), all-correct, sg@0.1, and the means over seeds of the
RMSD median, R_wp and Pearson from each run's aggregate JSON. Then match % by crystal system.
Arms that are not on disk yet are listed as pending.

Usage: python p19_table.py REPO OUT_MD
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "scripts"))
from stats_ci import wilson   # noqa: E402

P19 = REPO / "paper/phase19_results"
SEEDS = (0, 1, 2)
ARMS = [("Null pattern, cell generated (1 sample)", "p19_null", 1),
        ("Learned cell (pattern-conditioned)", "p19_learned", 20),
        ("Indexer cell, crystal system given (A6)", "p19a6_indexer", 20),
        ("Indexer cell, crystal system unknown (A6)", "p19a6_indexer_unknown", 20),
        ("Indexer cell, system given (as run, centring bug)", "p19_indexer", 20),
        ("Indexer cell, system unknown (as run, centring bug)", "p19_indexer_unknown", 20),
        ("True cell (oracle)", "p19_oracle", 20)]
SYSTEMS = ("cubic", "hexagonal", "trigonal", "tetragonal", "orthorhombic", "monoclinic", "triclinic")
system = {r["mid"]: r["system"] for r in json.loads(
    (REPO / "paper/submissions/JAC-R2/analysis/z_from_volume.json").read_text())["rows"]}
n_sys = Counter(system.values())


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


lines = ["| Lattice source | samples | Match % [95 % CI] | per seed | DiffCSP matcher % | All-correct % "
         "| sg@0.1 % | RMSD med (Å) | R_wp | Pearson |", "|---|---|---|---|---|---|---|---|---|---|"]
by_sys = {}
for label, tag, ns in ARMS:
    files = [P19 / f"{tag}_s{s}.per_sample.jsonl" for s in SEEDS]
    if not all(f.exists() for f in files):
        lines.append(f"| {label} | {ns} | pending | | | | | | | |")
        continue
    rows = [json.loads(l) for f in files for l in f.read_text().splitlines()]
    agg = [json.loads((P19 / f"{tag}_s{s}.json").read_text()) for s in SEEDS]
    dc = [json.loads((P19 / f"{tag}_s{s}.diffcsp_match.json").read_text()) for s in SEEDS]
    x, n = sum(bool(r["match"]) for r in rows), len(rows)
    p, lo, hi = wilson(x, n)
    per_seed = " / ".join(f"{100 * a['match_rate (StructureMatcher)']:.1f}" for a in agg)
    dx, dn = sum(e["matches"] for e in dc), sum(e["n"] for e in dc)
    allc = 100 * sum(bool(r["all_correct"]) for r in rows) / n
    sg = 100 * sum(bool(r["sg_match@0.1"]) for r in rows) / n
    lines.append(f"| {label} | {ns} | {p:.1f} [{lo:.1f}, {hi:.1f}] | {per_seed} | {100 * dx / dn:.1f} | {allc:.1f} "
                 f"| {sg:.1f} | {mean([a['rmsd_median'] for a in agg]):.3f} | {mean([a['rwp_mean'] for a in agg]):.1f} "
                 f"| {mean([a['pearson_mean'] for a in agg]):.2f} |")
    hit = Counter(system[r["material_id"]] for r in rows if r["match"])
    by_sys[label] = {s: 100 * hit[s] / (3 * n_sys[s]) for s in SYSTEMS}

out = ["**Table 2 (Phase 19).** n = 1000 MP-20 test structures x 3 sampling seeds (3000 structure-seeds), one "
       "training run, no refinement; best of the samples by Debye Pearson. Paper matcher = StructureMatcher "
       "(ltol 0.2, stol 0.3, angle_tol 5); DiffCSP matcher = (ltol 0.3, stol 0.5, angle_tol 10). Unindexed "
       "patterns are misses. RMSD median, R_wp and Pearson are means over the three seeds.", ""] + lines
out += ["", "**Match % by crystal system (paper matcher, pooled over seeds; n per system x 3).**", "",
        "| Lattice source | " + " | ".join(f"{s} ({n_sys[s]})" for s in SYSTEMS) + " |",
        "|---|" + "---|" * len(SYSTEMS)]
for label, r in by_sys.items():
    out.append(f"| {label} | " + " | ".join(f"{r[s]:.1f}" for s in SYSTEMS) + " |")
Path(sys.argv[2]).write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
