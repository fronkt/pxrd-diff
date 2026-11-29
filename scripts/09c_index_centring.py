"""A6: primitive candidate cells for the indexer arms of a Niggli checkpoint (top-K input format).

For each indexed conventional cell (09_index_benchmark.py rows), pick the centring multiplicity from
the volume estimated from the given atom list and write every primitive candidate with that
multiplicity (src/pxrd_diff/centring.py). Output rows match --lat-from-index-topk:
{"mid", "system", "k", "candidates": [{"centring", "params"}]}; unindexed patterns get no
candidates (scored as misses). Also reports, for the record only, how often a candidate equals the
stored (reference) cell; that check is not used to build the file.

Usage: python scripts/09c_index_centring.py CELLS_JSON {given,unknown} OUT_JSON
  given   = cells indexed with the true crystal system (row key "system", table ALLOWED);
  unknown = cells indexed without it (row key "pred_system", the metric symmetry; METRIC_ALLOWED).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from pymatgen.core import Lattice, Structure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pxrd_diff.centring import (ALLOWED, METRIC_ALLOWED, estimated_volume,  # noqa: E402
                                primitive_candidates, reduced, same_lattice)

cells_json, mode, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
key, table = {"given": ("system", ALLOWED), "unknown": ("pred_system", METRIC_ALLOWED)}[mode]
EV = json.loads((ROOT / "paper/submissions/JAC-R2/analysis/z_from_volume.json").read_text())[
    "summary"]["element_volumes_A3"]
cells = {r["mid"]: r for r in json.loads(Path(cells_json).read_text())["rows"]}
test = pd.read_csv(ROOT / "data/raw/test.csv").head(1000)

rows, tally = [], Counter()
for mid, cif in zip(test["material_id"], test["cif"]):
    s = Structure.from_str(cif, "cif")   # its atom list is the model's input; its cell is used only below
    r = cells.get(mid)
    if not r or not r.get("pred_params"):
        rows.append({"mid": mid, "system": None, "k": None, "candidates": []})
        tally["not indexed"] += 1
        continue
    k, cands = primitive_candidates(r["pred_params"], r[key], estimated_volume(s.species, EV), table)
    rows.append({"mid": mid, "system": r[key], "k": k, "candidates": cands})
    tally[f"k={k}"] += 1
    tally[f"K={len(cands)}"] += 1
    true = reduced(s.lattice)                                    # record-only check
    tally["candidate equals stored cell"] += any(
        same_lattice(Lattice.from_parameters(*c["params"]), true) for c in cands)

summary = {"source": Path(cells_json).as_posix(), "mode": mode, "system_key": key, "n": len(rows),
           "tally": dict(sorted(tally.items())),
           "method": "k = allowed centring multiplicity closest in log ratio to V_indexed / V_est(atom list); "
                     "candidates = Niggli-reduced primitive cells of every allowed centring with that k "
                     "(src/pxrd_diff/centring.py); the stored-cell check is reporting only"}
Path(out_json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
print(json.dumps(summary, indent=1))
