"""JAC R3 (Phase 20) M1: count saved Phase 19 structures whose cell fails the metric-tensor check."""
import glob, json, os, re, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from pxrd_diff.eval import metric_tensor_positive_definite
tot, bad = Counter(), Counter()
for f in sorted(glob.glob(str(ROOT / "paper/phase19_results/p19*.structs.jsonl"))):
    arm = re.sub(r"_s\d\.structs\.jsonl$", "", os.path.basename(f))
    for line in open(f):
        c = json.loads(line)["cif"]
        lp = [float(re.search(r"_cell_%s\s+([-\d.eE]+)" % k, c).group(1)) for k in
              ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")]
        tot[arm] += 1
        bad[arm] += not metric_tensor_positive_definite(lp)
out = {"per_arm": {a: {"n": tot[a], "not_positive_definite": bad[a]} for a in tot},
       "total": sum(tot.values()), "total_not_positive_definite": sum(bad.values())}
Path(__file__).with_name("m1_metric_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
