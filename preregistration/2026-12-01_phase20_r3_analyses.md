
## Phase 20 — JAC R3 minor revision (request received 2026-12-01 22:28 UTC; DUE 2026-12-29)

One referee; recommends Minor Revision and considers the earlier comments addressed. Asks for (1) a clearer statement
of the scientific objectives: the paper as a record of failed approaches and implementation errors for developers of
similar tools, and the reconstruction of known structures as one component of structure determination from powder
data, with the longer-term objective; (2) a brief discussion of further-development directions: experimental patterns
(RRUFF), the 256-bin selection grid against the 0.1-deg FWHM and the Miller-index range, a metric-based cell filter,
polymorph discrimination, and three implementation details (metric-tensor check in `is_valid_lattice()`,
`volume_correct()` uniform scaling, use of the reference conventional-cell atom count). The referee says these are
directions for further work, not requirements for another extensive revision. Scope chosen by Frank 2026-12-01:
text changes + CPU-only checks; no GPU rerun.

### Findings already checked (2026-12-01, read-only)
- Grid: selection scores DiffPXRD at `--debye-n-bins 256` (0.333-deg step) with FWHM 0.1 deg (sigma 0.0425 deg); the
  0.02-deg target is linearly interpolated to the same 256 points, so a peak is point-sampled. For a uniform peak
  offset: mean sampled height 31.9 % of the maximum, 49 % of reflections below 13.5 %, 23.5 % below 1.1 %.
  Consistent between candidate and target, but intensity is discarded and the cell choice becomes position-sensitive.
- Miller range: selection uses `--debye-hkl-max 5` (debye.py default is 10). d_min at 90 deg = 1.090 A, so any axis
  longer than 5.45 A loses high-angle lines. Appendix C already gives Pearson vs XRDCalculator for <= 5 and <= 10.
- Metric tensor: `is_valid_lattice()` checks lengths and angles only; pymatgen `Lattice.from_parameters` silently
  flattens an impossible angle triple. Saved Phase 19 CIFs (5 arms x 3 seeds): 0 / 14,883 non-positive-definite.
- `volume_correct()` uses the reference conventional-cell atom count and scales all lengths by k^(1/3). It feeds the
  stand-alone indexing benchmark (Section 3.6: 48.8 % given, 43.4 % unknown) AND the A6 indexer arms: 09c reads
  `pred_params` from `index_benchmark_v2_native.json` / `index_cells_test1000_unknown.json`, which are post-correction.
  The per-row k is not stored.

### Registered CPU analyses (fixed before running; this block is committed before any of them runs)
- **V1 volume_correct audit.** Instrument `09_index_benchmark.py` to store, per row, the factor k chosen by
  `volume_correct()` and the raw indexer cell (no behaviour change). Rerun given-system (topk 1, n 1000) and
  unknown-system (dewolff, M20 >= 10, n 1000) on CPU in shards. Reproduction check first: every row's `pred_params`
  must equal the stored file's (to 1e-3); if not, report the mismatch and stop.
  Report: rows with k > 1; strict matches with k > 1; strict rate and length MAE from the raw cell (no atom count
  used); A6 candidates rebuilt by 09c from the raw cells: "candidate equals stored cell" count (published 509 / 465)
  and the rows whose candidate set changes; the A6-arm matches (3 seeds) that fall in those rows = the most the A6
  result can move.
  Decision rule: if those affected A6 matches are fewer than the A6 CI half-width (1.8 points = 54 structure-seeds
  per arm), report the bound and keep 41.4 % / 37.7 %; otherwise stop and ask Frank (the fix would be a GPU rerun of
  the A6 arms from raw cells, outside the chosen scope). If the raw-cell strict rate differs from the published one
  by more than 0.5 point, Section 3.6 and Figure 2 report the raw-cell numbers and keep the old ones in a note.
- **P1 polymorphs.** Test rows (first 1000) whose reduced formula appears in the MP-20 training set (n = 188), and
  the subset with the same atom count (identical cell contents, n = 117), against the rest. Per arm (learned, null,
  oracle, A6 indexer; 3 seeds pooled, paper matcher from `per_sample.jsonl`): match rate; McNemar learned vs null on
  each subset. For the selected structures of learned and null on those rows: the fraction that match a TRAINING
  polymorph of the same formula instead of the test structure (StructureMatcher, paper settings). The 3 test-set
  pairs with identical cell contents are listed individually. Descriptive; no pass bar.
- **H1 Miller range.** For the 1000 stored test cells and the saved learned-arm cells: the smallest hkl range that
  reaches 90 deg (floor(a_i / d_min) per axis) and the fraction above 5 and above 10; the share of integrated
  intensity (DiffPXRD, fine grid, 5-90 deg) carried by reflections outside |h|,|k|,|l| <= 5. Descriptive.
- **M1 metric check.** Add the positive-definiteness test (1 - cos^2 a - cos^2 b - cos^2 g + 2 cos a cos b cos g > 0)
  to `is_valid_lattice()` with a unit test; re-confirm 0 / 14,883 with the new function.

### Text and submission
- [ ] Archive paper.md before editing (`archive/paper-archive-2026-12-XX-pre-r3.md`).
- [ ] Objectives: abstract, introduction, conclusion (the two contributions above + longer-term objective).
- [ ] New subsection "Limitations and further development": RRUFF; grid + peak-based scoring; Miller range (H1);
      metric cell filter (M20-style agreement with observed lines); polymorphs (P1); implementation checks (M1, V1).
- [ ] Point-by-point response docx + portal notes; rebuild paper.{tex,pdf,docx}; claim audit of changed numbers;
      commit + push; Frank uploads (or Chrome on his go); proof-check the uploaded docx against the commit.
- [ ] Ack to the co-editor: drafted in Gmail 2026-12-01; Frank sends.
