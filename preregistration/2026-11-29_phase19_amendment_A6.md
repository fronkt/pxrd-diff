
- **Amendment A6 (registered 2026-11-29 before launch; Frank: "Sure, go ahead with A6").** It is a post-hoc bug fix
  to the two indexer arms (Phase 19c).
  - **Kept as run:** the G4 indexer arms (22.5 / 21.0 %), in the SI, labelled as affected by the centring bug.
  - **Cells:** `scripts/09c_index_centring.py` + `src/pxrd_diff/centring.py` (tests `tests/test_centring.py`).
    - For each indexed conventional cell, k is the allowed centring multiplicity closest, in log ratio, to
      V_indexed / V_est. V_est comes from the given atom list (the z_from_volume element volumes, fitted on train).
    - Candidates are the Niggli-reduced primitive cells of every allowed centring with that k.
    - Allowed centrings: the true crystal system for the given-system arm (hexagonal = P, trigonal = P/R), or the
      indexer's metric symmetry for the unknown-system arm (hexagonal metric = P/R).
    - No reference cell is used. The arms get only what they got before (crystal system given / not; the atom list).
    - Files: `paper/phase19_results/index_cells_a6_{given,unknown}.json`.
      - K: 784 / 21 / 80 / 76 patterns with 1 / 2 / 3 / 4 candidates (given); unindexed patterns are misses.
      - For the record only: a candidate equals the stored cell for 509 (given) and 465 (unknown) of 1000,
        against 284 / 268 as run.
  - **Sampling:**
    - `03_sample.py --lat-from-index-topk FILE --samples-per-cell 5 --topk-pad cycle` (top-K path, now wired
      for niggli checkpoints);
    - 4 slots x 5 samples = 20 per pattern, cells cycled (K = 3 -> 10/5/5); best of 20 by Debye Pearson,
      no refinement;
    - otherwise the G4 settings (1000 PC steps, bf16, bucket, batch 50, seeds 0-2, n = 1000).
  - **Arms:** `p19a6_indexer_s{0,1,2}`, `p19a6_indexer_unknown_s{0,1,2}` (p19_pipeline.sh section 5).
  - **Analysis (fixed now):**
    - r2_stats adds the six A6 arms (paper-matcher Wilson CI; DiffCSP matcher pooled);
    - McNemar pairs: a6_indexer vs learned, oracle vs a6_indexer, a6_indexer vs as-run indexer,
      a6_unknown vs a6_indexer, a6_unknown vs learned;
    - a k-split of the A6 arm.
    - No outcome threshold: A6 is a measurement, not a gate.
  - **Compute:** AWS, 6 x g6e.xlarge (one arm each, ~8.3 h + setup), cap 11 h, OS backstop shutdown +840 min,
    shutdown behaviour stop; every box self-stops after PULLED (or after 3 h). Then terminate all, wait for
    instance-terminated, delete the new SG and key pair. Estimate ~$95-105.
  - **Smoke (CPU, local, 12 patterns, 4 PC steps):** runs end to end, structures built in the candidate cells, picked
    ranks spread 4/3/3/2; full test suite passes.
