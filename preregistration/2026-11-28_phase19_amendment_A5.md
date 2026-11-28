- **Amendment A5 (2026-11-28 ~05:00 UTC, Frank chose "G4 on new model" over the fixed v30 fallback, a
  retrain of the cell part, or stopping), fixed before any G4 arm runs:**
  - G4 runs on the Phase 19 checkpoint (`runs/gpu_p19/ckpt_final.pt`, md5 c237c644...) although G3 missed
    its bar (0.412 < 0.45). Why not v30 (the fixed fallback): the new checkpoint beats v30 on every G3
    diagnostic (match 0.340 -> 0.412, cell within tolerance 45 -> 52 %, match given the cell 70 -> 78 %),
    and nothing about G4 has been seen for either. G3.json stays as measured (pass false).
  - G4 protocol unchanged (Phase 19 above): learned / oracle / indexer / indexer-unknown x seeds 0-2, 20
    samples, best-of-20 by Debye Pearson, no refinement, + null x seeds 1-2 (s0 = the G3 arm); both matchers.
  - The paper and letter report G3 as failed: null pattern 41.2 % vs DiffCSP's 51.5 % at DiffCSP's
    matcher, with the miss breakdown (generated cells ~80 % of the misses), so every pattern-conditioned
    number is read against our own null arm, not DiffCSP's.
  - Code: `p19_pipeline.sh` continues past a failed G3 only if `/workspace/G4_DESPITE_G3` is non-empty
    (the launcher writes it); no marker = the old stop. The 6 stopped helpers restart with their data +
    ckpt (md5-checked 11-28 03:52); the train box restarts for null s1/s2 (its RUN_DONE/PULLED cleared).
    Restarted EC2 boxes do not rerun user-data, so the launcher re-arms `shutdown -h +1560` on each.
