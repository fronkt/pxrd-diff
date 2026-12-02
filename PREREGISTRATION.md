# Pre-registrations

From the redesign of October 2026 onwards, each stage of the work in the paper had its pass criteria and
the action on failure committed to this repository before the runs they govern. Amendments were
committed the same way, also before the runs they govern. The registrations were written in the
project's working log (`tasks/todo.md`), which is no longer part of the current tree. Each one was
added in a single commit that adds one block to that log and changes nothing else in it, so the commit
is the registration exactly as written:

    git show <commit> -- tasks/todo.md

or the commit page, `https://github.com/fronkt/pxrd-diff/commit/<commit>`. The log as it stood at
the second revision (commit `e680f26`) is also in the source archive of the Zenodo record
[10.5281/zenodo.24665518](https://doi.org/10.5281/zenodo.24665518).

The one-line descriptions below were written on 2026-12-01 as an index. Where they differ from the
commit, the commit is the record. Times are commit times in UTC.

| Commit time (UTC) | Commit | Registration |
|---|---|---|
| 2026-10-22 14:07 | [`b65839e`](https://github.com/fronkt/pxrd-diff/commit/b65839e6c6ade57625fb36e4ae4c0943d78d6324) | Phase 18, the redesign: periodic model design and gates G0 (unit tests), G1 (CPU overfit), G2 (10k-step GPU check), G3 (null-pattern anchor against DiffCSP) and G4 (paper arms) |
| 2026-11-02 14:54 | [`d94d316`](https://github.com/fronkt/pxrd-diff/commit/d94d316c42a9f20bba2ab6ddd06f7a3e8af6d91e) | Recorded deviation: G1 missed its bar (0.834 against < 0.5); work continued with G3 as the deciding check (paper, Section 3.7) |
| 2026-11-25 16:48 | [`75befe3`](https://github.com/fronkt/pxrd-diff/commit/75befe33c26677e4f9a1cc2402e768a68c2c7f73) | Phase 19, the retrain: Niggli-reduced cells, training mix, width rule, G3 bar (null pattern, DiffCSP matcher, at least 45 %; below it, stop), G4 protocol |
| 2026-11-26 00:57 | [`f0ed322`](https://github.com/fronkt/pxrd-diff/commit/f0ed322369d17ba95f247c8ecfbacd94f300d652) | Amendment A1: compute on Anvil, width rule applied to its GPU, training in resumable slices |
| 2026-11-26 06:40 | [`ebaca73`](https://github.com/fronkt/pxrd-diff/commit/ebaca73b439f33db213ad74b7e53db95a1816101) | Amendment A2 (scheduling only): training as one array of identical workers |
| 2026-11-26 16:28 | [`76d67c8`](https://github.com/fronkt/pxrd-diff/commit/76d67c878ae21c31a5f56a22e60372b597fe0133) | Amendment A3 (memory only): gradient accumulation over micro-batches, the same step up to rounding |
| 2026-11-27 05:46 | [`56ab1b7`](https://github.com/fronkt/pxrd-diff/commit/56ab1b70c3ab236e56e91325a12de8e0738173fa) | Amendment A4 (venue only): the rest of training, G3 and G4 on cloud L40S GPUs |
| 2026-11-28 06:55 | [`ff9adfc`](https://github.com/fronkt/pxrd-diff/commit/ff9adfc3d97f925e958a48e2a134e783e38f3119) | Amendment A5: G4 runs on the Phase 19 checkpoint although G3 missed its bar (0.412 against 0.45); G4 protocol unchanged |
| 2026-11-29 09:34 | [`fbc7097`](https://github.com/fronkt/pxrd-diff/commit/fbc70979d1960a3e561404b6a57c68bdafb0da36) | Amendment A6: the indexer arms rerun with primitive candidate cells (fix of the centring defect), registered before launch |
| 2026-11-29 19:37 | [`3aba642`](https://github.com/fronkt/pxrd-diff/commit/3aba642813440622e493cc7be71fb99cfd34ac26) | A6 results, with a correction to the A6 registration text: A6 uses the given atom count to choose the centring and does not estimate Z<sub>f</sub> |
| 2026-12-01 22:44 | [`6d8085f`](https://github.com/fronkt/pxrd-diff/commit/6d8085fca6d6f315b20fcaafa9eed90537885a1c) | Phase 20, the third review round: CPU analyses V1 (sub-cell correction), P1 (polymorphs), H1 (Miller range and grid) and M1 (metric-tensor check), with their decision rules |

The earlier phases (the superseded model of the paper's Appendix B) were logged in the same file and
remain in the repository history.
