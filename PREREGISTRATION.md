# Pre-registrations

From the redesign of October 2026 onwards, each stage of the work in the paper had its pass criteria and
the action on failure committed to this repository before the runs they govern. Amendments were
committed the same way, also before the runs they govern. The registrations were written in the
project's working log. Each one was added by a single commit that changed one contiguous part of the
log: it added the registration block and, for amendments A1 to A4, also updated the one checklist line
of the same section that names where the run would go.

**History rewrite (2 December 2026).** The working log and the author's other working notes were then
removed from the whole history of this repository. Code, results, run logs, records, authors, dates and
commit messages were not changed. Each registration block was kept verbatim as a file in
[`preregistration/`](preregistration/), added in the rewritten version of the commit that registered it,
with that commit's original date. One redaction: an account name in amendment A4 is replaced by
"[account name removed]". Every commit identifier changed; [`preregistration/commit-map.txt`](preregistration/commit-map.txt)
lists the old and new identifiers.

The original history, with the original commits and identifiers, is archived with restricted access at
Zenodo, [10.5281/zenodo.24734335](https://doi.org/10.5281/zenodo.24734335), available on request to
editors, referees and anyone checking the registrations. With it, each registration can be checked as

    git show <original commit> -- tasks/todo.md

The source archive of the Zenodo record [10.5281/zenodo.24665518](https://doi.org/10.5281/zenodo.24665518)
(second revision, published 30 November 2026) also holds the log as it stood then; its files are
restricted since 2 December 2026 and available on request.

The one-line descriptions below were written on 2 December 2026 as an index; the files are the record.
Dates are commit dates in UTC.

| Date (UTC) | Commit (rewritten / original) | File | Registration |
|---|---|---|---|
| 2026-10-22 14:07 | [`f36e0ff`](https://github.com/fronkt/pxrd-diff/commit/f36e0ff) / `b65839e` | [phase18_redesign_gates](preregistration/2026-10-22_phase18_redesign_gates.md) | Phase 18, the redesign: periodic model design and gates G0 (unit tests), G1 (CPU overfit), G2 (10k-step GPU check), G3 (null-pattern anchor against DiffCSP) and G4 (paper arms) |
| 2026-11-02 14:54 | [`fca6e1f`](https://github.com/fronkt/pxrd-diff/commit/fca6e1f) / `d94d316` | [phase18_G1_deviation](preregistration/2026-11-02_phase18_G1_deviation.md) | Recorded deviation: G1 missed its bar (0.834 against < 0.5); work continued with G3 as the deciding check (paper, Section 3.7) |
| 2026-11-25 16:48 | [`3cea9e8`](https://github.com/fronkt/pxrd-diff/commit/3cea9e8) / `75befe3` | [phase19_specification](preregistration/2026-11-25_phase19_specification.md) | Phase 19, the retrain: Niggli-reduced cells, training mix, width rule, G3 bar (null pattern, DiffCSP matcher, at least 45 %; below it, stop), G4 protocol |
| 2026-11-26 00:57 | [`b2d77cb`](https://github.com/fronkt/pxrd-diff/commit/b2d77cb) / `f0ed322` | [phase19_amendment_A1](preregistration/2026-11-26_phase19_amendment_A1.md) | Amendment A1: compute on Anvil, width rule applied to its GPU, training in resumable slices |
| 2026-11-26 06:40 | [`bb5bc46`](https://github.com/fronkt/pxrd-diff/commit/bb5bc46) / `ebaca73` | [phase19_amendment_A2](preregistration/2026-11-26_phase19_amendment_A2.md) | Amendment A2 (scheduling only): training as one array of identical workers |
| 2026-11-26 16:28 | [`04e393d`](https://github.com/fronkt/pxrd-diff/commit/04e393d) / `76d67c8` | [phase19_amendment_A3](preregistration/2026-11-26_phase19_amendment_A3.md) | Amendment A3 (memory only): gradient accumulation over micro-batches, the same step up to rounding |
| 2026-11-27 05:46 | [`7029a06`](https://github.com/fronkt/pxrd-diff/commit/7029a06) / `56ab1b7` | [phase19_amendment_A4](preregistration/2026-11-27_phase19_amendment_A4.md) | Amendment A4 (venue only): the rest of training, G3 and G4 on cloud L40S GPUs |
| 2026-11-28 06:55 | [`a74f02b`](https://github.com/fronkt/pxrd-diff/commit/a74f02b) / `ff9adfc` | [phase19_amendment_A5](preregistration/2026-11-28_phase19_amendment_A5.md) | Amendment A5: G4 runs on the Phase 19 checkpoint although G3 missed its bar (0.412 against 0.45); G4 protocol unchanged |
| 2026-11-29 09:34 | [`9eb5d25`](https://github.com/fronkt/pxrd-diff/commit/9eb5d25) / `fbc7097` | [phase19_amendment_A6](preregistration/2026-11-29_phase19_amendment_A6.md) | Amendment A6: the indexer arms rerun with primitive candidate cells (fix of the centring defect), registered before launch |
| 2026-11-29 19:37 | [`06c423c`](https://github.com/fronkt/pxrd-diff/commit/06c423c) / `3aba642` | [phase19_A6_results_and_correction](preregistration/2026-11-29_phase19_A6_results_and_correction.md) | A6 results, with a correction to the A6 registration text: A6 uses the given atom count to choose the centring and does not estimate Z<sub>f</sub> |
| 2026-12-01 22:44 | [`684d3e3`](https://github.com/fronkt/pxrd-diff/commit/684d3e3) / `6d8085f` | [phase20_r3_analyses](preregistration/2026-12-01_phase20_r3_analyses.md) | Phase 20, the third review round: CPU analyses V1 (sub-cell correction), P1 (polymorphs), H1 (Miller range and grid) and M1 (metric-tensor check), with their decision rules |

The earlier phases (the superseded model of the paper's Appendix B) were logged in the same file; that
log is in the archived original history.
