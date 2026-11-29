- [x] **A6 DONE 2026-11-29 19:05 UTC** (a6a ran ~15 % slower than the others); all 6 arms pulled with md5 checks by 19:29.
  - Commits: results `9d27ed9`; `r2_stats_p19.json` + `a6_analysis.json`. Five boxes terminated at 19:0x after their
    pulls; a6a + SG + key go via `a6_helpers.sh teardown`.
  - **Registered results:**
    - Match: A6 indexer (system given) 41.4 % [39.6, 43.1] (seeds 41.9 / 40.9 / 41.3); unknown system 37.7 %
      [36.0, 39.4]; as run 22.5 / 21.0.
    - DiffCSP matcher: 47.7 / 43.8 %.
    - McNemar: A6 vs learned 542/528, p 0.69 (tie); oracle vs A6 1188/34; A6 vs as run 567/2;
      unknown vs given 50/160, p 1e-14; unknown vs learned 491/587, p 0.004.
    - k-split, as run -> A6: k=1 66.2 -> 66.2; k=2 0.2 -> 50.9; k=3 0 -> 46.4; k=4 0 -> 88.1.
  - **Post hoc:**
    - Recovered cell (509): A6 76.8 % vs oracle 85.1 % on the same pairs; not recovered (491): 4.7 %.
    - Estimated-Z A6: 41.4 -> 38.9 %.
    - Per system: learned wins cubic (94.0 vs 54.9); the indexer wins hexagonal / trigonal / tetragonal /
      orthorhombic / monoclinic.
    - Union of learned and A6: 59.0 %.
  - **Correction to the A6 registration above (11-29, after the results):** "estimated Z is built in (the k choice)" was
    wrong. A6 uses the GIVEN atom count to choose the centring; it does not estimate Z_f. The paper reports a separate
    post-hoc estimated-Z number for A6, and states in Section 7 that with only the formula the centring would have to
    come from systematic absences.
- [ ] **Paper + letter rewrite: DRAFTED 11-29.**
  - `paper/paper.md` is rewritten (12.5k words) and kept uncommitted until Frank resolves the [FRANK] markers (back matter).
  - Old draft archived to `submissions/JAC-R2/archive/paper-archive-2026-11-29-pre-p19.{md,diff}`.
  - Letter `submissions/JAC-R2/response_to_referees.md` (local only; old one archived).
  - Review builds: `submissions/JAC-R2/drafts/paper_R2_draft.{docx,pdf}`, `response_R2_draft.docx`.
  - Figures `27f7bac`: new fig6 lattice sources; fig5 on Phase 19; the v20 line dropped from fig4.
  - Structure: earlier-model results moved to Appendix B (superseded: the coordinate channel never trained). Main text:
    Phase 19 model; G3 anchor failed; Table 1 lattice sources; Table 2 by system; Table 3 k-split; Table 4 externals;
    audit (a)-(k).
  - New text fixes, all in audit (k): wavelength label = the weighted Cu Ka, not Ka1; dataset 45 229, not 45 196;
    RMS normalised by (V/N)^(1/3), not Angstrom; "per conventional cell".
  - Next:
    - independent claim audit (running);
    - Frank resolves the markers (compute acknowledgement, COI, funding, Zenodo v3 DOI);
    - final docx; letter + change list as one docx; portal (Frank).
