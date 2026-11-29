**Table 2 (Phase 19).** n = 1000 MP-20 test structures x 3 sampling seeds (3000 structure-seeds), one training run, no refinement; best of the samples by Debye Pearson. Paper matcher = StructureMatcher (ltol 0.2, stol 0.3, angle_tol 5); DiffCSP matcher = (ltol 0.3, stol 0.5, angle_tol 10). Unindexed patterns are misses. RMSD median, R_wp and Pearson are means over the three seeds.

| Lattice source | samples | Match % [95 % CI] | per seed | DiffCSP matcher % | All-correct % | sg@0.1 % | RMSD med (Å) | R_wp | Pearson |
|---|---|---|---|---|---|---|---|---|---|
| Null pattern, cell generated (1 sample) | 1 | 34.6 [32.9, 36.3] | 34.9 / 35.8 / 33.0 | 40.9 | 31.5 | 34.3 | 0.002 | 15.4 | 0.18 |
| Learned cell (pattern-conditioned) | 20 | 40.9 [39.2, 42.7] | 40.4 / 41.4 / 40.9 | 46.0 | 38.6 | 41.7 | 0.002 | 12.2 | 0.37 |
| Indexer cell, crystal system given (A6) | 20 | 41.4 [39.6, 43.1] | 41.9 / 40.9 / 41.3 | 47.7 | 36.5 | 39.5 | 0.005 | 7.3 | 0.55 |
| Indexer cell, crystal system unknown (A6) | 20 | 37.7 [36.0, 39.4] | 38.0 / 37.3 / 37.8 | 43.8 | 33.3 | 36.8 | 0.005 | 8.7 | 0.53 |
| Indexer cell, system given (as run, centring bug) | 20 | 22.5 [21.1, 24.1] | 23.3 / 22.2 / 22.1 | 27.4 | 19.4 | 21.3 | 0.007 | 10.2 | 0.43 |
| Indexer cell, system unknown (as run, centring bug) | 20 | 21.0 [19.5, 22.5] | 21.5 / 20.6 / 20.8 | 25.4 | 18.4 | 21.3 | 0.007 | 11.4 | 0.42 |
| True cell (oracle) | 20 | 79.8 [78.4, 81.2] | 80.2 / 79.6 / 79.7 | 86.0 | 68.2 | 70.7 | 0.006 | 0.7 | 0.96 |

**Match % by crystal system (paper matcher, pooled over seeds; n per system x 3).**

| Lattice source | cubic (238) | hexagonal (105) | trigonal (98) | tetragonal (182) | orthorhombic (196) | monoclinic (147) | triclinic (34) |
|---|---|---|---|---|---|---|---|
| Null pattern, cell generated (1 sample) | 75.4 | 27.9 | 20.7 | 31.7 | 16.8 | 14.7 | 12.7 |
| Learned cell (pattern-conditioned) | 94.0 | 39.7 | 21.1 | 37.4 | 19.7 | 9.5 | 6.9 |
| Indexer cell, crystal system given (A6) | 54.9 | 65.7 | 35.4 | 44.7 | 40.1 | 13.2 | 0.0 |
| Indexer cell, crystal system unknown (A6) | 51.3 | 55.9 | 28.6 | 40.5 | 37.1 | 14.1 | 3.9 |
| Indexer cell, system given (as run, centring bug) | 12.9 | 65.7 | 20.4 | 25.1 | 23.5 | 9.5 | 0.0 |
| Indexer cell, system unknown (as run, centring bug) | 12.5 | 55.9 | 16.7 | 24.9 | 22.1 | 10.2 | 3.9 |
| True cell (oracle) | 97.5 | 85.1 | 77.9 | 84.1 | 74.1 | 61.0 | 37.3 |
