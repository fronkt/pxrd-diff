# PXRD-Diff: diagnosing the lattice-recovery bottleneck in diffusion-based powder-diffraction structure inversion

**Frank Cai**

Purdue University, West Lafayette, IN, USA

frankyc11223@gmail.com

*Manuscript type: Research Paper (Journal of Applied Crystallography).*

**Synopsis:** A periodic conditional diffusion model is used to locate where powder-diffraction structure inversion fails. Given the true unit cell it matches 79.8 % of 1000 MP-20 test structures; generating the cell from the pattern gives 40.9 %, a classically indexed cell 41.4 %, and the same model with no pattern 34.6 %. Two failed pre-registered checks and the code defects found in review are reported.

---

## Abstract

Inverting a one-dimensional powder X-ray diffraction (PXRD) pattern to a crystal structure remains an open problem. This paper uses a conditional diffusion model, PXRD-Diff, to measure where the inversion fails rather than to compete with larger systems. Review of the released code showed that the coordinate model of the earlier versions never learned; it is replaced here by a periodic denoiser in the style of DiffCSP (14.9 M parameters, Niggli-reduced MP-20 cells), and every number of the earlier versions is superseded. On 1000 MP-20 test structures at three sampling seeds of one trained model, with 20 samples per pattern selected by simulated-pattern agreement and no refinement, the match rate is 79.8 % [78.4, 81.2] with the true cell, 40.9 % [39.2, 42.7] when the cell is generated with the coordinates, 41.4 % [39.6, 43.1] when a classical autoindexer supplied with the true crystal system provides it (37.7 % without the crystal system), and 34.6 % [32.9, 36.3] when the pattern is withheld. The pattern, through conditioning and sample selection, therefore adds 6.3 points over the unit-cell contents alone (paired McNemar p = 3 × 10⁻¹³), and the cell accounts for a 39-point gap (1189 structure-seeds gained with the true cell, 21 lost). A pre-registered check failed: without the pattern the model reaches 41.2 % under DiffCSP's matching tolerances, below the 45 % bar and DiffCSP's 51.5 %, with generated cells behind about 80 % of its misses, so every pattern-conditioned number is read against the model's own null arm. An indexer-arm defect present in all versions, a conventional cell handed to the model with the primitive cell's atoms, is corrected. On the same harness deCIFer, PXRDnet and DiffractGPT reach 73.8, 30.0 and 18.9 %.

**Keywords:** powder diffraction; autoindexing; crystal structure determination; conditional diffusion models; machine learning; reproducibility

---

## 1. Introduction

PXRD is the most common structural-characterisation measurement in solid-state chemistry. The forward problem is solved by 1920s structure-factor physics and a one-line `pymatgen` call. The inverse is hard: symmetry-equivalent structures produce identical Bragg reflections, intensities are orientation-averaged, and the 3D → 1D reduction destroys atom labelling. The classical indexing → Pawley/Le Bail → Rietveld pipeline needs a trained crystallographer and a starting model good enough to converge; for the long tail of new materials, structures stay unsolved.

Recent generative approaches (DiffractGPT: Choudhary, 2025; Crystalyze: Riesel *et al.*, 2024; PXRDnet: Guo *et al.*, 2025; deCIFer: Johansen *et al.*, 2025) argue that neural networks can shortcut this pipeline. They report match rates from tens of percent upwards, under mutually incompatible evaluation protocols, and their failure modes are seldom catalogued. A practitioner cannot easily form a calibrated expectation of *what is hard* about PXRD inversion.

We build a reproducible conditional diffusion model (**PXRD-Diff**) and use it as a measuring instrument. Its decisive feature is that one trained network runs in four modes that differ only in where the unit cell comes from: generated jointly with the coordinates from the pattern, supplied by a classical autoindexer, supplied as the true cell, or generated with no pattern at all. Comparing the modes on the same structures, with paired tests, separates the contribution of the cell from that of the coordinates and from that of the pattern. This revision rebuilds the model after review found that the coordinate channel of the earlier versions never trained (Section 5.5(h)). Contributions:

1. **A released periodic baseline.** A DiffCSP-style denoiser on fractional-coordinate Fourier features with pattern cross-attention, 14.9 M parameters, trained for 100 000 steps on Niggli-reduced MP-20 cells (about 23 GPU-hours), with a differentiable port of the `pymatgen` structure-factor calculation used to select among samples (Sections 3.2–3.5).
2. **The lattice-recovery bottleneck (the primary result).** With the true cell the model matches 79.8 % of 3000 structure-seeds; generating the cell from the pattern gives 40.9 %. Paired on the same structure-seeds, the true cell gains 1189 and loses 21 (Section 5.2). Once the cell is right the coordinates usually follow; recovering the cell is the step that fails.
3. **What the pattern adds.** The null-pattern mode, crystal-structure prediction from the cell contents alone, matches 34.6 %. The pattern, through conditioning and through the selection among 20 samples together, lifts the generated-cell mode by 6.3 points (436 gained, 246 lost). The lift is concentrated in high-symmetry structures (cubic 75.4 → 94.0 %), and for monoclinic and triclinic structures the pattern-conditioned mode matches fewer than the null-pattern mode, a post-hoc split (Section 5.2).
4. **A classical control, corrected.** A Q-space autoindexer supplies the cell. Its cells were handed to the model in the conventional setting with the primitive cell's atoms in every earlier version, so centred-lattice structures almost never matched; converted to primitive cells without reference information, the indexer arm reaches 41.4 % with the crystal system given and 37.7 % without it (Sections 3.6, 5.3).
5. **The prior information, measured.** The model is given the unit-cell contents, which fix the number of formula units per cell; from the cell volume that number is recovered for 98.4 % of structures with the true cell and 94.7 % of whole-cell indexings (Sections 3.1, 5.3).
6. **Shared-harness baselines.** DiffractGPT, PXRDnet and deCIFer re-scored with one `StructureMatcher` harness reach 18.9, 30.0 and 73.8 % (Section 5.4); they set the scale and receive different priors.
7. **Pre-registered checks and a code audit.** Every stage had a pass criterion fixed before it ran. Two failed and are reported: a CPU overfit test of the first redesign, and the null-pattern anchor against DiffCSP for both trained versions (Sections 3.7, 5.1). Section 5.5 lists every implementation defect found across the three review rounds and its effect on the numbers.

---

## 2. Related work

**Diffusion for crystals.** CDVAE (Xie *et al.*, 2022) introduced the MP-20 protocol; DiffCSP (Jiao *et al.*, 2023) diffuses fractional coordinates on the torus jointly with the lattice for crystal-structure prediction from the cell contents; MatterGen (Zeni *et al.*, 2025) scaled generation to millions of structures. PXRD-Diff adopts DiffCSP's coordinate diffusion, message passing and predictor-corrector sampler and adds a PXRD condition. Its null-pattern mode is DiffCSP's task, which gives the implementation an external anchor (Section 5.1).

**Neural PXRD inversion.** DiffractGPT (Choudhary, 2025) is a fine-tuned Mistral-7B that decodes peak list + formula → Crystallographic Information File (CIF) tokens. Crystalyze (Riesel *et al.*, 2024) uses CDVAE conditioned on an XRD transformer encoder with post-hoc symmetry filtering. PXRDnet (Guo *et al.*, 2025) is a CDVAE variant with iterative latent-space gradient guidance. deCIFer (Johansen *et al.*, 2025) is an autoregressive language model that, like DiffractGPT, emits CIF tokens. Section 5.4 re-scores DiffractGPT, PXRDnet and deCIFer on one shared `StructureMatcher` harness. Crystalyze's checkpoint download link is "not yet active" (verified 2026-06-01).

**Where the unit cell comes from.** Recent approaches differ in whether the unit cell is generated jointly with the coordinates or supplied as a separate input. PXRDGen (Li *et al.*, 2025) generates lattice and coordinates jointly by default, but can accept an independently determined cell, from a cell network or from conventional indexing, as an additional condition. XtalNet (Lai *et al.*, 2025) is an end-to-end equivariant approach, reported on metal–organic-framework benchmarks. Parackal *et al.* (2024) enumerate symmetry-confined Wyckoff arrangements and rank them with a learned energy model before fitting the pattern. XRDSol (Yu *et al.*, 2026) denoises coordinates with an equivariant diffusion model conditioned on the pattern and takes the stoichiometry and the unit cell as inputs. That design assumes an indexed cell; our comparison measures how much that assumption is worth. Chitturi *et al.* (2021) regress lattice parameters from simulated patterns with a convolutional network and analyse how impurities, noise and broadening degrade the prediction, a diagnostic aim close to ours. None is reproduced here.

**Classical structure solution from powder data.** Recovering a unit cell from peak positions is a solved sub-problem with a fifty-year toolchain: ITO, TREOR (Werner *et al.*, 1985) and DICVOL (Boultif & Louër, 2004), ranking solutions with the de Wolff (1968) figure of merit M20, index high-symmetry powder patterns in CPU milliseconds, with the difficulty concentrated in monoclinic and triclinic cells. Indexing is the first stage of classical structure solution; once the cell and space group are fixed, direct-space search, simulated annealing and charge flipping complete the structure, as in FOX (Favre-Nicolin & Černý, 2002) and EXPO (Cuocci *et al.*, 2022). Section 3.6 reuses only the indexing stage, as a control for the learned cell.

**Differentiable physics.** Scattering-pattern losses date to Rietveld. The simulator used here is a PyTorch port of the `pymatgen` structure-factor computation, differentiable with respect to coordinates and lattice; it adds no physics beyond that computation (Section 3.5). Concurrent generative-inversion work conditions on differentiable spectral targets for amorphous and nanostructured systems (Guo & Schwalbe-Koda, 2026). Segal *et al.* (2026) show that the powder-XRD similarity landscape is too rough for gradient descent, consistent with the failure of the coordinate refinement that the earlier versions applied (Section 5.5(i)).

---

## 3. Method

### 3.1 Problem formulation

Let $\mathcal{C} = (\mathbf{F}, \mathbf{Z}, \mathbf{L})$ denote a crystal structure with fractional coordinates $\mathbf{F} \in [0,1)^{N \times 3}$, atomic numbers $\mathbf{Z} \in \{1,\ldots,100\}^N$, and a $3 \times 3$ lattice matrix $\mathbf{L}$ parameterised by $(a,b,c,\alpha,\beta,\gamma)$. Let $\mathbf{p}(\mathcal{C}) \in \mathbb{R}^{4251}$ be the simulated Cu Kα PXRD pattern on a fixed 2θ grid from 5° to 90° at 0.02° resolution, normalised to maximum intensity 1.

We are given $\mathbf{p}$ and $\mathbf{Z}$ at test time and sample $(\mathbf{F}, \mathbf{L}) \sim p(\,\cdot\, | \mathbf{p}, \mathbf{Z})$. $\mathbf{Z}$ lists the species of every atom in the reference cell, so it fixes the unit-cell contents: the composition *and* the number of formula units per cell, $Z_\text{f}$. The submitted text called this "the composition", which understated it. Classical structure solution knows the chemistry from synthesis but learns $Z_\text{f}$ only after indexing, from the cell volume and an estimate of the density. The same unit-cell contents condition the crystal-structure-prediction setting of DiffCSP (Jiao *et al.*, 2023) and the composition prompt of deCIFer; DiffractGPT receives the reduced formula and PXRDnet neither (Section 5.4).

**How much the cell contents add.** We measured how well $Z_\text{f}$ can be recovered the classical way. Per-element atomic volumes were fitted by non-negative least squares on the 27 136 training cells (median volume error 6.6 %). For each test structure, $Z_\text{f}$ was taken as the integer whose predicted volume lies closest, in log ratio, to the cell volume (`analysis/z_from_volume.py`). From the true cell volume this recovers $Z_\text{f}$ for 98.4 % of the 1000 test structures, against 55.2 % for always guessing $Z_\text{f} = 1$. From the cells indexed with the crystal system given (Section 3.6), 620 of the 961 indexed cells hold a whole number of formula units, and $Z_\text{f}$ is recovered for 94.7 % of those. Section 5.3 carries this through to the match rate.

### 3.2 Model

PXRD-Diff has three trained components: a PXRD encoder, a periodic denoiser, and an auxiliary lattice regressor. This revision replaces the denoiser and the coordinate diffusion of the submitted and first-revised versions (Section 5.5(h) gives the reason). The new design follows DiffCSP (Jiao *et al.*, 2023) for the coordinates and the message passing, and adds PXRD conditioning. In total the model has 14.9 M parameters (encoder 1.20 M, denoiser 13.52 M, regressor 0.15 M).

**PXRD encoder.** A 1D ResNet: a stride-2 stem convolution and four residual blocks (channels 64 → 128 → 256 → 256, stride-2 downsampling where the width changes, GroupNorm, SiLU), applied to the standardised pattern. It returns a global pooled vector $\mathbf{g} \in \mathbb{R}^{d}$ and a multi-resolution feature map $\mathbf{P} \in \mathbb{R}^{T \times d}$ obtained by projecting each block output to $d = 384$ and concatenating along the 2θ axis.

**Denoiser.** Six message-passing layers of width $d = 384$ in the style of DiffCSP's CSPNet. Each atom starts from an embedding of its species plus a conditioning vector that sums embeddings of the diffusion time, the global pattern vector $\mathbf{g}$ and the cell (the cell features below, the normalised cell parameters and a flag that says whether the cell is being generated or supplied). Every pair of real atoms exchanges a message computed from the two atom states, Fourier features $\sin, \cos\,(2\pi k\,\Delta f)$, $k = 1,\ldots,128$, of each component of the fractional difference $\Delta\mathbf{f}_{ij} = \mathbf{f}_j - \mathbf{f}_i$, and rotation-invariant features of the current cell (the logarithms of $a, b, c$ and the cosines of $\alpha, \beta, \gamma$). The Fourier features are periodic and unchanged by a global translation, so the output does not depend on the arbitrary origin of the CIF or on integer shifts of single coordinates, and it is equivariant to atom permutations. There is no absolute-coordinate embedding and no Cartesian distance: the network never computes an interatomic distance, so the image-choice question of the second review (Section 5.5(g)) does not arise for it. Padding atoms neither send nor receive messages. Messages are averaged over senders, added to the atom state through an MLP, and modulated by FiLM from the same conditioning vector. Each layer then cross-attends from LayerNorm-ed atom states (queries) to LayerNorm-ed pattern tokens $\mathbf{P}$ (keys and values), and adds the result to the residual stream. Two heads read the final atom states: a per-atom coordinate head, which outputs the score of the coordinate noise, and a lattice head on the mean atom state and the conditioning vector, which outputs the noise on the six normalised cell parameters.

**One network, several modes.** During training the cell is generated jointly with the coordinates for half of each batch and supplied clean for the other half, with the supplied-cell flag set and no lattice loss. The same network therefore serves the learned-cell mode and the given-cell modes (the oracle and the indexer, Section 3.6). For 30 % of each batch the pattern is replaced by a learned null pattern (a learned global vector, and a learned vector at every token position), so the same network also runs with no pattern at all. The null-pattern mode with a generated cell is crystal-structure prediction from the cell contents alone, the task DiffCSP solves; it is used here as a baseline for what the pattern adds and as an implementation check against DiffCSP (Section 3.7).

**Auxiliary lattice regressor.** A one-hidden-layer MLP that predicts the six normalised cell parameters from $\mathbf{g}$ with a squared-error loss. Its loss trains the encoder; its output is not used at sampling time.

### 3.3 Diffusion and training

**Coordinates.** Variance-exploding diffusion on the torus, as in DiffCSP: $\mathbf{F}_t = \operatorname{wrap}(\mathbf{F}_0 + \sigma_t \boldsymbol{\epsilon})$, with $\sigma_t$ log-uniform in $t$ between $\sigma_\text{min} = 0.005$ and $\sigma_\text{max} = 0.5$. The target is the score of the wrapped normal, $\nabla \log \sum_{k} \mathcal{N}(\mathbf{F}_t - \mathbf{F}_0 + k; 0, \sigma_t^2)$, divided by its root-mean-square value at $\sigma_t$, so that a zero prediction scores 1.0 on the coordinate loss.

**Cell.** A variance-preserving denoising diffusion (Ho *et al.*, 2020) with the cosine schedule of Nichol & Dhariwal (2021) on the six cell parameters, standardised by the training-set mean and standard deviation; the lattice head predicts the noise.

**Niggli-reduced cells.** Every cell, in training, validation and test, is Niggli-reduced (Křivý & Gruber, 1976) and rebuilt in the canonical orientation, as DiffCSP's preprocessing does (`get_reduced_structure()` followed by `Lattice.from_parameters`). Fractional coordinates are re-expressed in the reduced cell; the atom list and the PXRD pattern, which does not depend on the choice of cell, are unchanged. On the 27 136 training and 9046 test structures the reduced and stored crystals are identical under a tight `StructureMatcher` comparison with the same atoms and volume; 47.8 % of the training cells and 47.1 % of the test cells change. The stored MP-20 cell, and therefore the reduced cell, is primitive for 994 of the 1000 test structures. The supplied cells of the oracle and indexer modes are reduced the same way.

**Objective and schedule.** $\mathcal{L} = \mathcal{L}_\text{coord} + \mathcal{L}_\text{lat} + \mathcal{L}_\text{aux}$, the weighted coordinate score loss, the lattice noise loss on the generated-cell half of the batch, and the regressor loss. AdamW, learning rate $10^{-3}$ with a 1000-step linear warm-up and cosine decay, weight decay $10^{-4}$, gradient-norm clip 1.0, batch 256, 100 000 steps, bf16 autocast, training seed 0. These settings are read from the arguments stored in the released checkpoint, except the weight decay and the gradient clip, which are fixed in the training script. The run trained its first 9543 steps on an NVIDIA A100 40 GB and the remainder on an NVIDIA L40S 48 GB, resuming from the saved checkpoint with its optimiser state (Section 4).

### 3.4 Sampling

**Coordinates.** A predictor-corrector sampler over 1000 noise levels, as in DiffCSP: at each level a Langevin corrector step (step size $10^{-5}\,(\sigma_t/\sigma_\text{min})^2$) followed by an ancestral predictor step, from coordinates drawn uniformly on the torus.

**Cell.** In the learned-cell mode the cell is sampled by the ancestral reverse step from standard normal noise, jointly with the coordinates, and the network sees only the current noisy cell. No reference cell enters: the sampler does not read the cell argument in this mode, so the sampled structures are the same whatever is passed, including an all-NaN cell (`tests/test_csp_model.py`). In the given-cell modes the cell is held at the supplied clean cell throughout, with the supplied-cell flag set, as in training. Sampled cell parameters are clipped to $(a,b,c) \in [0.5, 100]$ Å and $(\alpha,\beta,\gamma) \in [10^\circ, 170^\circ]$; an invalid or unbuildable cell is scored as a miss.

**Selection, no refinement.** Each pattern receives 20 samples, and the one whose simulated pattern (Section 3.5) has the highest Pearson correlation with the input pattern is kept. The null-pattern mode, which has no pattern to select against, draws one sample. No post-hoc refinement is applied. The earlier versions refined each selected structure with 200 Adam steps on the fractional coordinates against the Debye loss (learning rate $10^{-3}$); applied to the unrefined null-pattern structures of the first redesign, that step moved the median structure's largest atomic displacement by 1.3 Å and halved the strict match rate (Section 5.5(i)), so it was removed before any Phase 19 run.

### 3.5 Differentiable powder-pattern simulator

The simulator is an engineering component, not a physical contribution: a PyTorch port of the structure-factor calculation in `pymatgen.analysis.diffraction.xrd.XRDCalculator`, differentiable with respect to fractional coordinates and lattice,
$$
\begin{aligned}
F(hkl) &= \sum_j f_j(s) \exp\!\left(-B_{\text{iso}} s^2\right) \exp\!\left[2\pi i\,(h x_j + k y_j + l z_j)\right],\\
f_j(s) &= Z_j - 41.78214\, s^2 \sum_{k=1}^{4} a_k \exp(-b_k s^2),
\end{aligned}
$$
with $(a_k, b_k)$ from `pymatgen`'s `ATOMIC_SCATTERING_PARAMS`, $s = \sin\theta/\lambda$ and a uniform $B_{\text{iso}} = 0.5$ Å². Intensities $|F(hkl)|^2$ carry the Lorentz-polarisation factor; all $(h,k,l)$ with $|h|,|k|,|l| \le 5$ (1330 reflections) are placed by Bragg's law and broadened as Gaussians of FWHM 0.1° on a 256-bin grid. Ideal powders only: no preferred orientation, asymmetry, instrument profile or background.

In this revision the simulator is used only to select among samples (Section 3.4); the Phase 19 model has no pattern loss. Its validation (Figure 1, Appendix C) is unchanged from the first revision: against `XRDCalculator` on the first 1000 test structures the mean Pearson correlation is 0.988 (median 0.999, 98.0 % above 0.9). The submitted version used the wrong form-factor convention (Section 5.5(a)).

![**Figure 1. Differentiable-simulator validation.** Distribution of the Pearson correlation between the PyTorch simulator and `pymatgen.XRDCalculator` over the first 1000 MP-20 test structures, with the corrected form factor (mean 0.988, median 0.999) and with the form factor of the submitted version (mean 0.952, median 0.969). The corrected expression scores at least as high on every structure. The residual lower tail is a truncation effect of the $|h|,|k|,|l| \le 5$ reflection range on small cells (Appendix C).](fig3_diffpxrd_validation.pdf){#fig:validation}

### 3.6 Classical indexing as a control for the learned cell

A powder pattern fixes the cell through the peak positions, and classical autoindexing recovers it by assigning Miller indices to the observed lines. We implement a from-scratch Q-space autoindexer. It takes the same simulated pattern the encoder receives and, in its main mode, the true crystal system of the target structure as a Bravais code, and returns a cell $(a, b, c, \alpha, \beta, \gamma)$. Peak picking uses a 1D local-maximum filter with a relative-intensity floor; the candidate Q-vector is fitted by least squares to the de Wolff dichotomy parameter form for each lattice type. The crystal system is prior information beyond the unit-cell contents that the learned cell receives, so the given-system indexer is an optimistic control rather than a fair competitor; the unknown-system run below removes it.

**Accuracy (n = 1000 MP-20 test).** With the system given (Figure 2): 48.8 % strict cell match, 1.45 Å mean absolute error (MAE) in cell length. Per crystal system: cubic 52.9 % / 1.14 Å, tetragonal 52.8 % / 0.96 Å, hexagonal 77.9 % / 0.53 Å, orthorhombic 59.8 % / 0.96 Å, trigonal 43.3 % / 4.62 Å, monoclinic 18.9 % / 1.76 Å, triclinic 0 %. Monoclinic and triclinic cells have four or more free parameters and the search becomes hypothesis-capped; a GSAS-II (Toby & Von Dreele, 2013) adapter for that path (`src/pxrd_diff/indexer_gsas.py`) hangs on these patterns inside `findBestCell` and is experimental (Section 7). Patterns the indexer cannot index (39 of 1000) are scored as misses.

**Without the crystal system.** Cubic, tetragonal, hexagonal, orthorhombic and monoclinic cells are searched in that order, highest symmetry first, and a lattice type is accepted by the rule the classical programs use (de Wolff, 1968; Werner *et al.*, 1985; Boultif & Louër, 2004): the first type whose best cell indexes every observed line with M20 ≥ 10, and if none does, the highest-M20 cell among those indexing every line. The reported system is the metric symmetry of the returned cell. This reaches 43.4 % strict cell match [40.4, 46.5] with a 1.67 Å mean length MAE, against 48.8 % [45.7, 51.9] and 1.45 Å with the system given, and recovers the lattice type for 65.4 % of patterns. Paired on the same structures, removing the system loses 65 cells and gains 9 (McNemar p < 10⁻¹⁰): under ideal peak positions the crystal-system prior is worth about five points to the indexer. A first implementation that kept the highest M20 across lattice types reached only 24.3 %, because M20 carries no penalty for free parameters and a four-parameter monoclinic sub-cell can out-score the true cubic cell on a few exact lines (ScAlRh₂, mp-867922: M20 = 2182 against 1231); that run is released beside the final one (`--unknown-rule maxm20`).

![**Figure 2. Per-system indexer accuracy.** (a) Strict indexing rate with the crystal system given (blue) and unknown (orange; acceptance rule of Section 3.6), and the consistent rate with the system given (light blue: the returned cell indexes at least 90 % of the observed lines, whether or not it is the reference cell), on n = 1000 MP-20 test patterns; dashed line, overall strict rate (48.8 % given, 43.4 % unknown). (b) Mean cell-length error with the system given; dashed line, overall (1.45 Å). Hexagonal, tetragonal and orthorhombic cells carry mean length errors of 1 Å or less, trigonal and monoclinic errors exceed 1.7 Å, and triclinic cells are not indexed with the system given. The strict rate is graded against the conventional standard cell (Section 3.6).](fig4_indexer_bench.pdf){#fig:indexer}

**From the indexed cell to the model's cell.** The indexer returns the *conventional* cell of the lattice it finds, and it was benchmarked against the conventional standard cell. The model works in the stored MP-20 cell, which is primitive for 994 of the 1000 test structures (Section 3.3), and receives that cell's atom list. For a centred lattice the conventional cell is $k$ times the primitive cell: $k = 2$ for A-, B-, C- and I-centring, 3 for a rhombohedral lattice in the hexagonal setting, 4 for F-centring. In every earlier version of the indexer arm, including the first G4 run of this revision, the conventional cell was handed to the sampler unchanged, with the primitive atom list. Under that combination a structure can match only by accident, and 1 of the 882 structure-seeds whose indexed cell was two, three or four times the stored cell did (Section 5.3). This revision converts the cell first, without using the reference structure (`src/pxrd_diff/centring.py`, `scripts/09c_index_centring.py`): $k$ is the centring multiplicity allowed by the crystal system whose primitive volume $V/k$ lies closest, in log ratio, to the volume predicted from the given atom list with the per-element volumes of Section 3.1; every allowed centring with that $k$ gives one candidate primitive cell, Niggli-reduced and de-duplicated. The allowed centrings are those of the given crystal system (hexagonal: P; trigonal: P or R; cubic: P, I, F; tetragonal: P, I; orthorhombic: P, A, B, C, I, F; monoclinic: P and the A-, C- and I-centred settings; triclinic: P) or, without the system, those of the metric symmetry the indexer reports, where a hexagonal metric admits P and R. With the system given, 784 patterns get one candidate cell and 177 get two to four. Each candidate cell receives an equal share of the 20 samples (four slots of five samples, filled cyclically), and the selection of Section 3.4 picks among all 20. For reference only, and not used to build the cells, a candidate equals the stored cell (pymatgen `find_mapping`, lengths within 2 %, angles within 1°) for 509 of 1000 patterns with the system given and 465 without it, against 284 and 268 for the cells as indexed.

### 3.7 Pre-registered checks

Each stage of the redesign had a pass criterion fixed in the project log before it ran, together with the action on failure; amendments were dated and fixed before the runs they govern. The checks were: G0, unit tests of the periodic denoiser (the wrapped-normal score equals the autograd derivative of its log-density; the output is unchanged under a global periodic shift, under +1 on a single coordinate and under atom permutation; padding is inert; changing the pattern changes the output); G1, a CPU overfit test on 256 training structures; G2, the coordinate loss and the input sensitivity of the denoiser after 10 000 GPU steps; G3, the null-pattern mode, one sample, scored with DiffCSP's matcher on the 1000 test structures, required to reach at least 45 % (DiffCSP reports 51.5 % on this task); G4, the lattice-source comparison of Section 5.2. G1 failed its bar for the first redesign (mean coordinate loss 0.834 against < 0.5 after 3000 CPU steps) and was overridden because G2 passed on real data; G3 failed for both trained versions (Section 5.1). G4 was run on the second version under an amendment (A5) taken after G3 failed, and is read against the model's own null-pattern arm rather than against DiffCSP. The indexer conversion above is amendment A6, fixed and committed before its runs; the cells as first run are reported beside it. The log (`tasks/todo.md`) and every amendment commit are in the released repository.

## 4. Experiments

**Dataset.** The canonical CDVAE (Xie *et al.*, 2022) MP-20 split: 27 136 / 9047 / 9046 train / validation / test structures with at most 20 atoms per cell. Patterns were simulated with `pymatgen.XRDCalculator` at Cu Kα (λ = 1.54184 Å, the weighted Kα₁/Kα₂ mean that is `pymatgen`'s default), max-normalised, 4251 bins from 5° to 90° in steps of 0.02°, with no failures over the 45 229 structures (the submitted text gave 45 196). Every reported arm is evaluated on the first 1000 test structures.

**Arms.** One trained checkpoint, five lattice sources, all at sampling seeds 0, 1 and 2 (n = 3 × 1000 structure-seeds per arm):
- *null pattern*: the pattern is replaced by the learned null pattern and the cell is generated (one sample per structure, Section 3.4);
- *learned cell*: the pattern-conditioned model generates the cell jointly with the coordinates;
- *indexer, crystal system given* and *indexer, crystal system unknown*: the cell comes from the classical indexer, converted to primitive candidate cells (Section 3.6); the arms as first run, with the conventional cells, are reported beside them;
- *oracle*: the true (Niggli-reduced) cell.

Every arm except the null pattern draws 20 samples per structure and keeps the best by simulated-pattern Pearson correlation; no arm is refined. The seeds are sampling seeds of a single training run; training-seed variance was not measured (Section 7).

**Matching.** `pymatgen.StructureMatcher` with `scale=True` decides a match. We report two tolerance sets: the paper's $(\ell_\text{tol}, s_\text{tol}, \alpha_\text{tol}) = (0.2, 0.3, 5^\circ)$, the headline throughout, and DiffCSP's $(0.3, 0.5, 10^\circ)$, used for the anchor of Section 5.1 and reported alongside. With `scale=True` the match is invariant to a uniform scaling of the cell, so it tests cell shape and coordinates; the absolute scale enters through pattern Pearson and $R_{wp}$. The stricter **all-correct** rule requires a match, the space group at symprec 0.1, and a root-mean-square displacement of the matched structure of at most 0.1, in `StructureMatcher`'s units of $(V/N)^{1/3}$ (Section 5.5(k)). Every arm keeps the full denominator: an unindexed pattern, an invalid cell or an unbuildable structure is a miss.

**Statistics.** Rates are pooled over the 3000 structure-seeds of an arm with 95 % Wilson intervals. Two arms are compared by an exact two-sided McNemar test on the per-structure-seed outcomes, which pairs each structure and seed across arms. The paper-matcher comparisons of the original lattice sources were specified when the analysis script was extended for this revision, after the pooled rates had been seen; the A6 comparisons were fixed with the amendment, before its runs. All are reported (`analysis/r2_stats.py`, `analysis/r2_stats_p19.json`). The DiffCSP-matcher rescoring (`analysis/rematch.py`) records counts per run, not per structure, so it gives pooled rates without paired tests.

**Compute.** Training took about 23 GPU-hours (1.4 h on an A100 40 GB on the ACCESS Anvil cluster, then 21.1 h on an L40S 48 GB on AWS). A 20-sample arm of 1000 structures takes about 8 h on one L40S (28 500 s of sampling); a null-pattern arm about 56 min. The 21 sampled arms of Sections 5.1–5.3 used about 147 L40S-hours.

---

## 5. Results

### 5.1 The null-pattern anchor against DiffCSP (pre-registered check G3)

In its null-pattern mode the model solves DiffCSP's task, crystal-structure prediction from the cell contents, so DiffCSP's published one-sample match rate on MP-20, 51.5 % under its own matcher, is an external reference for the implementation. The bar, fixed before training, was 45 %. The model reaches 41.2 % (412 / 1000, seed 0), and 42.3 % and 39.1 % at seeds 1 and 2, so G3 failed. The first redesign, trained without Niggli reduction, with a narrower network (d = 256, 10 Fourier frequencies) and with the G3 mode (null pattern and generated cell together) drawn for 5 % rather than 15 % of training examples, had failed the same check at 34.0 %. The model's generative backbone is therefore weaker than DiffCSP's, and the comparisons below are made against the model's own null-pattern arm, not against DiffCSP.

The misses locate the shortfall in the generated cell (`analysis/g3_diag/null_breakdown.py`, seed 0, DiffCSP's matcher). Of the 588 misses, 472 are cell misses, in which the generated cell does not map onto the reference cell within 30 % in length and 10° in angle after volume scaling or holds a different number of primitive-cell atoms (91 of them), and 116 are coordinate misses in a correctly mapped cell. The generated cell is within that tolerance for 52.4 % of structures (four matched structures fall just outside it), and when it is, the structure matches 77.9 % of the time. The generated cell's size is right on average (median volume ratio to the reference 1.002, interquartile range 0.985–1.024); the misses are in its shape. Accuracy falls with the number of atoms (match 71.4 %, 45.1 %, 41.1 % and 19.2 % for 1–4, 5–8, 9–12 and 13–20 atoms). Against the first redesign the retrain reduced cell misses from 525 to 472 and coordinate misses from 135 to 116, and raised the match when the cell is right from 70.3 to 77.9 %. One recipe difference from DiffCSP remains untested: our cell is diffused as six normalised parameters, DiffCSP's as the 3 × 3 lattice matrix.

### 5.2 Where the cell comes from (G4)

Table 1 compares the lattice sources on the same 1000 structures at three sampling seeds. The arms share one checkpoint, one sampler and one sample budget, and differ only in the cell the sampler conditions on.

**Table 1.** Lattice-source comparison (n = 1000 MP-20 test structures × three sampling seeds of one training run = 3000 structure-seeds per arm; no refinement). Every arm but the null pattern (one sample, cell generated) keeps the best of 20 samples by simulated-pattern Pearson correlation; the indexer arms use the indexer's cells, converted to primitive candidate cells (Section 3.6). Match % is the paper matcher (ltol 0.2, stol 0.3, angle_tol 5°) with a 95 % Wilson interval and the three per-seed rates; the DiffCSP-matcher column uses (0.3, 0.5, 10°), pooled. Unindexed patterns and invalid cells are misses. RMS is the normalised `StructureMatcher` displacement of matched structures; RMS median, $R_{wp}$ and Pearson are means over the seeds. The last two rows are the indexer arms as first run, with conventional cells (Section 5.3).

| Lattice source | Match % [95 % CI] | Per seed | DiffCSP matcher % | All-correct % | sg@0.1 % | RMS median | $R_{wp}$ | Pearson |
|---------------------|--------------|---------------|---------|---------|--------|--------|-------|---------|
| Null pattern (1 sample) | 34.6 [32.9, 36.3] | 34.9 / 35.8 / 33.0 | 40.9 | 31.5 | 34.3 | 0.002 | 15.4 | 0.18 |
| Learned cell | 40.9 [39.2, 42.7] | 40.4 / 41.4 / 40.9 | 46.0 | 38.6 | 41.7 | 0.002 | 12.2 | 0.37 |
| Indexer, system given | 41.4 [39.6, 43.1] | 41.9 / 40.9 / 41.3 | 47.7 | 36.5 | 39.5 | 0.005 | 7.3 | 0.55 |
| Indexer, system unknown | 37.7 [36.0, 39.4] | 38.0 / 37.3 / 37.8 | 43.8 | 33.3 | 36.8 | 0.005 | 8.7 | 0.53 |
| True cell | 79.8 [78.4, 81.2] | 80.2 / 79.6 / 79.7 | 86.0 | 68.2 | 70.7 | 0.006 | 0.7 | 0.96 |
| Indexer, system given, as first run | 22.5 [21.1, 24.1] | 23.3 / 22.2 / 22.1 | 27.4 | 19.4 | 21.3 | 0.007 | 10.2 | 0.43 |
| Indexer, system unknown, as first run | 21.0 [19.5, 22.5] | 21.5 / 20.6 / 20.8 | 25.4 | 18.4 | 21.3 | 0.007 | 11.4 | 0.42 |

**The true cell doubles the match rate.** Supplying the true cell lifts the match rate from 40.9 to 79.8 %. Paired on the same structure-seeds, the oracle matches 1189 that the learned cell misses and misses 21 that it matches (McNemar p < 10⁻³⁰⁰). The simulated pattern of the selected sample agrees with the input far better with the true cell (Pearson 0.96, $R_{wp}$ 0.7) than with the generated one (0.37, 12.2). Under DiffCSP's looser matcher each of the five arms gains 5–6 points and the order is unchanged.

**What the pattern adds.** The null-pattern arm, which sees the cell contents and no pattern, matches 34.6 %. The pattern, through conditioning and through the selection among 20 samples, lifts the generated-cell mode to 40.9 % (436 structure-seeds gained, 246 lost; p = 3 × 10⁻¹³). Without a pattern to select against, choosing one of 20 samples at random is equivalent to drawing one, so the null arm draws one.

**A classical cell does as well as the learned one.** The indexer supplied with the true crystal system, with its cells converted to primitive cells (Section 3.6), reaches 41.4 % [39.6, 43.1], indistinguishable from the learned cell (542 gained, 528 lost; p = 0.69). Without the crystal system it reaches 37.7 % [36.0, 39.4]: against the given-system indexer it gains 50 and loses 160 (p = 1 × 10⁻¹⁴), and against the learned cell it gains 491 and loses 587 (p = 0.004). The true cell is far ahead of the indexer too (1188 gained, 34 lost). The ties in aggregate hide different strengths, shown next.

**Table 2.** Match % by crystal system (paper matcher, pooled over the three sampling seeds; in parentheses, the number of test structures per system, assigned by `spglib` at symprec 0.1; the indexer benchmark of Section 3.6 assigns systems at symprec 0.01, so its per-system counts differ slightly, e.g. 39 against 34 triclinic). Not pre-specified.

| Crystal system (structures) | Null pattern | Learned cell | Indexer cell, system given | Indexer cell, system unknown | True cell (oracle) |
|------------------------|--------------|--------------|-----------------|-----------------|--------------|
| cubic (238) | 75.4 | 94.0 | 54.9 | 51.3 | 97.5 |
| hexagonal (105) | 27.9 | 39.7 | 65.7 | 55.9 | 85.1 |
| trigonal (98) | 20.7 | 21.1 | 35.4 | 28.6 | 77.9 |
| tetragonal (182) | 31.7 | 37.4 | 44.7 | 40.5 | 84.1 |
| orthorhombic (196) | 16.8 | 19.7 | 40.1 | 37.1 | 74.1 |
| monoclinic (147) | 14.7 | 9.5 | 13.2 | 14.1 | 61.0 |
| triclinic (34) | 12.7 | 6.9 | 0.0 | 3.9 | 37.3 |

**By crystal system (Table 2, Figure 3).** The learned cell is nearly as good as the true cell for cubic structures (94.0 against 97.5 %), where one length fixes the cell, and falls far behind it everywhere else, down to 9.5 % for monoclinic structures against 61.0 %. The pattern's contribution follows the same line: against the null-pattern arm the learned cell gains in the cubic (75.4 → 94.0 %), hexagonal, tetragonal and orthorhombic systems and loses in the monoclinic (14.7 → 9.5 %) and triclinic (12.7 → 6.9 %) systems. The indexer is the mirror image: it is the better source in every system except cubic and triclinic, by 26 points for hexagonal and 20 for orthorhombic structures, but reaches only 54.9 % for cubic structures, the system where it recovers only about half the cells (52.9 % strict cell match, Section 3.6). The two sources are therefore complementary: a structure-seed is matched by at least one of them in 59.0 % of cases (1769 of 3000, post hoc), against 40.9 and 41.4 % for each alone, which suggests that choosing between the two cells per pattern, for example by the agreement of the selected sample's simulated pattern, is worth testing.

![**Figure 3. Lattice-source comparison by crystal system.** Match rate (paper matcher) of the null-pattern, learned-cell, indexer (crystal system given, primitive candidate cells) and true-cell arms, pooled over three sampling seeds of one training run; error bars are 95 % Wilson intervals; n is the number of test structures per system (three structure-seeds each). The learned cell nearly reaches the true cell for cubic structures and falls far behind it in every other system; the indexer is the better source in every system except cubic and triclinic.](fig6_lattice_sources.pdf){#fig:sources}

### 5.3 The indexer control, as first run and corrected

**As first run.** With the indexed cells handed to the sampler in the conventional setting, the indexer arm matched 22.5 % with the crystal system given and 21.0 % without it, below the null-pattern arm (Table 1). Table 3 splits the structures by $k$, the ratio of the indexed cell's volume to the stored cell's. Where the indexed cell has the stored cell's volume ($k = 1$, 326 structures, mostly primitive lattices) the indexer arm matched 66.2 %, against 82.6 % for the oracle on the same structure-seeds. Where the indexed cell was two, three or four times the stored cell (294 structures), it matched 1 of 882 structure-seeds, against 82–97 % for the oracle. Those are the centred lattices: the stored MP-20 cell is primitive for 994 of the 1000 test structures, and 575 of the test structures have an A-, C-, F-, I- or R-centred lattice; for 235 of them the indexer returned exactly the conventional cell ($k$ equal to the centring multiplicity). The same split of the first redesign's indexer arm shows 0 matches for $k \ge 2$ as well, and the first revision's arm handed over the same cells; its per-system reading, that the learned head beat the indexer on cubic structures because of the indexer's larger cell error, was wrong, since 203 of the 238 cubic test structures are F- or I-centred (`analysis/indexer_breakdown.py`).

**Table 3.** Indexer arms by $k$ = V(cell as indexed) / V(stored cell), within 3 % (paper matcher, % of structure-seeds, three sampling seeds pooled; crystal system given unless marked). "Other": the indexed cell is of another volume, mostly a wrong cell. The $k$-split of the corrected arm was specified with amendment A6.

| $k$ (structures) | As first run | Corrected (A6) | Corrected, system unknown | True cell | Learned cell |
|---|---|---|---|---|---|
| 1 (326) | 66.2 | 66.2 | 61.1 | 82.6 | 39.7 |
| 2 (142) | 0.2 | 50.9 | 43.7 | 82.2 | 32.2 |
| 3 (46) | 0.0 | 46.4 | 35.5 | 86.2 | 52.2 |
| 4 (106) | 0.0 | 88.1 | 78.6 | 96.9 | 89.9 |
| other (341) | 2.7 | 3.2 | 4.3 | 74.9 | 32.9 |
| not indexed (39) | 0.0 | 0.0 | 3.4 | 37.6 | 6.0 |

**Corrected (amendment A6).** Converting each indexed cell to its primitive candidates (Section 3.6) leaves the $k = 1$ rows unchanged, as it must, and lifts the centred lattices from 0.2, 0 and 0 % to 50.9, 46.4 and 88.1 % for $k = 2$, 3 and 4. The corrected arm gains 567 structure-seeds over the arm as first run and loses 2 (p = 2 × 10⁻¹⁶⁶). The $k = 2$ group is the hardest to convert: an orthorhombic or monoclinic cell with $k = 2$ admits up to four centrings, so its 20 samples are split over up to four candidate cells. Where a candidate equals the stored cell (509 structures with the crystal system given, a post-hoc split), the corrected arm matches 76.8 % of structure-seeds against the oracle's 85.1 % on the same ones; where none does (491 structures), it matches 4.7 %. The indexer arm is therefore limited by indexing, not by the conversion: once it holds the right cell it performs nearly as the oracle does, and 34 of the 38 points between it and the oracle come from the 491 structures whose cell it does not recover. Without the crystal system the right cell is among the candidates for 465 structures and the arm matches 77.1 % of their structure-seeds.

**$Z_\text{f}$ downstream (the second report's question 3).** The model is given $Z_\text{f}$ through the atom list. Counting as a miss every structure whose $Z_\text{f}$, estimated from the cell volume with the per-element volumes of Section 3.1, would have been wrong moves the true-cell rate from 79.8 to 78.8 % (pre-specified) and the corrected indexer rate from 41.4 to 38.9 % [37.2, 40.7] (post hoc; the $Z_\text{f}$ estimate is taken from the cell as indexed). Once a cell is known, the number of formula units costs one to three points.

### 5.4 Head-to-head with external models on one harness

DiffractGPT (`knc6/diffractgpt_mistral_chemical_formula`) at n = 1000 (990 parseable outputs), PXRDnet (`therealgabeguo/cdvae_xrd_sinc100`) at n = 20 (limited by about 4 GPU-hours per material) and deCIFer (deCIFer_v1, conditioned on the pattern and the composition) at n = 300 (298 parseable) were re-scored on our `StructureMatcher` harness at the paper's tolerances. These runs and their numbers are unchanged from the first revision; they do not depend on any PXRD-Diff component. Crystalyze's checkpoint download is inactive, so it is cited but not reproduced. Unparseable external outputs are excluded from those denominators, whereas every PXRD-Diff miss counts.

**Table 4.** Head-to-head on MP-20 test (StructureMatcher ltol 0.2, stol 0.3, angle_tol 5°). The PXRD-Diff rows are this revision's checkpoint at three sampling seeds of one training run (n = 3 × 1000 structure-seeds; Section 5.2). The learned-cell row receives the pattern and the unit-cell contents (species and count); deCIFer receives the same cell contents, DiffractGPT the reduced formula and PXRDnet neither; the indexer row additionally gives its indexer the true crystal system. n is the number of scored structures; unparseable external outputs are excluded (DiffractGPT 10 of 1000, deCIFer 2 of 300). RMS is the `StructureMatcher` root-mean-square displacement of matched structures, normalised by $(V/N)^{1/3}$. The rows set the scale of the model and are not a ranking.

| Model | n | Match % [95 % CI] | All-correct % [95 % CI] | sg@0.1 % | RMS median |
|--------------------------------|-------|-------------------|-------------------|-----------|------------|
| PXRD-Diff, learned cell | 3000 | 40.9 [39.2, 42.7] | 38.6 [36.9, 40.4] | 41.7 | 0.002 |
| PXRD-Diff, indexer cell, crystal system given (A6) | 3000 | 41.4 [39.6, 43.1] | 36.5 [34.8, 38.2] | 39.5 | 0.005 |
| DiffractGPT (Choudhary, 2025) | 990 | 18.9 [16.6, 21.4] | 15.9 [13.7, 18.3] | 21.3 | 0.001 |
| PXRDnet sinc100 (Guo *et al.*, 2025) | 20 | 30.0 [14.5, 51.9] | 5.0 [0.9, 23.6] | 5.0 | 0.011 |
| deCIFer (Johansen *et al.*, 2025) | 298 | 73.8 [68.6, 78.5] | 69.5 [64.0, 74.4] | 83.6 | 0.009 |

On match rate (Figure 4) deCIFer leads at 73.8 %, PXRD-Diff's learned cell follows at 40.9 %, and PXRDnet (30.0 %, n = 20) and DiffractGPT (18.9 %) trail; PXRDnet's interval is too wide to place it against either neighbour. Two cautions apply to the PXRD-Diff rows. First, prior information: PXRD-Diff and deCIFer receive the unit-cell contents, which fix the number of formula units per cell (Section 3.1), DiffractGPT receives the reduced formula and PXRDnet predicts the composition itself, so PXRD-Diff is favoured over DiffractGPT and PXRDnet and level with deCIFer. Its own null-pattern arm shows how much the cell contents alone are worth: 34.6 %, above DiffractGPT and PXRDnet with no pattern at all (Section 5.2). Second, PXRD-Diff draws 20 samples per pattern and selects one by simulated-pattern agreement, so its inference compute is not matched to the single-pass external models. On the pattern itself the asymmetry runs the other way: DiffractGPT is conditioned on a 300-bin pattern (0.3° bins), an order of magnitude coarser than PXRD-Diff's 4251-bin input. Training data, output representation and any overlap between the external models' training sets and MP-20 test are not controlled here.

For PXRD-Diff, all-correct (38.6 %) sits close to match (40.9 %): a matched structure almost always has the right space group at symprec 0.1, and its median RMS displacement is 0.002 of the mean interatomic spacing, so matches are essentially exact rather than tolerance-stretched. DiffractGPT shows the same pattern (18.9 / 15.9 %) and deCIFer nearly so (73.8 / 69.5 %); PXRDnet does not (30 % match, 5 % all-correct), but at n = 20 its all-correct interval [0.9, 23.6] overlaps DiffractGPT's, so a difference in space-group recovery between the two is a hypothesis, not a finding (Section 6).

![**Figure 4. Head-to-head on one harness.** Match rate and all-correct on MP-20 test materials scored through one `StructureMatcher` harness; error bars are 95 % Wilson intervals. PXRD-Diff is this revision's checkpoint with its learned cell, no prior beyond the unit-cell contents, three sampling seeds of one training run pooled (n = 3 × 1000). DiffractGPT n = 990, PXRDnet n = 20, deCIFer n = 298. The PXRDnet intervals are wide.](fig5_threeway_headline.pdf){#fig:threeway}

### 5.5 Code audit and corrections

The referees' reading of the released code found (a)–(c) in the first round and (f)–(g) in the second. A systematic comparison of the text with the released records found (d), (e) and (k): it checked each equation of Section 3 against the function implementing it, each setting against the arguments stored in the released checkpoint, and each quoted number against its released record. This revision's own checks found (h)–(j). Items (a)–(e) were corrected in the first revision; (f)–(k) are corrected here.

(a) *Atomic form factor.* The submitted simulator evaluated $\sum_k a_k \exp(-b_k s^2)$ with coefficients fitted for $Z - 41.78214\,s^2 \sum_k a_k \exp(-b_k s^2)$, so for silicon $f(0) = 5.8$ instead of 14. Corrected in the first revision and re-validated (mean Pearson against `XRDCalculator` 0.952 → 0.988 over 1000 structures). The corrected module is the one used for selection here.

(b) *Pattern loss in x₀-residual mode.* The submitted training code evaluated the pattern loss on the residual tensor rather than on the clean-coordinate estimate. Corrected in the first revision. The Phase 19 model has no pattern loss.

(c) *Indexer fallback.* In the submitted version, patterns the indexer could not index (39 of 1000) were silently given the true cell. Since the first revision they are scored as misses, and their count is recorded in every run.

(d) *Reported learning rate.* The submitted text gave $5 \times 10^{-4}$; the stored arguments give $10^{-3}$. Corrected in the first revision. All Phase 19 settings in Section 3.3 are read from the stored arguments.

(e) *Perturbation-study figures.* The submitted text quoted match rates that did not correspond to the released record. Corrected in the first revision; the study itself is now superseded by (h) (Appendix B).

(f) *Reference lattice in the learned-cell mode (second report, question 1).* The earlier denoiser computed its distance features in whatever cell it was handed. Training handed it the reference cell while it denoised that cell's parameters, and in the learned-cell mode the sampler did the same, because `_params_to_approx_lattice()` returned its input, the reference cell. The referee's reading of the code is correct, and the learned-cell results of both earlier versions (v21 0 / 1949; v22 58 / 3000) were not no-true-lattice measurements. Re-sampling the v22 checkpoint with the reference cell excluded, the distances computed in the cell being sampled, gave 58 / 3000 with the same per-structure matches (McNemar 0 / 0), which (h) explains. The Phase 19 model computes no distances; in its learned-cell mode the sampler does not read the cell argument, and a test confirms the sampled structures do not change when that argument is replaced by an all-NaN cell.

(g) *Minimum image (second report, question 2).* `periodic_distances()` wrapped each fractional difference component-wise to $[-0.5, 0.5]$ before the Cartesian transform, which is the minimum image only in orthogonal cells. On the 1000 test structures as stored it returned a longer image for 16.2 % of atom pairs and 6.3 % of nearest-neighbour distances, in 72.4 % of the structures (triclinic 97 %, monoclinic 91 %, cubic 84 %, because MP-20 stores many cubic structures as primitive cells with oblique axes); the median overestimate was 1.6 Å, and against `pymatgen`'s minimum-image distances 14.4 % of pairs differ on the first 200 structures, the rounded distance never shorter (`analysis/q2_min_image.py`). It affected the earlier denoiser's input features in every run. The function now returns the shortest of the 125 images within ±2 cells and agrees with `pymatgen` to within 10⁻³ Å on all 1000 test structures and on six synthetic cells, five of them oblique (`tests/test_r2_fixes.py`). The Phase 19 denoiser does not use it: its pair features are Fourier features of fractional differences, which are periodic by construction.

(h) *The earlier coordinate model never trained (found while fixing (f) and (g)).* The fix of (f) changed nothing (above), because the trained denoiser's coordinate output did not depend on its per-atom inputs. On 128 test structures, redrawing the noisy coordinates changed the v22 coordinate output by a relative 7 × 10⁻⁸, randomising the species changed it by 0, and computing the distances in the reference, noisy, 1.5-times-scaled or a distant cell changed it by about 10⁻⁷; v21, the submitted checkpoint, behaved the same (`analysis/denoiser_collapse/`). The coordinate loss of every run sat at about 0.07 from step 100 onward, and the identity predictor, which returns the noisy coordinates, scores 0.0719 on the same objective against v22's final 0.0707. The cause is the coordinate diffusion: a unit-variance variance-preserving schedule on a period-1 torus. For $t > 0.188$, 81 % of training timesteps, the wrapped noise is nearly uniform, so the noisy coordinates carry almost no information about the clean ones; the scaled term $\sqrt{\bar\alpha}\,\mathbf{F}_0$ is not defined on the torus; and the coordinate embedding was not periodic. The cross-attention to the pattern was saturated as well (entropy 0.03 nats against 8.4 for uniform attention, output about 1900 times the atom state), so every atom of a structure received the same vector. A patched architecture (pre-norm cross-attention, sender masking) failed a pre-set input-sensitivity check at every checkpoint from 2000 to 10 000 steps and diverged. Consequently every PXRD-Diff number of the submitted and first-revised versions measured the sampler's dynamics with best-of-20 selection and coordinate refinement in the given or sampled cell, not a learned coordinate model: the Phase 4 ablation, the oracle gap, the indexer comparison, the lattice-perturbation study and the end-to-end numbers of the pooling ablation. They are withdrawn from the main text and kept, labelled as superseded, in Appendix B. The external baselines, the simulator validation, the indexing accuracy and the $Z_\text{f}$ analysis do not involve the earlier model and stand.

(i) *Coordinate refinement (found in this revision).* The earlier versions refined every selected structure with 200 Adam steps on the fractional coordinates against the pattern loss, learning rate $10^{-3}$. Adam's normalised step moves each coordinate by about the learning rate per step whatever the gradient, up to about 0.2 in fractional units. Applied to the unrefined null-pattern structures of the first redesign (n = 1000) and re-scored by the same script, it lowered the paper-matcher rate from 27.3 to 14.4 % (129 structures lost, none gained) and the DiffCSP-matcher rate from 34.0 to 29.7 %, raised the number of atom pairs closer than 0.5 Å from 1 to 87, and moved the median structure's largest atom by 1.31 Å; at learning rate $10^{-4}$ the paper-matcher rate was unchanged (27.3 → 27.4 %) and the DiffCSP-matcher rate rose from 34.0 to 35.0 % (`analysis/g3_diag/refine_effect.py`). Refinement also made the first redesign's comparison of the learned-cell arm (refined) with the null-pattern arm (not refined) unfair. It was removed before any Phase 19 run, and the first redesign's lattice-source arms are superseded.

(j) *Indexed cells in the conventional setting (found in this revision).* The indexer returns conventional cells and the model works in the stored, mostly primitive cells with their atom lists. Every earlier indexer arm handed the conventional cell to the sampler unchanged, so for every centred lattice the cell was 2, 3 or 4 times too large for the atoms it had to hold. Section 5.3 measures the effect and Section 3.6 gives the correction; both the corrected and the as-run arms are reported.

(k) *Text against records.* The simulation wavelength was labelled Cu Kα₁; it is the weighted Kα mean, 1.54184 Å. The structure count of the simulated dataset is 45 229, not 45 196. The stored MP-20 cells hold at most 20 atoms, and the text said "per conventional cell", but they are mostly primitive. The coordinate root-mean-square deviation was reported in ångströms; `StructureMatcher.get_rms_dist` returns it normalised by $(V/N)^{1/3}$, as do CDVAE and DiffCSP, so the all-correct threshold of 0.1 is in those units. And "composition" understated the unit-cell contents the model receives (Section 3.1).

The corrected code, the per-structure records, the audit scripts and the tests for (a), (f), (g) and (j) (`tests/test_debye_form_factor.py`, `tests/test_r2_fixes.py`, `tests/test_csp_model.py`, `tests/test_centring.py`) are in the released repository.

---

## 6. Discussion

**The cell is the bottleneck.** The four lattice sources share every weight, every sample budget and every structure, so their differences isolate the cell. With the true cell the model matches 79.8 % of structure-seeds; generating the cell takes it to 40.9 %, and the paired test is lopsided (1189 gained with the true cell, 21 lost). The null-pattern breakdown says the same from the other side: when the generated cell is right, its single sample matches 77.9 % of the time under DiffCSP's matcher, against 86.0 % for the oracle with 20 samples under the same matcher, and the generated cell is right for only half the structures (Section 5.1). Coordinates are not free: even the oracle misses a fifth of the structure-seeds, 388 of its 605 misses orthorhombic, monoclinic or triclinic. But recovering the cell is where most of the loss occurs.

**The pattern adds little beyond the cell contents.** Without the pattern the model matches 34.6 %; with it, 40.9 %. The unit-cell contents carry most of the information the model uses, as they do for crystal-structure prediction, and the 6.3 points the pattern adds are concentrated in high-symmetry structures. For monoclinic and triclinic structures the pattern-conditioned mode does worse than the null-pattern mode (Section 5.2). That split is post hoc, and two explanations are open: the conditioning may pull the generated cell towards the wrong lattice, or the selection among samples, which uses a 256-bin simulated pattern, may prefer a wrong cell whose coarse pattern happens to fit. The given-cell arms bear on the second: with the cell fixed, the selection picks among coordinate samples only, and the oracle's low-symmetry rates (61.0 % monoclinic, 37.3 % triclinic) are far above the learned cell's. We read the result as evidence that the pattern-to-cell step is not learned well by this model, not as a property of PXRD inversion in general.

**A classical cell does as well as the learned one, and is limited by indexing.** Supplied with the true crystal system, the classical indexer's cells, converted to the primitive setting the model works in, give 41.4 %, level with the learned cell (p = 0.69), and without the crystal system 37.7 %. Where the indexer recovers the cell the model matches nearly as often as with the true cell (76.8 against 85.1 % of the same structure-seeds); where it does not, almost never (4.7 %). The indexer's limit is the indexing itself, which fails for about half the patterns even with exact peak positions and is weakest for cubic and low-symmetry cells (Section 3.6). The learned and the indexed cell succeed on different structures (Table 2): the learned cell on cubic structures, the indexer in the other systems, and at least one of the two matches 59.0 % of structure-seeds. PXRDGen, which can accept an independently determined cell (Li *et al.*, 2025), and XRDSol, which takes an indexed cell as input (Yu *et al.*, 2026), build on the same observation. On this evidence a generative model gains most from a searched cell where the search succeeds and from its own cell where it fails; choosing between the two per pattern is the next experiment.

**Measurement.** Two lessons generalise. First, a harness defect can make a control look like a negative result: the conventional-cell indexer arm scored below the no-pattern arm, and the cause was a cell-setting mismatch that zeroed every centred lattice, not the indexer (Section 5.3). A per-structure split by an obvious covariate, here the ratio of the supplied cell's volume to the stored cell's, exposed it in minutes. Second, an internal null arm is a stronger reference than a published number. Our backbone missed DiffCSP's published rate, so every comparison in Section 5.2 is made against the same network without the pattern, paired on the same structures. On the shared harness of Section 5.4, PXRD-Diff's all-correct rate stays close to its match rate, as deCIFer's and DiffractGPT's do, while PXRDnet's falls from 30 % to 5 %; at n = 20 that difference is a hypothesis about how diffusion decoders and CIF-token decoders recover symmetry, and the harness is what makes it testable.

---

## 7. Limitations

- **Scope.** The model is given the unit-cell contents, which fix the number of formula units per cell; Section 3.1 shows that number is recoverable from the cell volume once a cell is known. Patterns are ideal simulations (no instrument profile, zero shift, sample displacement, preferred orientation, asymmetry or background), on MP-20 only (at most 20 atoms per cell; no larger cells, organics or disorder).
- **A weaker backbone than DiffCSP.** The null-pattern anchor failed its pre-registered bar (41.2 % against 45 %; DiffCSP 51.5 %), with the generated cell behind most misses (Section 5.1). The learned-cell and null-pattern rates would likely rise with a backbone that reached DiffCSP's rate; the given-cell rates depend less on it. One recipe difference, diffusing six cell parameters rather than the lattice matrix, is untested.
- **Statistics.** One training run; the three seeds are sampling seeds, so training-seed variance is not measured. The paired comparisons of the original arms were specified after their pooled rates were seen (the A6 comparisons were fixed beforehand). The DiffCSP-matcher rates are pooled, without paired tests. The per-system splits are post hoc.
- **Inference compute.** Twenty samples per pattern with simulated-pattern selection; the external models of Section 5.4 run once per pattern.
- **Indexer realism.** The given-system indexer receives the true crystal system, which classical practice must infer; the unknown-system run removes it. Peak positions are exact. A zero-shift and sample-displacement sweep of the indexer alone (n = 300, run for the first revision) raised its mean cell-length error from 1.24 Å on the clean patterns to 1.40 Å at a zero shift of 0.05° and 1.62 Å at a sample displacement of 0.10°, and lowered its strict cell match from 50.7 to 43.7 and 35.3 %, so the indexer's exact cells depend on well-calibrated input. The A6 conversion chooses the lattice centring from the given atom list; with only the formula known, the centring would have to come from systematic absences, which our indexer does not determine. The GSAS-II path for low-symmetry cells is experimental.
- **External baselines.** PXRDnet is scored on n = 20 (95 % interval about ±20 points). Patterns are not bit-identical across the three preprocessors (PXRD-Diff 4251-bin 2θ, DiffractGPT 300-bin 2θ, PXRDnet a 4096-point Q grid with sinc² broadening, downsampled to 512 bins). Parse failures are excluded from the external denominators but every PXRD-Diff miss counts. Overlap between the external models' training sets and MP-20 test was not assessed.
- **Match metric.** `StructureMatcher` runs with `scale=True`, so the match rate is invariant to a uniform scaling of the cell; the absolute scale enters through pattern Pearson and $R_{wp}$.

---

## 8. Conclusion

A periodic conditional diffusion model, run in four modes that differ only in where the unit cell comes from, locates the main failure of PXRD inversion in this model in the recovery of the cell. With the true cell it matches 79.8 % [78.4, 81.2] of 3000 structure-seeds from MP-20 test; generating the cell from the pattern gives 40.9 % [39.2, 42.7], and the paired test gains 1189 structure-seeds with the true cell and loses 21. Withholding the pattern gives 34.6 %, so the pattern adds 6.3 points beyond the unit-cell contents, mostly in high-symmetry structures. A classical autoindexer supplied with the true crystal system, its conventional cells converted to primitive cells, ties the learned cell at 41.4 % [39.6, 43.1] (p = 0.69; 37.7 % without the crystal system), and the two succeed on different crystal systems. A pre-registered anchor against DiffCSP failed (41.2 % against a 45 % bar), so the backbone is weaker than DiffCSP's and every comparison is made against the model's own null arm. Review showed that the coordinate model of the earlier versions never trained, which withdraws all of their PXRD-Diff numbers, and this revision found and corrected a refinement step that destroyed matches and an indexer-arm defect that zeroed every centred lattice. On one harness deCIFer, PXRDnet and DiffractGPT reach 73.8, 30.0 and 18.9 %. Code, the checkpoint, the pre-registration log with its amendments, all per-structure records and both indexer paths are released.

---

## Acknowledgements

*Use of AI tools.* The author used a large language model (Claude, Anthropic) as a writing assistant throughout this work, for drafting and editing text under the author's direction. The author reviewed all text, and takes full responsibility for their content.

We thank the maintainers of `pymatgen`, `spglib`, the CDVAE benchmark, DiffCSP, GSAS-II, and the upstream maintainers of DiffractGPT (`atomgptlab/atomgpt`), PXRDnet (`gabeguo/cdvae_xrd`) and deCIFer for releasing checkpoints and code that made this work possible. This work used Anvil at Purdue University through allocation CHE260157 from the Advanced Cyberinfrastructure Coordination Ecosystem: Services & Support (ACCESS) program, which is supported by U.S. National Science Foundation grants #2138259, #2138286, #2138307, #2137603 and #2138296. The earlier versions of this work used rented RTX 5090 instances on Vast.ai (about USD 28).

## Author Contributions (CRediT)

F. Cai: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – Original Draft, Writing – Review & Editing, Visualization, Project administration.

## Conflict of Interest

The author declares no competing interests.

## Funding

This research received no external funding.

## Data and Code Availability

Source code, the pre-registration log with its amendments, the run logs and all per-structure evaluation records are openly available in the GitHub repository at https://github.com/fronkt/pxrd-diff, and are archived with the trained checkpoints at Zenodo under the concept DOI [10.5281/zenodo.20738993](https://doi.org/10.5281/zenodo.20738993), which resolves to the latest version. The version archived for this revision (source at the revised commit, the Phase 19 checkpoint and the `paper/phase19_results/` records) is [10.5281/zenodo.24665518](https://doi.org/10.5281/zenodo.24665518). Earlier versions, with the v21 and v22 checkpoints, remain under the concept DOI. The MP-20 dataset is publicly available via the CDVAE benchmark. All experiments reproduce from `requirements.txt` and the `scripts/` pipeline; the box scripts that ran them are under `paper/submissions/JAC-R2/box/`.

## Ethics Declaration

This study uses no human subjects, animal subjects, or sensitive data. The MP-20 dataset is composed entirely of publicly available crystal structures from the Materials Project.

---

## References

Boultif, A. & Louër, D. (2004). *J. Appl. Cryst.* **37**, 724–731. DOI: 10.1107/S0021889804014876.

Chitturi, S. R., Ratner, D., Walroth, R. C., Thampy, V., Reed, E. J., Dunne, M., Tassone, C. J. & Stone, K. H. (2021). *J. Appl. Cryst.* **54**, 1799–1810. DOI: 10.1107/S1600576721010840.

Choudhary, K. (2025). *J. Phys. Chem. Lett.* **16**, 2110–2119. DOI: 10.1021/acs.jpclett.4c03137. Reproduced from HF checkpoint `knc6/diffractgpt_mistral_chemical_formula` and code at `github.com/atomgptlab/atomgpt`.

Cuocci, C., Corriero, N., Dell'Aera, M., Falcicchio, A., Rizzi, R. & Altomare, A. (2022). *Comput. Mater. Sci.* **210**, 111465. DOI: 10.1016/j.commatsci.2022.111465.

de Wolff, P. M. (1968). *J. Appl. Cryst.* **1**, 108–113. DOI: 10.1107/S002188986800508X.

Favre-Nicolin, V. & Černý, R. (2002). *J. Appl. Cryst.* **35**, 734–743. DOI: 10.1107/S0021889802015236.

Guo, G., Saidi, T. L., Terban, M. W., Valsecchi, M., Billinge, S. J. L. & Lipson, H. (2025). *Nat. Mater.* **24**, 1726–1734. DOI: 10.1038/s41563-025-02220-y (Author Correction: 10.1038/s41563-025-02301-y; preprint arXiv:2406.10796). Reproduced from HF checkpoint `therealgabeguo/cdvae_xrd_sinc100` and code at `github.com/gabeguo/cdvae_xrd`.

Guo, J. & Schwalbe-Koda, D. (2026). Generative inversion of spectroscopic data for amorphous structure elucidation. arXiv:2603.23210.

Ho, J., Jain, A. & Abbeel, P. (2020). Denoising diffusion probabilistic models. *Advances in Neural Information Processing Systems*, Vol. 33, 6840–6851.

Jiao, R., Huang, W., Lin, P., Han, J., Chen, P., Lu, Y. & Liu, Y. (2023). Crystal structure prediction by joint equivariant diffusion. *Advances in Neural Information Processing Systems*, Vol. 36.

Johansen, F. L., Friis-Jensen, U., Dam, E. B., Jensen, K. M. Ø., Mercado, R. & Selvan, R. (2025). deCIFer: crystal structure prediction from powder diffraction data using autoregressive language models. *Transactions on Machine Learning Research* (arXiv:2502.02189).

Křivý, I. & Gruber, B. (1976). *Acta Cryst.* A**32**, 297–298. DOI: 10.1107/S0567739476000636.

Lai, Q., Xu, F., Yao, L., Gao, Z., Liu, S., Wang, H., Lu, S., He, D., Wang, L., Zhang, L., Wang, C. & Ke, G. (2025). *Adv. Sci.* **12**, 2410722. DOI: 10.1002/advs.202410722.

Li, Q., Jiao, R., Wu, L., Zhu, T., Huang, W., Jin, S., Liu, Y., Weng, H. & Chen, X. (2025). *Nat. Commun.* **16**, 7428. DOI: 10.1038/s41467-025-62708-8.

Nichol, A. & Dhariwal, P. (2021). Improved denoising diffusion probabilistic models. *Proceedings of the 38th International Conference on Machine Learning*, PMLR **139**, 8162–8171.

Parackal, A. S., Goodall, R. E. A., Faber, F. A. & Armiento, R. (2024). *Phys. Rev. Mater.* **8**, 103801. DOI: 10.1103/PhysRevMaterials.8.103801.

Riesel, E. A., Mackey, T., Nilforoshan, H., Xu, M., Badding, C. K., Altman, A. B., Leskovec, J. & Freedman, D. E. (2024). *J. Am. Chem. Soc.* **146**, 30340–30348. DOI: 10.1021/jacs.4c10244. Code: `github.com/ML-PXRD/Crystalyze`. We could not reproduce: the checkpoint download link is marked "not yet active" in the upstream README (verified 2026-06-01).

Segal, N., Subramanian, A., Li, M., Miller, B. K. & Gómez-Bombarelli, R. (2026). *Digital Discovery* **5**, 1590–1599. DOI: 10.1039/D6DD00017G. (Preprint: arXiv:2512.04036.)

Toby, B. H. & Von Dreele, R. B. (2013). *J. Appl. Cryst.* **46**, 544–549. DOI: 10.1107/S0021889813003531. Code: `github.com/AdvancedPhotonSource/GSAS-II`.

Werner, P.-E., Eriksson, L. & Westdahl, M. (1985). *J. Appl. Cryst.* **18**, 367–370. DOI: 10.1107/S0021889885010512.

Xie, T., Fu, X., Ganea, O.-E., Barzilay, R. & Jaakkola, T. (2022). Crystal diffusion variational autoencoder for periodic material generation. *International Conference on Learning Representations*.

Yu, D., Zhu, Z., Leng, F. & Zhu, Y. (2026). *Nat. Commun.* **17**, 3274. DOI: 10.1038/s41467-026-70035-9.

Zeni, C., Pinsler, R., Zügner, D., Fowler, A., Horton, M., Fu, X., Wang, Z., Shysheya, A., Crabbé, J., Ueda, S., Sordillo, R., Sun, L., Smith, J., Nguyen, B., Schulz, H., Lewis, S., Huang, C.-W., Lu, Z., Zhou, Y., Yang, H., Hao, H., Li, J., Yang, C., Li, W., Tomioka, R. & Xie, T. (2025). *Nature* **639**, 624–632. DOI: 10.1038/s41586-025-08628-5.

---

## Appendix

### A. Run history

Every training run discussed in the three versions of this paper, with what changed and where its results now stand. The logs of the revision runs are in the released repository under `paper/submissions/JAC-R1/analysis/` and `paper/submissions/JAC-R2/analysis/`, the released checkpoints are in the Zenodo archive (Data and Code Availability), and the pre-registration log is `tasks/todo.md`.

| Run | Model | What changed | Outcome | Status |
|---|---|---|---|---|
| v4–v9 | earlier denoiser, 3.5–3.7 M | pooling and conditioning variants, pattern-loss weight sweep | ~1 % match | superseded, Section 5.5(h) |
| v10–v16 | earlier denoiser, 3.7–3.8 M | lattice-input fix, x₀-residual, Wyckoff embedding, distance loss (Phase 4 ablation) | 0.8–2.5 % match, true cell | superseded (Appendix B) |
| v17–v20 | earlier denoiser, 3.7 M | constrained lattice and space-group heads; encoder variants | no gain | superseded |
| v21 | earlier denoiser, 3.7 M | submitted checkpoint | learned 0 / 1949, indexer 1.5 %, oracle 4.5 % | superseded |
| v22 | earlier denoiser, 3.7 M | v21 retrained with the form-factor and pattern-loss corrections (first revision) | learned 1.9 %, indexer 1.6 %, oracle 5.5 % | superseded |
| v23 | earlier denoiser | v22 with the corrections (f) and (g) | collapsed as v22 did; stopped at ~14 k steps | abandoned, Section 5.5(h) |
| v24 | earlier denoiser, patched | pre-norm cross-attention, sender masking | failed the input-sensitivity check at 2 k–10 k steps; diverged | abandoned |
| v30 | periodic denoiser, d = 256 | first redesign (DiffCSP-style coordinates, Section 3.2), stored cells, 10 Fourier frequencies, pattern dropped for 10 % of examples | G1 failed, G2 passed, G3 failed (34.0 %); lattice-source arms refined | superseded, Section 5.5(i) |
| Phase 19 | periodic denoiser, d = 384, 14.9 M | Niggli-reduced cells, 128 Fourier frequencies, pattern dropped for 30 % of examples, no refinement | G3 failed (41.2 %); lattice-source comparison under A5, indexer conversion under A6 | this paper |

### B. Superseded results of the earlier model

The results below were produced by the earlier model, whose coordinate channel never trained (Section 5.5(h)); the learned-cell rows also carry the reference-lattice leak (f), every row the image error (g), and the end-to-end rows the refinement of (i) and, for the indexer, the cell setting of (j). They are not evidence about PXRD-Diff as revised. They are kept so that a reader of the earlier versions can trace what changed; the earlier versions of the paper give the full tables.

- **Lattice-source comparison (v22, first revision).** Learned head 1.9 % [1.5, 2.5], indexer with crystal system 1.6 % [1.2, 2.1], indexer without it 1.4 % [1.0, 1.9], true-cell oracle 5.5 % [4.7, 6.4] (n = 3 × 1000 structure-seeds). The submitted v21 checkpoint gave 0 of 1949 scorable learned-head structure-seeds, 1.5 % (46 / 3000) and 4.5 %. The paired "oracle gap" (134 gained, 27 lost, p = 3 × 10⁻¹⁸), the learned-head versus indexer tie (42 against 52, p = 0.35) and its per-system split were the first revision's central results.
- **Phase 4 ablation (v10–v16, true cell, one training seed each).** Match 0.8–2.5 %. The ε → x₀-residual switch, whose single-seed match lift did not replicate across seeds, and the lattice-input fix, which lowered the lattice loss from 1.0 to about 0.02, were its findings; a Wyckoff-letter embedding destabilised the lattice loss (~0.6 against ~0.02).
- **Lattice-perturbation study (v21, n = 300 per level, one sampling seed).** Match fell from 2.0 % at zero cell-length error to 0.33 % at 0.40 Å, and pattern Pearson from 0.52 to 0.05, the basis of the first revision's ~0.5 Å working tolerance.
- **Pooling ablation (v21 and v22 encoders, frozen).** Heads regressing the cell from the global pooled vector, from position-aware attention pooling, or from explicit peak positions reached length MAEs of 1.12–1.31 Å, at most 13 % below the checkpoint head, and recovered 0.5–1.2 % end to end. That the regression heads' error did not fall when peak positions were added is a statement about those encoders and heads; its end-to-end numbers are superseded.
- **Failed interventions.** Top-K Debye rerank of indexer cells (1.6 → 1.0 %), Debye-gradient guidance during sampling (no gain, n = 200), Wyckoff embeddings and a distance-matrix auxiliary loss (single seeds, below the baseline).
- **First redesign (v30), lattice-source arms.** Learned 27.0–28.8 %, oracle 68.0–69.3 %, indexer 16.1–17.1 %, indexer without crystal system 14.7–15.7 % (three sampling seeds), null pattern 27.4 % (one seed, unrefined), all paper matcher. Every arm except the null was refined (i), and the indexer arms carry (j).

### C. Differentiable simulator validation details

Pearson correlations between the simulator and `pymatgen.XRDCalculator` on the 256-bin coarse grid, first 1000 MP-20 test structures (per-structure values in `simulator_revalidation.json` and the script `revalidate_simulator.py`, both in `paper/submissions/JAC-R1/analysis/`). "Submitted" is the bare Gaussian sum of the submitted version; "corrected" is the `pymatgen` convention of Section 3.5. The $\le 5$ range is the configuration used for selection; the $\le 10$ range is the default of `scripts/04_verify_debye.py`.

| Reflection range | Expression | n | Mean | Median | Min | Fraction > 0.9 |
|----------------------|-------------|------|----------|----------|---------|------------|
| $|h|,|k|,|l| \le 5$ | submitted | 1000 | 0.952 | 0.969 | 0.23 | 0.907 |
| $|h|,|k|,|l| \le 5$ | corrected | 1000 | 0.988 | 0.999 | 0.25 | 0.980 |
| $|h|,|k|,|l| \le 5$ | submitted | 50 | 0.939 | 0.971 | 0.49 | 0.90 |
| $|h|,|k|,|l| \le 5$ | corrected | 50 | 0.974 | 0.998 | 0.52 | 0.92 |
| $|h|,|k|,|l| \le 10$ | submitted | 1000 | 0.960 | 0.972 | 0.54 | – |
| $|h|,|k|,|l| \le 10$ | corrected | 1000 | 0.999 | 1.000 | 0.58 | – |
| $|h|,|k|,|l| \le 10$ | submitted | 50 | 0.963 | 0.972 | 0.90 | – |
| $|h|,|k|,|l| \le 10$ | corrected | 50 | 0.999 | 1.000 | 0.98 | – |

The corrected expression scores at least as high as the submitted one on every one of the 1000 structures. Gradients through the structure factor with respect to fractional coordinates were verified non-zero and finite. The regression test `tests/test_debye_form_factor.py` pins $f(0) = Z$, agreement with the `pymatgen` expression at further $(Z, s)$ points, rejection of the legacy convention, and agreement with `XRDCalculator` on NaCl (Pearson > 0.99).

### D. Reproducibility checklist

- [x] Hyperparameters specified, read from the stored checkpoint arguments (Section 3.3)
- [x] Dataset and split specified (Section 4; canonical CDVAE MP-20, Niggli-reduced cells)
- [x] Evaluation protocol specified, both matchers (Section 4)
- [x] Seeds: training seed 0 (one training run); sampling seeds 0, 1, 2 for every arm
- [x] Pass criteria and amendments fixed before the runs they govern (`tasks/todo.md`)
- [x] Compute environment: PyTorch 2.8 (A100, training start) and 2.7 (L40S, the rest of training and all sampling), CUDA 12.8, Python 3.12
- [x] Code, checkpoint, box scripts, per-structure records and analysis scripts released
