# Roadmap

Detailed plan: `personal-cv-resume/applications/uva-amlab-iqbal/progetto-ml-simmetrie.md`. **Closed on 2026-11-21 for the application**: notebooks 01-12 (11, φ⁴, completed on 2026-11-22 and kept in the application repo: Alessio's decision). The rest is under "After the application".

## Stage 0: setup
- [x] VS Code + uv + PyTorch, project
- [x] `energy` function (2D Ising, periodic boundaries)
- [x] Tests with `assert`
- [x] Repo on GitHub with a first commit

## Stage 1: 2D Ising + ML (12-19 Nov)
- [x] Metropolis with local ΔE
- [x] Thermalization: E and M per sweep, choose how many sweeps to discard (CUT = 5000)
- [x] Energy, magnetization, specific heat, susceptibility vs T and L (figures): `03_observables_vs_T_L.ipynb`
- [x] Check: Onsager T_c ≈ 2.269 (peaks of c and χ approach T_c with L; T grid sparse near T_c)
- [x] Wolff algorithm near T_c (+ test); figure `critical_slowing_down.png`: z ≈ 0.22-0.32 for Wolff, 1.4-1.5 for Metropolis
- [x] Supervised phase classifier (PyTorch, Z2-invariant; L = 8..64)
- [x] Unsupervised PCA / autoencoder + clustering (notebook 07)

## Stage 2: Z₂ gauge theory in 3D (20 Nov - 3 Dec)
- [x] 3D Z₂ gauge simulation, Wilson loops (area/perimeter): `gauge.py` (Claude), notebook `08_gauge_z2_3d.ipynb` executed
- [x] Gauge invariance tests (`test_gauge.py`)
- [x] 1-form symmetry: centre flip, Polyakov loop, ⟨|P|⟩ vs β for L = 4, 6, 8 (notebook 08, section 5)

## Stage 2b: ML from scratch and 3D O(2) φ⁴ (Alessio's choice, 2026-11-20)
Physics and choices: [`docs/2026-11-20-physics-questions.md`](docs/2026-11-20-physics-questions.md).
- [x] Structure: `numpy_ml.py` + `10_ml_from_scratch_numpy.ipynb`; `phi4.py` + `11_phi4_o2_3d.ipynb` (completed on 2026-11-22)
- [x] ML from scratch (numpy): gradient check, logistic regression (raw spins 50%, Z2-even inputs 84-91%) and MLP with hand-written backprop (89%)
- [x] `12_three_paradigms_numpy.ipynb` (2026-11-21): the three paradigms on one page (classifier on |m|, e; PCA + k-means; Q-learning on a 5x5 grid), `gridworld_step` + test
- [x] ML from scratch: PCA (corr(PC1, m) = 1.00) + k-means (3 clusters); RBM with CD-1 (e, |m| close to Monte Carlo, energy shifted by ~+0.04); tabular Q-learning on a 3x3 Ising (optimal policy from 510/510 starts)

## Delivery (3-5 Dec)
- [x] README in English with figures (2026-11-21)
- [x] "What I learned / what did not work" page: section 5 of notebook 10 and the summaries of notebooks 04, 06
- [x] Public repo (public since 2026-12-05), link in CV and letter

## Quality pass (2026-12-10)
- [x] Common layout of the showcase repos: `src/ tests/ notebooks/ figures/ docs/`, run as `python -m src.<module>`
- [x] `ising.py` comments rewritten as explanations (trajectories checked identical to the old version, same seed); module docstrings with the intuition
- [x] README rewritten (question, short answer, intuition, method, results); roadmap and CLAUDE.md in English
- [ ] Alessio answers the explain-back questions below

## Explain-back questions (for Alessio, answer without looking)
- [ ] Why does Metropolis sample exp(-E/T)? State detailed balance and check it for the acceptance rule.
- [ ] Why is delta_energy O(1), and why is that the whole reason Metropolis is cheap?
- [ ] Wolff: why can a site never join the cluster twice? At T = 0 from a ground state the cluster is the whole lattice: why is flipping it allowed?
- [ ] What is tau_int, and how does it enter the error bars? Why was z for Metropolis underestimated (1.4-1.5 vs 2.17)?
- [ ] Why does a linear classifier on raw spins sit at 50%, and why does a 13-parameter network with translation + Z2 invariance match the big ones?
- [ ] PCA finds 3 clusters: why is that 2 phases?
- [ ] Histogram reweighting: write the formula, and explain why the usable window shrinks as 1/sqrt(N).
- [ ] Gauge invariance vs 1-form symmetry: which one is a redundancy, which one can break, and what does the Polyakov loop measure?
- [ ] test_wolff_2 uses a fixed tolerance of 0.1: how would you build a proper error bar for that comparison?

## After the application
- [ ] CNN vs gauge-invariant network on the Z2 gauge configurations (ablation)
- [x] φ⁴: action, local ΔS, Metropolis + overrelaxation + Wolff (numba) with tests (λ = 0 exact Gaussian, λ → ∞ = XY): `phi4.py` + `test_phi4.py` (2026-11-22)
- [x] φ⁴: check against XY, Binder crossings at 2κ = β_c = 0.4541655 (cond-mat/0504173): notebook 11 executed; U crossings at 0.459-0.462, L·Υ at 0.449-0.452 (L = 4..12), compatible to 10⁻²
- [x] φ⁴: |M|, χ, Binder, helicity modulus, |φ|, vortex density: implemented; vs κ for λ = 1 and ∞ at L = 8 (notebook 11). Still to do: finer scans and larger L for finite λ, κ_c(λ), ξ from the correlator
- [ ] φ⁴: O(2)-invariant classifier vs baseline (ablation) + PCA

## Ideas
- [x] Histogram reweighting (Ferrenberg-Swendsen 1988) from the T = 2.27 data: continuous c(T), χ(T), peaks for each L (notebook 09)
- [ ] RBM of notebook 10: still under-trained at T = 3.5 (reconstruction error still falling at 300 epochs); more epochs or PCD, check the thermalization of the chains
- [ ] Reweighting: multi-histogram over all T, h ≠ 0 and Lee-Yang zeros, Wang-Landau for g(E)
- [x] Long-lived excitations (`05_long_lived_excitations.ipynb`): local ~3 sweeps, domain ∝ area, wrapped strip ~L^4, conserved wave (Kawasaki) τ ∝ 1/k²
- [ ] After the application: φ⁴ with gauge links and β_g (abelian Higgs, particle-vortex duality), vortex fugacity (Villain), breaking scale of the 1-form symmetry; compact U(1); a network that learns a conserved charge; diffusion models on Ising configurations
- [ ] Thermodynamic entropy S(T) from c: S(T) = ln 2 - ∫_T^∞ c/T' dT', compared with Onsager's exact result
- [ ] Entanglement entropy of the 1D quantum chain in a transverse field (dual of the classical 2D Ising): at T_c it grows as (c/3) log L with c = 1/2
- [ ] Classical mutual information between two halves of the lattice (classical analogue of entanglement), vs T and L
- [ ] Z2-invariant classifier by construction (symmetrized output f(s) + f(-s), or invariant inputs) instead of augmentation
- [ ] Classifier: mean output vs T for several L, crossing at 0.5 as an estimate of T_c and its scaling with L; what did the network learn (first-layer weights ~ |m|?)
- [ ] Long-lived excitations: measure z of the wrapped strip with more L and more runs; Allen-Cahn exponent at several T; analogous experiments (strings, Wilson loops) in the 3D Z2 gauge theory (1-form symmetry)
- [ ] Precise Metropolis z at T_c: much longer series (expected z 2.17, measured 1.4-1.5 with 15000 sweeps)

## Decisions and things tried
- Who writes the code: until 2026-11-19 Alessio wrote the physics and Claude the surroundings; from 2026-11-20 (Alessio's choice) Claude writes everything, Alessio checks, studies and asks questions.
- Layout: an installable `src/` package was tried at the start and dropped on 2026-11-12 (simpler with few files in the root). On 2026-12-10 the repo moved to `src/ tests/ notebooks/` (not installable, run as `python -m src.<module>`), to match the other showcase repos and because the root had grown to ~40 files.
- Python 3.12 instead of the system 3.14, for library compatibility. CPU only: the MX150 GPU (2 GB) is too small.
- Known bug (Alessio, 2026-11-12): in some simulations the initial state was initialised wrongly. Before thermalization, recheck the initialisation (hot = random spins, cold = all aligned) and redo the affected simulations.
- Analysis and plots of `03_observables_vs_T_L.ipynb` (blocks/jackknife, Onsager curves) are Claude's tooling; the physics stays Alessio's. The analysis uses the cold start: for L = 64, T = 1.0 and 1.5 the hot start stays in a striped state (metastability on the torus, not a bug). Sparse T grid near T_c (2.2, 2.27, 2.35): add points for the peaks.

## Log
- 2026-12-22: 🤖 CLAUDE.md: Alessio writes or explains the physics parts, Claude the rest
- 2026-12-22: CLAUDE.md follows the global Git flow (branch, PR, squash-merge); direct work on main removed.
- 2026-12-10: quality pass: `src/ tests/ notebooks/` layout, `ising.py` rewritten with explanations (identical trajectories), docstrings with the intuition, README rewritten, roadmap and CLAUDE.md translated to English, explain-back questions; 50 tests pass
- 2026-11-22: 3D O(2) φ⁴ completed: `phi4.py` (action, local ΔS, Metropolis, overrelaxation, O(2) embedding Wolff, observables incl. helicity modulus and vortex density; numba) + `test_phi4.py` (11 tests: exact Gaussian λ=0, XY λ=∞ vs I1/I0, Wolff = Metropolis, helicity vs finite differences); notebook 11 moved from `later/` and executed: Binder and L·Υ cross within ~0.007 of β_c = 0.4541655 (L = 4-12), U* ≈ 0.38-0.39; scan λ = 1 vs ∞ (χ, Υ, vortices). The O(2)-invariant classifier remains.
- 2026-11-21: project closed for the application (notebooks 01-10 and 12). New `12_three_paradigms_numpy.ipynb` (supervised: raw spins 50%, (|m|, e) 90%; unsupervised: PC1 = m, 3 clusters; RL: Q-learning on a 5x5 grid, 24/24 shortest paths) + `gridworld_step` and test; notebook 10 re-executed without errors; φ⁴ (`phi4.py`, notebook 11) moved to `later/`; README with figures. Repo still private.
- 2026-11-20: notebook 10 (ML from scratch in numpy) implemented and executed: `numpy_ml.py` + `test_numpy_ml.py` (gradient check, PCA, k-means, RBM, 3x3 Ising environment, Q-learning vs BFS). Energy per site alone (91%) beats the MLP on raw spins (89%). A pure -ΔE reward does not distinguish paths (it telescopes): a per-step cost is needed.
- 2026-11-20: 1-form symmetry in notebook 08: `center_transform` and `polyakov_loop` in `gauge.py`, tests (action and contractible loops unchanged, P → −P, a gauge transformation cannot do it); ⟨|P|⟩ ~ 1/L in the confined phase and → 1 in the deconfined one, two degenerate vacua P = ±1 at β = 1. Distinction clarified: gauge invariance = redundancy, 1-form symmetry = physical symmetry.
- 2026-11-20: `gauge.py` (Metropolis on the links, Wilson loops, gauge transformation) + `test_gauge.py` (5 tests: local ΔS = global, exact invariance, tanh β) + notebook 08 executed (L=8): plaquette at β_c 0.949 (cold) / 0.955 (hot) vs 0.9486 from the duality with 3D Ising, agreement within ~0.5% at L=8; β=0.4 area law with σ ≈ 0.9 ± 0.1 (strong coupling 0.97); β=1 perimeter law. To do: CNN vs gauge-invariant network ablation, Creutz ratios, more L.
- 2026-11-20: Alessio's physics questions summarised in `docs/2026-11-20-physics-questions.md` (originally in Italian, translated on 2026-12-10) (with two corrections: Metropolis dynamics = model A, so notebook 05 is physical; Dirichlet on a box = S^d, Alessio was right). Structure of stage 2b: `numpy_ml.py` + notebook 10 (supervised, unsupervised + generative, RL), `phi4.py` + notebook 11 (3D O(2) φ⁴, "XY" = φ⁴ in this repo).
- 2026-11-20: from today Claude writes everything (Alessio's choice), CLAUDE.md updated. Notebook 09 + `analysis.reweight` + `test_analysis.py` (exact on 4x4): reweighting from the Wolff series at T = 2.27; χ_max ∝ L^1.72, Binder crossings 2.265-2.270, T_c from the 1/L fit of the χ peaks 2.264; window 1/√N, at L = 64 it already fails at ΔT = ±0.07.
- 2026-11-19: `08_gauge_z2_3d.ipynb` (Claude's skeleton: thermalization, plaquette vs beta, gauge invariance test, Wilson loops area/perimeter; ML ablation to do). Waits for Alessio's `gauge.py` (function contract in the first cell).
- 2026-11-15: restructured in the style of Iqbal/Zhdanov: `models.py` (nn.Module classes, baseline vs invariant by a flag), `training.py` (shared fit), `train_classifier.py` (argparse, reproduces the figures), `test_models.py` (Z2 and translation invariance, 9 tests); notebooks 04 and 06 import the shared code; README with file | purpose tables.
- 2026-11-14: notebook 07: PCA (PC1 = m), 2D autoencoder, k-means + silhouette: 3 clusters (+m0, -m0, disordered) = 2 phases modulo Z2. Do not standardise PC2 (noise).
- 2026-11-14: `dataset.py` with train/val/test (60/20/20 in time); notebook 04 updated (val for the curves, test once); notebook 06: free networks ~91% and overfitting, |m| by hand 94%, translation + Z2 invariant network with 13 parameters 94%; no grokking with weight decay; noise (batch, dropout) does not help.
- 2026-11-13: classifier for L = 8, 16, 32, 64: test accuracy 82%, 88%, 91%, 96%; crossing at 0.5 at T = 2.26-2.30; learning curves (train/test loss, accuracy per epoch): overfitting after ~3-5 epochs.
- 2026-11-13: notebook 04 fixed (L, names X_train/X_test, batch 64, shuffling) and made Z2-invariant (sigmoid((f(s)+f(-s))/2)); L=32: test accuracy 92%, output 0.5 at T ≈ 2.27 (`figures/classifier_output.png`).
- 2026-11-13: `dataset.py` for the classifier (split in time, Z2 augmentation); notebook 05 on long-lived excitations (Kawasaki written by Claude in the notebook, on request) with figures `domain_lifetime`, `stripe_vs_square`, `conserved_diffusion`.
- 2026-11-13: Wolff (Alessio) + test; `analysis.py` (tau_int), `critical_slowing_down.py` and figure: Wolff z ≈ 0.2-0.3, Metropolis z ≈ 1.4-1.5 (underestimated: 15000 sweeps with tau ≈ 280 at L=64 are too few; literature 2.17).
- 2026-11-13: project reorganised and translated to English: `simulate.py`, `make_gifs.py`, numbered notebooks `01_`..`03_` (merged `esplora` and the two `visualizza`), data renamed `ising_*.npz`, README in English; deleted `data/vecchi_*`.
- 2026-11-13: `03_observables_vs_T_L.ipynb` (executed) + `figures/`: e, |m|, c, χ vs T for L=8..64 with jackknife bars, Onsager curves, choice of CUT from the hot/cold curves.
- 2026-11-12: flattened structure (no `src/`, `tests/`, `script/`, `notebooks/`): all files in the root.
- 2026-11-12: noted the initial-state bug (to recheck before thermalization).
- 2026-11-10: setup; `energy`, `energy_density`, tests with assert; visualisation of spins and link energies in the notebook.
