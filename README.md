# lattice-ml-symmetries

Monte Carlo simulations of lattice models (2D Ising, then 3D Z₂ gauge theory) and machine learning to recognise phases and symmetries, including generalized (1-form) symmetries.

**How this was written.** The code was written mainly by Claude (Anthropic's AI coding assistant) under my supervision: I chose the questions, directed and reviewed every part, and studied the code and results so that I can explain them.

The 1-form symmetry is probed directly: the centre transformation (flip every link crossing a plane) is implemented and tested, and its order parameter, the Polyakov loop, is measured across the confinement transition (notebook 08, section 5). Machine learning on the gauge configurations is not part of this project; see "After the application".

![Equilibrium observables of the 2D Ising model vs temperature, with Onsager's exact solution](figures/observables_vs_T.png)

## Status

- **2D Ising model**, Metropolis (numba-compiled, ~0.7 ms per sweep at L = 64): energy, magnetization, specific heat and susceptibility vs T for L = 8…64, with autocorrelation-aware block-jackknife error bars, checked against Onsager's exact solution.
- **Wolff cluster algorithm**: at T_c the autocorrelation time grows as L^z with z ≈ 0.2–0.3, against z ≈ 1.4–1.5 for Metropolis ([figure](figures/critical_slowing_down.png)).
- **Long-lived excitations** (notebook 05): a local fluctuation relaxes in ~3 sweeps; a domain of the other vacuum lives ∝ its area; a domain wall wrapping the torus lives far longer (~L^4); with conserved (Kawasaki) dynamics a magnetization wave decays as τ ∝ 1/k² (hydrodynamic diffusion).
- **Phase classifier** (notebook 04): a Z2-invariant network trained on raw configurations reaches 82–96% test accuracy for L = 8–64 and locates T_c within 1–2%.
- **Model size and symmetry** (notebook 06): unconstrained networks (1k–260k parameters) plateau at ~91% and overfit; weight decay, longer training, batch size and dropout do not help. A 13-parameter network with translation and Z2 invariance built in reaches 94%, as the hand-built |m| classifier.
- **Unsupervised** (notebook 07): PCA finds the magnetization (PC1 ∝ m, correlation 1.00); clustering the PCA or autoencoder embedding (k-means + silhouette) finds 3 clusters, +m₀, −m₀ and disordered: 3 states, i.e. 2 phases once the Z2 symmetry identifies the two ordered ones.
- **Histogram reweighting** (notebook 09): from one Wolff run per L at T = 2.27, continuous c(T), χ(T) and Binder cumulant; χ_max ∝ L^1.72 (exact 7/4), Binder crossings at T = 2.265, 2.268, 2.270 (Onsager 2.2692); the usable window shrinks as 1/√N and fails visibly at L = 64, ΔT = ±0.07.
- **3D Z₂ gauge theory** (notebook 08): Metropolis on the links; the plaquette at β_c = 0.761 agrees with the exact duality with the 3D Ising model within ~0.5% at L = 8 (cold start 0.949, hot 0.955, duality 0.9486; naive errors); Wilson loops follow the area law at β = 0.4 (string tension ≈ 0.9 ± 0.1, strong coupling 0.97) and the perimeter law at β = 1; gauge invariance tested exactly.
- **1-form (centre) symmetry** (notebook 08, section 5): flipping the links that cross a plane leaves the action and every contractible Wilson loop unchanged but flips the Polyakov loop P, which no gauge transformation can do. ⟨|P|⟩ is ~1/L in the confined phase and → 1 in the deconfined phase: the symmetry is spontaneously broken at β > β_c, like s → −s in the Ising model with lines instead of points.
- **Machine learning from scratch** (notebook 10, numpy only, hand-written gradients checked against finite differences): logistic regression, MLP with backprop, PCA, k-means, a restricted Boltzmann machine and tabular Q-learning, all on the Ising data. A linear model on raw spins is at chance (50%) and works on Z2-even inputs (energy per site alone: 91%).
- **The three paradigms in one page** (notebook 12): supervised phase classifier, unsupervised PCA + k-means (PC1 = magnetization), reinforcement learning on a small grid.

![Supervised: same model on raw spins vs Z2-even features](figures/three_paradigms_supervised.png)
![Unsupervised: PCA and k-means on the configurations](figures/three_paradigms_unsupervised.png)
![Reinforcement: tabular Q-learning on a 5x5 grid](figures/three_paradigms_rl.png)

## After the application

Scoped out on purpose (plan and status in [`ROADMAP.md`](ROADMAP.md), written in Italian): Z₂ gauge theory with a CNN vs gauge-invariant network ablation, compact U(1), a network that learns a conserved charge.

## Files

**Library** (imported by everything else)

| file | purpose |
|------|---------|
| `ising.py` | physics: energy, Metropolis, Wolff, magnetization (numba) |
| `numpy_ml.py` | machine learning from scratch (numpy): gradients, logistic regression, MLP, PCA, k-means, RBM, Q-learning, grid world |
| `gauge.py` | 3D Z₂ lattice gauge theory: links, Metropolis, plaquette, Wilson and Polyakov loops, gauge and centre (1-form) transformations |
| `analysis.py` | integrated autocorrelation time; histogram reweighting with jackknife errors |
| `dataset.py` | spin configurations + phase labels as PyTorch tensors: train/val/test split in time, Z2-augmented |
| `models.py` | classifiers with symmetries built in: `Z2Invariant`, `TranslationInvariant`, `make_classifier` (baseline vs invariant by a flag) |
| `training.py` | training loop shared by notebooks and scripts (AdamW, BCE, validation every epoch) |
| `plotting.py` | plots and animations |

**Scripts** (reproduce data and figures from the command line)

| file | purpose |
|------|---------|
| `simulate.py` | Metropolis on the (L, T, initial state) grid, saves `data/*.npz` |
| `critical_slowing_down.py` | τ_int vs L at T_c, Metropolis vs Wolff |
| `train_classifier.py` | supervised classifier for several L: learning curves and output vs T |
| `make_gifs.py` | GIFs of the time evolution (spins + link energies) |

**Tests**: `test_ising.py` (exact energies, local vs global ΔE, Wolff limits and equilibrium), `test_models.py` (invariance of the classifiers under s → −s and translations), `test_analysis.py` (reweighting checked exactly on all 2¹⁶ states of a 4×4 lattice), `test_gauge.py` (local vs global ΔS, exact gauge invariance, strong coupling, 1-form symmetry), `test_numpy_ml.py` (hand-written gradients vs finite differences, planted structure for PCA and k-means, Q-learning vs shortest path).

`phi4.py` is the 3D O(2) φ⁴ theory (action, local ΔS, Metropolis + overrelaxation + Wolff cluster updates, observables) with `test_phi4.py`; notebook 11 checks it against the XY model (Binder and helicity-modulus crossings at β_c = 0.4541655).

**Notebooks** (exploration and explanations, in reading order)

| file | purpose |
|------|---------|
| `01_energy_and_metropolis.ipynb` | energy of known configurations, first Metropolis snapshots |
| `02_time_series.ipynb` | e, m, c, χ vs time (thermalization, domains, critical slowing down) |
| `03_observables_vs_T_L.ipynb` | equilibrium analysis: thermalization cut, τ_int, jackknife, Onsager |
| `04_classification.ipynb` | supervised phase classifier |
| `05_long_lived_excitations.ipynb` | which perturbations live long: local, domains, wrapping walls, conserved charge |
| `06_model_size.ipynb` | network size, one-neuron \|m\| solution, weight decay, noise, translation invariance |
| `07_unsupervised.ipynb` | PCA, autoencoder, clustering: how many states and phases |
| `08_gauge_z2_3d.ipynb` | Z₂ gauge theory in 3D: plaquette vs β, duality check, gauge invariance, Wilson loops (area vs perimeter law) |
| `09_reweighting.ipynb` | histogram reweighting: Z and continuous c(T), χ(T), Binder cumulant from one run; finite-size scaling |
| `10_ml_from_scratch_numpy.ipynb` | ML in numpy: logistic regression, MLP, PCA, k-means, RBM, Q-learning, with gradient checks |
| `11_phi4_o2_3d.ipynb` | φ⁴ O(2) in 3D: Binder / helicity crossings vs the XY critical point, λ = 1 vs λ = ∞ (radial mode, vortex density) |
| `12_three_paradigms_numpy.ipynb` | supervised, unsupervised and reinforcement learning in one short notebook |

`figures/` holds the figures, `data/` the simulation output (not in git, regenerate with `simulate.py`).

## How to run

Requires [uv](https://docs.astral.sh/uv/). From the repo folder:

```bash
uv sync                      # creates .venv with the exact versions in uv.lock (Python 3.12)
uv run pytest -v             # tests
uv run python simulate.py    # all simulations (~30 min, ~450 MB in data/)
uv run python make_gifs.py   # optional: GIFs of the time evolution
uv run python critical_slowing_down.py   # figures/critical_slowing_down.png
uv run python train_classifier.py        # figures/classifier_*.png (see --help)
```

Then open the notebooks with the `.venv` kernel and run them in order. Scripts and notebooks must be run from the repo folder so that they find `data/`.

Data format: `data/ising_L{L}_J{J}_T{T}_{state}.npz` with `spins` (configurations every 20 sweeps, int8), `t` (their sweep index), `e` and `m` (energy per site and magnetization at every sweep). Initial states: `min_E_state` (all +1), `random_state`, `finite_area_domain_wall_state` (a square of −1 in a sea of +1).

## Stack

numpy, numba (JIT for the Monte Carlo loops), matplotlib, PyTorch (CPU); pytest and ruff for development. Flat layout, no package: `pyproject.toml` sets `package = false` and `pythonpath = ["."]` for pytest.
