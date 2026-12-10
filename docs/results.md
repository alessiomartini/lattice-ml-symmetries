# Results in detail

Back to the [README](../README.md).

- **2D Ising model**, Metropolis (numba-compiled, ~0.7 ms per sweep at L = 64): energy, magnetization, specific heat and susceptibility vs T for L = 8…64, with autocorrelation-aware block-jackknife error bars, checked against Onsager's exact solution.
- **Wolff cluster algorithm**: at T_c the autocorrelation time grows as L^z with z ≈ 0.2–0.3, against z ≈ 1.4–1.5 for Metropolis ([figure](../figures/critical_slowing_down.png)). The Metropolis value is underestimated: 15000 sweeps with τ ≈ 280 at L = 64 are too few (literature 2.17).
- **Long-lived excitations** (notebook 05): a local fluctuation relaxes in ~3 sweeps; a domain of the other vacuum lives ∝ its area; a domain wall wrapping the torus lives far longer (~L^4); with conserved (Kawasaki) dynamics a magnetization wave decays as τ ∝ 1/k² (hydrodynamic diffusion).
- **Phase classifier** (notebook 04): a Z2-invariant network trained on raw configurations reaches 82–96% test accuracy for L = 8–64 and locates T_c within 1–2%.
- **Model size and symmetry** (notebook 06): unconstrained networks (1k–260k parameters) plateau at ~91% and overfit; weight decay, longer training, batch size and dropout do not help. A 13-parameter network with translation and Z2 invariance built in reaches 94%, as the hand-built |m| classifier.
- **Unsupervised** (notebook 07): PCA finds the magnetization (PC1 ∝ m, correlation 1.00); clustering the PCA or autoencoder embedding (k-means + silhouette) finds 3 clusters, +m₀, −m₀ and disordered: 3 states, i.e. 2 phases once the Z2 symmetry identifies the two ordered ones.
- **Histogram reweighting** (notebook 09): from one Wolff run per L at T = 2.27, continuous c(T), χ(T) and Binder cumulant; χ_max ∝ L^1.72 (exact 7/4), Binder crossings at T = 2.265, 2.268, 2.270 (Onsager 2.2692); the usable window shrinks as 1/√N and fails visibly at L = 64, ΔT = ±0.07.
- **3D Z₂ gauge theory** (notebook 08): Metropolis on the links; the plaquette at β_c = 0.761 agrees with the exact duality with the 3D Ising model within ~0.5% at L = 8 (cold start 0.949, hot 0.955, duality 0.9486; naive errors); Wilson loops follow the area law at β = 0.4 (string tension ≈ 0.9 ± 0.1, strong coupling 0.97) and the perimeter law at β = 1; gauge invariance tested exactly.
- **1-form (centre) symmetry** (notebook 08, section 5): flipping the links that cross a plane leaves the action and every contractible Wilson loop unchanged but flips the Polyakov loop P, which no gauge transformation can do. ⟨|P|⟩ is ~1/L in the confined phase and → 1 in the deconfined phase: the symmetry is spontaneously broken at β > β_c, like s → −s in the Ising model with lines instead of points. Machine learning on the gauge configurations is not part of this project.
- **Machine learning from scratch** (notebook 10, numpy only, hand-written gradients checked against finite differences): logistic regression, MLP with backprop, PCA, k-means, a restricted Boltzmann machine and tabular Q-learning, all on the Ising data. A linear model on raw spins is at chance (50%) and works on Z2-even inputs (energy per site alone: 91%).
- **The three paradigms in one page** (notebook 12): supervised phase classifier, unsupervised PCA + k-means (PC1 = magnetization), reinforcement learning on a small grid.
- **3D O(2) φ⁴** (notebook 11): `phi4.py` checked against the XY model (Binder and helicity-modulus crossings at β_c = 0.4541655), λ = 1 vs λ = ∞ (radial mode, vortex density).

![Supervised: same model on raw spins vs Z2-even features](../figures/three_paradigms_supervised.png)
![Unsupervised: PCA and k-means on the configurations](../figures/three_paradigms_unsupervised.png)
![Reinforcement: tabular Q-learning on a 5x5 grid](../figures/three_paradigms_rl.png)

## Stack

numpy, numba (JIT for the Monte Carlo loops), matplotlib, PyTorch (CPU); pytest and ruff for development.
Code in `src/` (not an installable package: `pyproject.toml` sets `package = false`; run as `python -m src.<module>`,
pytest finds `src` through `pythonpath = ["."]`). `figures/` holds the figures, `data/` the simulation output
(not in git, regenerate with `python -m src.simulate`).
