# lattice-ml-symmetries

Can a neural network find the phases of a lattice model, and what does building its symmetries in buy?
And how do you see a *generalized* (1-form) symmetry on the lattice?

> **Short answer.** Yes: a small network trained on raw 2D Ising configurations locates T_c within 1-2%,
> and PCA finds the magnetization with no labels at all. Symmetry matters more than size: a
> **13-parameter** network with translation and Z2 invariance built in (94%) beats unconstrained networks
> of up to 260k parameters (~91%, overfitting). In the 3D Z₂ gauge theory, the 1-form symmetry is probed
> directly: flipping the links across a plane flips the Polyakov loop, whose expectation value is ~0 when
> confined and → 1 when deconfined (the symmetry breaks spontaneously, like s → −s in Ising).

**How this was written.** The code was written mainly by Claude (Anthropic's AI coding assistant) under my supervision: I chose the questions, directed and reviewed every part, and studied the code and results so that I can explain them.

![Equilibrium observables of the 2D Ising model vs temperature, with Onsager's exact solution](figures/observables_vs_T.png)

## Intuition

**Phases are about symmetry.** In the Ising model every aligned neighbour pair lowers the energy. Below
T_c ≈ 2.269 the spins pick one of two equivalent directions (the Z2 symmetry s → −s is spontaneously
broken, |m| ≈ 1); above it, thermal noise wins and m ≈ 0. A classifier therefore only needs one feature,
|m|. A network that must *discover* that the answer is unchanged by flipping all spins or shifting the
lattice wastes data on it; a network that has these symmetries built in only has to learn the rest.

**Symmetries can act on lines, not points.** In a Z₂ gauge theory the variables live on links. A gauge
transformation (one sign per site) is a redundancy and can never break. But flipping *every link that
crosses a plane* is a genuine symmetry: it leaves the action and every contractible loop unchanged and
only flips loops that wind around the torus (Polyakov loops). Their expectation value is the order
parameter of this 1-form symmetry, exactly as m is for the Ising Z2.

## Method

- **Monte Carlo**: Metropolis (numba-compiled, ~0.7 ms per sweep at L = 64) and the Wolff cluster
  algorithm for the 2D Ising model; Metropolis on links for the 3D Z₂ gauge theory; Metropolis +
  overrelaxation + Wolff for 3D O(2) φ⁴.
- **Error bars that respect correlations**: integrated autocorrelation time and block jackknife; histogram
  reweighting to get continuous curves from one run.
- **Checks against exact results**: Onsager's solution (2D Ising), the duality with 3D Ising (gauge
  plaquette), the XY critical point (φ⁴), exact enumeration of all 2¹⁶ states (reweighting).
- **Machine learning**: supervised classifiers with and without built-in symmetries (PyTorch), PCA,
  autoencoder and clustering, and the same methods from scratch in numpy with hand-written gradients.

## Results

| question | result | notebook |
|---|---|---|
| Does the simulation reproduce Onsager? | c, χ, e, \|m\| vs T for L = 8…64 agree with the exact solution | 03 |
| How slow is Metropolis at T_c? | τ ∝ L^z: z ≈ 1.4-1.5 for Metropolis (underestimated, literature 2.17), z ≈ 0.2-0.3 for Wolff | [figure](figures/critical_slowing_down.png) |
| Which perturbations live long? | local fluctuation ~3 sweeps; domain ∝ its area; wrapping domain wall ~L^4; conserved (Kawasaki) wave τ ∝ 1/k² | 05 |
| Supervised phase classifier | 82-96% test accuracy for L = 8-64, T_c located within 1-2% | 04 |
| Size vs symmetry | free networks (1k-260k parameters) plateau at ~91% and overfit; 13-parameter invariant network 94% | 06 |
| Unsupervised | PC1 ∝ m (correlation 1.00); k-means finds 3 clusters (+m₀, −m₀, disordered) = 2 phases modulo Z2 | 07 |
| Reweighting | χ_max ∝ L^1.72 (exact 7/4); Binder crossings at T = 2.265-2.270 (Onsager 2.2692) | 09 |
| 3D Z₂ gauge | plaquette at β_c within ~0.5% of the duality value; area law at β = 0.4 (σ ≈ 0.9 ± 0.1), perimeter law at β = 1 | 08 |
| 1-form symmetry | ⟨\|P\|⟩ ~ 1/L confined, → 1 deconfined: spontaneously broken for β > β_c | 08 §5 |
| ML from scratch | linear model on raw spins at chance (50%); energy per site alone 91% | 10, 12 |
| 3D O(2) φ⁴ | Binder and helicity-modulus crossings within ~0.007 of the XY β_c = 0.4541655 | 11 |

![Supervised: same model on raw spins vs Z2-even features](figures/three_paradigms_supervised.png)

More detail on each result: [`docs/results.md`](docs/results.md).

## Files

| file | what it does |
|---|---|
| `src/ising.py` | 2D Ising: energy, local ΔE, Metropolis, Wolff, magnetization (numba) |
| `src/gauge.py` | 3D Z₂ gauge theory: links, Metropolis, plaquette, Wilson and Polyakov loops, gauge and centre (1-form) transformations |
| `src/phi4.py` | 3D O(2) φ⁴: action, local ΔS, Metropolis + overrelaxation + Wolff, observables |
| `src/analysis.py` | Integrated autocorrelation time; histogram reweighting with jackknife errors |
| `src/dataset.py`, `src/models.py`, `src/training.py` | Labelled configurations (split in time), classifiers with symmetries built in, training loop |
| `src/numpy_ml.py` | ML from scratch: logistic regression, MLP, PCA, k-means, RBM, Q-learning |
| `src/plotting.py` | Plots and animations |
| `src/simulate.py`, `src/critical_slowing_down.py`, `src/train_classifier.py`, `src/make_gifs.py` | Scripts that regenerate the data and figures |
| `tests/` | Exact energies, local vs global ΔE, Wolff limits, symmetry invariance of the classifiers, exact reweighting on 4×4, gauge invariance and 1-form symmetry, gradient checks, φ⁴ limits |
| `notebooks/01-12` | The explanations, in reading order |

Notebooks: 01 energy and Metropolis, 02 time series, 03 observables vs T and L, 04 classification,
05 long-lived excitations, 06 model size, 07 unsupervised, 08 Z₂ gauge 3D, 09 reweighting,
10 ML from scratch, 11 φ⁴ O(2) 3D, 12 the three ML paradigms on one page.

## How to run

Requires [uv](https://docs.astral.sh/uv/). From the repo folder:

```bash
uv sync                                        # .venv with the exact versions in uv.lock (Python 3.12)
uv run pytest -v                               # tests
uv run python -m src.simulate                  # all simulations (~30 min, ~450 MB in data/)
uv run python -m src.critical_slowing_down     # figures/critical_slowing_down.png
uv run python -m src.train_classifier          # figures/classifier_*.png (see --help)
uv run python -m src.make_gifs                 # optional: GIFs of the time evolution
```

Then open the notebooks with the `.venv` kernel and run them in order. Data format:
`data/ising_L{L}_J{J}_T{T}_{state}.npz` with `spins` (every 20 sweeps, int8), `t`, and `e`, `m` at every sweep;
initial states `min_E_state` (all +1), `random_state`, `finite_area_domain_wall_state`.

Out of scope on purpose (see [`ROADMAP.md`](ROADMAP.md)): CNN vs gauge-invariant network on the gauge
configurations, compact U(1), a network that learns a conserved charge.
