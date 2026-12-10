# Physics questions, 2026-11-20

Summary of the discussion between Alessio and Claude before stage 2 (ML-from-scratch notebook, 3D O(2) φ⁴).
Physics only. The references at the end are checked on arXiv; where something is not verified, it says so.

**Convention**: in this repo "XY model" means the O(2) φ⁴ theory (complex field φ with potential m²|φ|² + λ|φ|⁴).
The lattice XY model with |φ| = 1 is its λ → ∞ limit.

## 1. Equilibrium and out of equilibrium
- Theories also describe out-of-equilibrium situations; "at equilibrium" is the **tool**: the Euclidean path integral (or the Boltzmann weight) only computes averages in a stationary state: the vacuum at T = 0, the Gibbs state ρ = e^(−βH)/Z at T > 0.
- Out of equilibrium (quench, an initial state that is not the vacuum, thermalization) needs **real time**: the Schwinger-Keldysh formalism (a closed contour forward and backward in time).
- Finite-temperature QFT: static quantities come from the Euclidean path integral on S¹_β × R^d; real-time correlators from Keldysh (with an imaginary leg of length β) or from the analytic continuation of the Matsubara frequencies. Hydrodynamics is the effective theory of real-time dynamics at long distances near equilibrium.
- **Dimensional reduction**: at T > 0 the Matsubara modes n ≠ 0 have a gap ~2πT; at distances ≫ β only the n = 0 mode remains, i.e. a classical model in d dimensions. This is why finite-T transitions of a QFT in d+1 dimensions fall into classical d-dimensional universality classes (quantum XY in 2+1 at finite T → classical 2D XY, BKT).
- For a classical statistical system the model is **only a probability measure** (Gibbs); dynamics is added separately. A relaxational stochastic dynamics is a legitimate physical choice (a system coupled to a heat bath): single-spin Metropolis is a discretisation of Glauber dynamics (Hohenberg-Halperin **model A**, non-conserved order parameter), Kawasaki is **model B** (conserved).

### Correction (Alessio's question: then measuring the lifetime of the domain wall made no sense?)
It did make sense. "Monte Carlo time is fictitious" was badly put:
- notebook 05 measures a real stochastic dynamics (model A with Metropolis, model B with Kawasaki), that of a magnet coupled to a bath, not the real-time evolution of a QFT;
- the universal content is the **exponents and scaling laws** (z, domain growth, lifetime ∝ area or ∝ L^4), not the absolute times in sweeps, which depend on the algorithm;
- it would be wrong to read the "time" of Wolff as physical dynamics: it is only an algorithm to sample equilibrium;
- there is also an equilibrium reading: with the lattice read as a Euclidean path integral, tunnelling between the two vacua is the level splitting of the transfer matrix, ~e^(−σL) (σ = wall tension).

## 2. Why periodic boundary conditions
- They are not compulsory. They create no edges: they keep translation invariance (momentum stays a good quantum number) and give finite-size corrections ~e^(−L/ξ) away from the critical point.
- Free or Dirichlet conditions add surface terms ~1/L and, at the critical point, their own boundary physics (CFT with a boundary).
- Periodicity in **imaginary time** is imposed by the trace in Z (bosons periodic, fermions antiperiodic); in space it is a choice. A periodic real time would mean closed timelike curves.
- A fully periodic L³ lattice, read as a QFT, is the theory on a spatial L × L torus at temperature 1/L.

### Correction (compactification: Alessio was right)
- Topologically: compactifying R to a point gives S¹, and requiring the field to vanish at the point at infinity is equivalent to working on (0,1) with the field zero at the edges. In d dimensions [0,1]^d with the whole boundary identified to a point is S^d. Dirichlet on a box = fields on S^d fixed at a point. I had written the opposite, wrongly.
- The difference from the torus is **geometric**, not topological: on the lattice that "point" is the whole boundary, ~L^(d−1) sites; the geometry is flat with corners, not a round sphere, and translation invariance is lost. Hence the ~1/L corrections against the ~e^(−L/ξ) of the torus. Both converge to R^d, the torus faster.
- The natural space of a CFT is S^(d−1) × R (radial quantisation: energies on the cylinder = operator dimensions), but on a round sphere there is no regular lattice that can be refined.

### Fuzzy sphere
Zhu, Han, Huffman, Hofmann, He, [arXiv:2210.13482](https://arxiv.org/abs/2210.13482) (PRX 13, 021009, 2023):
- fermions in the lowest Landau level on a sphere with a magnetic monopole at its centre: N = 2s+1 orbitals, the sphere is "fuzzy" (non-commuting coordinates) and the cutoff is N, not a lattice spacing;
- the SO(3) rotation symmetry is **exact** at every N (a lattice would break it);
- with a density-density interaction and a transverse field the model has a transition in the 3D Ising class; diagonalising the Hamiltonian (2+1 dimensions, S² × time) at small N (up to ~16) the spectrum E_n − E_0 ∝ Δ_n gives the operator dimensions, i.e. the state-operator correspondence seen directly;
- they find 13 even and 2 odd primaries not known before. Follow-ups: OPE coefficients ([2303.08844](https://arxiv.org/abs/2303.08844)), four-point correlators ([2306.04681](https://arxiv.org/abs/2306.04681)), O(N) Wilson-Fisher on a bilayer ([2312.04047](https://arxiv.org/abs/2312.04047)).

## 3. RG flow at T = 0
One varies the scale at which one looks, not the temperature:
1. correlators G(r) with a ≪ r ≪ L: small r = UV, large r = IR; an effective coupling g(μ = 1/r) defined by an observable gives the flow;
2. step scaling: the size L as the scale, μ = 1/L, compare L and 2L (Lüscher);
3. Monte Carlo RG: block spins on the configurations (Swendsen).

## 4. Continuum theory away from the critical point
- "Close to the critical point" holds in lattice units. Any physical mass m is obtained with a → 0 at fixed m, i.e. ξ/a = 1/(ma) → ∞, approaching T_c along a line of constant physics, (T − T_c) ∝ (ma)^(1/ν).
- The continuum obtained is "UV fixed point + relevant deformations with finite coefficients".
- O(2) φ⁴ in 3D in the continuum is super-renormalisable (λ has mass dimension): **free** UV fixed point, flow to Wilson-Fisher in the IR. The lattice XY (λ = ∞) gives only Wilson-Fisher + the thermal deformation; for the whole free → WF flow one simulates lattice φ⁴ with small λ. The radial mode |φ| exists in φ⁴ and is frozen in XY: this is why the project uses φ⁴.

## 5. The radius of the Euclidean circle
- β is a scale: at distances ≪ β the system does not feel the circle, at distances ≫ β it reduces dimension; finite size is a legitimate RG tool.
- The theory on S¹_β is the thermal state at T = 1/β if that circle is read as time; the same object can be read as a T = 0 theory on a **spatial** circle of length β. Two readings of the same object.
- Thermal and quantum fluctuations are not independent: the path integral has a single kind of fluctuation. "Thermal" = the n = 0 mode, "quantum" = the n ≠ 0 modes, which acquire a gap as T rises.
- In the classical 3D XY model the "T" of the model is a coupling, not this β.

## 6. The scale at which the 1-form symmetry breaks
- In the broken phase (m² < 0) the compact boson θ has the U(1) 0-form (shift) symmetry and the U(1) 1-form winding symmetry, ∮ dθ/2π; the charged objects are the worldlines of vortices.
- It is **emergent**: vortices are dynamical particles with a core where |φ| → 0, of size ~1/m_H (m_H = mass of the radial mode). Where there are vortices dθ is not closed: the symmetry is explicitly broken, like Maxwell's electric 1-form symmetry by dynamical charges.
- The scale: where it becomes favourable to create vortex-antivortex pairs that screen. In the dual language (abelian Higgs in the Coulomb phase) it is the string breaking of the Wilson loop of the dual photon: the logarithmic potential gives way when the energy exceeds ~2 M_vortex. It is set by m_H and the vortex mass.
- Alessio's conjecture (the symmetry is not destroyed but absorbed into a larger structure) has, as far as I know, no answer in the literature: it is a research question (copied into the research-ideas diary of the application).

## 7. What the two limits, L → ∞ and a → 0, give
- The lattice does not say things only near the critical point (point 4); the correspondence is quantitative, with error bars.
- Only L → ∞ (fixed a): the lattice model in infinite volume, a theory with a cutoff; it coincides with the continuum only if ξ ≫ a.
- Only a → 0 (fixed physical L): the continuum QFT on a torus of side L. Useful: for a CFT the spectra on the torus and on the sphere give the operator dimensions. It is not an expansion around the critical point.
- Both: usually first a → 0 at fixed L/ξ, then L → ∞. Lattice corrections ~a^ω (ω ≈ 0.79 for 3D XY, to be rechecked), finite-size corrections ~e^(−L/ξ) away from the critical point and powers at the critical point; one extrapolates with finite-size-scaling fits.

## 8. Gauging on the computer
- Gauging the U(1) 0-form symmetry: link variables A_xμ, action −J cos(θ_x − θ_{x+μ} − A_xμ) − β_g Σ_p cos F_p (lattice abelian Higgs). β_g ~ 1/e² is a continuous knob: β_g = ∞ freezes the gauge field (XY without gauging), finite β_g is the gauged theory.
- Gauging = summing over background fields: with A fixed (boundary twist, inserted flux) one measures Z[A]; the helicity modulus is the response to a twist. Making A dynamical is gauging. Both sides can be computed.
- Exact 1-form symmetry: in the Villain formulation the vortices are integers on the plaquettes; they can be forbidden (exact symmetry) or weighted with a tunable fugacity. Modified Villain formulation: Gorantla, Lam, Seiberg, Shao, [arXiv:2103.01257](https://arxiv.org/abs/2103.01257).
- Gauging acts on the **theory** (the ensemble), not on a configuration: one inserts the charged object (vortex line / 't Hooft loop, frustrated plaquettes) and compares its expectation value in the two ensembles.

## References (checked on arXiv on 2026-11-20)
- Hofman, Iqbal, "Goldstone modes and photonization for higher form symmetries", [arXiv:1802.09512](https://arxiv.org/abs/1802.09512), SciPost Phys. 6, 006 (2019).
- Iqbal, McGreevy, "Mean string field theory: Landau-Ginzburg theory for 1-form symmetries", [arXiv:2106.12610](https://arxiv.org/abs/2106.12610), SciPost Phys. 13, 114 (2022).
- Córdova, Ohmori, Rudelius, "Generalized symmetry breaking scales and weak gravity conjectures", [arXiv:2202.05866](https://arxiv.org/abs/2202.05866), JHEP 11 (2022) 154.
- Gorantla, Lam, Seiberg, Shao, "A modified Villain formulation of fractons and other exotic theories", [arXiv:2103.01257](https://arxiv.org/abs/2103.01257).
- Zhu, Han, Huffman, Hofmann, He, fuzzy sphere, [arXiv:2210.13482](https://arxiv.org/abs/2210.13482).
- Gaiotto, Kapustin, Seiberg, Willett, "Generalized global symmetries" (2014): cited from memory, not rechecked.
- 3D XY: β_c = 0.4541655(10) on the simple cubic lattice ([cond-mat/0504173](https://arxiv.org/abs/cond-mat/0504173)); ν = 0.6717(1) ([cond-mat/0605083](https://arxiv.org/abs/cond-mat/0605083)); improved φ⁴: Hasenbusch, Török [cond-mat/9904408](https://arxiv.org/abs/cond-mat/9904408).
