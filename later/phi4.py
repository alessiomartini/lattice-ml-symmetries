"""Lattice φ⁴ O(2) theory in 3D (the "XY model" of this repo), notebook 11.

Field: φ_x ∈ R² (equivalently a complex number) on an L³ periodic cubic lattice.
Action in the hopping-parameter form (standard in the lattice literature, e.g.
Hasenbusch, Török, cond-mat/9904408):

    S[φ] = Σ_x [ -2κ Σ_μ φ_x·φ_{x+μ} + φ_x² + λ (φ_x² - 1)² ],   weight e^-S

Knobs and limits:
- κ (hopping) plays the role of 1/T: small κ = disordered (unbroken U(1)), large κ = ordered.
- λ → ∞ freezes |φ| = 1: S -> -2κ Σ cos(θ_x - θ_{x+μ}), the lattice XY model with β = 2κ,
  β_c = 0.4541655(10) (cond-mat/0504173). λ = 0 is Gaussian (free field), exactly solvable.
- Small λ gives the whole flow free (UV) -> Wilson-Fisher (IR); the radial mode |φ| exists
  and has a mass m_H. It sets the size of the vortex cores.

Planned after the application (docs/2026-11-20-domande-fisica.md, points 6 and 8):
gauge links A_xμ with β_g (β_g = ∞ is this ungauged model), vortex fugacity (Villain).

STATUS: structure only. Functions raise NotImplementedError until implemented; each
one gets a test in test_phi4.py when it is written. Hot loops will use numba, as ising.py.
"""

import numpy as np

# ---------------------------------------------------------------- fields and action


def cold_start(L, value=1.0):
    """All φ_x = (value, 0): ordered start."""
    raise NotImplementedError


def hot_start(L, rng):
    """Independent Gaussian φ_x: disordered start."""
    raise NotImplementedError


def action(phi, kappa, lam):
    """S[φ] above, for phi of shape (L, L, L, 2). Test: λ = 0 Gaussian, λ → ∞ XY energy."""
    raise NotImplementedError


def local_delta_action(phi, x, new, kappa, lam):
    """ΔS for changing φ_x to `new` (only the 6 neighbours enter). Test: equals full ΔS."""
    raise NotImplementedError


# ---------------------------------------------------------------- updates


def metropolis_sweep(phi, kappa, lam, step, rng):
    """One sweep of local Metropolis: φ_x -> φ_x + step·(uniform in a square), accept e^-ΔS."""
    raise NotImplementedError


def overrelaxation_sweep(phi, kappa):
    """Microcanonical reflection of φ_x in the direction of its neighbour sum (|φ_x| and S unchanged).

    Decorrelates the phase cheaply; combined with Metropolis for ergodicity.
    """
    raise NotImplementedError


def wolff_update(phi, kappa, rng):
    """Embedded-Ising cluster update (Wolff 1989; Brower-Tamayo for φ⁴): reflect the
    components along a random direction r inside one cluster. Fights critical slowing down.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- observables


def magnetization(phi):
    """M = Σ_x φ_x / V (a 2-vector); |M| is the order parameter of the U(1) 0-form symmetry."""
    raise NotImplementedError


def binder_cumulant(m2, m4):
    """U = 1 - <|M|⁴> / (2 <|M|²>²) for O(2) (the 2 instead of 3 because of 2 components)."""
    raise NotImplementedError


def helicity_modulus(phi, kappa):
    """Spin stiffness Υ: response of the free energy to a twist of the boundary conditions.

    Υ > 0 in the ordered phase (superfluid density), 0 in the disordered one; L·Υ crosses at κ_c.
    It is the response to a background gauge field A: the first contact with "gauging".
    """
    raise NotImplementedError


def vortex_density(phi):
    """Winding of the phase θ = arg φ around every plaquette: n_p = Σ_edges [Δθ]/2π ∈ Z,
    with [Δθ] in (-π, π]. Vortex lines are the objects charged under the 1-form winding symmetry;
    their density says how badly that emergent symmetry is broken.
    """
    raise NotImplementedError


def radial_distribution(phi):
    """Histogram of |φ_x|: peaked at 1 for large λ, broad for small λ (the radial mode)."""
    raise NotImplementedError


def correlator(phi):
    """G(r) = <φ_0·φ_r> along the axes (FFT). Correlation length ξ from its decay."""
    raise NotImplementedError


if __name__ == "__main__":
    np.random.default_rng(0)
    print("phi4: structure only, see the docstrings")
