"""Lattice φ⁴ O(2) theory in 3D (the "XY model" of this repo), notebook 11.

Field: φ_x ∈ R² (equivalently a complex number) on an L³ periodic cubic lattice, array of shape
(L, L, L, 2). Action in the hopping-parameter form (Hasenbusch, Török, cond-mat/9904408, with
their β = 2κ):

    S[φ] = Σ_x [ -2κ Σ_μ φ_x·φ_{x+μ} + φ_x² + λ (φ_x² - 1)² ],   weight e^-S

(Σ_μ over the 3 positive directions: every bond is counted once.)

Knobs and limits:
- κ (hopping) plays the role of 1/T: small κ = disordered (unbroken U(1)), large κ = ordered.
- λ → ∞ freezes |φ| = 1: S -> -2κ Σ cos(θ_x - θ_{x+μ}) + const, the lattice XY model with
  β = 2κ, β_c = 0.4541655(10) (cond-mat/0504173). Pass lam = np.inf: the potential is dropped
  and Metropolis only rotates the phase (a start with |φ| = 1 stays on the circle).
- λ = 0 is Gaussian (free field), exactly solvable: see free_phi2 (checked in test_phi4.py).
  It needs κ < 1/6, otherwise the quadratic form is not positive.
- Small λ gives the whole flow free (UV) -> Wilson-Fisher (IR); the radial mode |φ| exists
  and has a mass m_H. It sets the size of the vortex cores.

Update algorithm used in practice (notebook 11): a "sweep" = 1 Metropolis + 1 overrelaxation
+ a few Wolff clusters. Each piece leaves e^-S invariant, so any mix does; Metropolis is the only
one that changes |φ| (ergodicity), overrelaxation and Wolff move the phase fast.

Planned after the application (docs/2026-11-20-physics-questions.md, points 6 and 8):
gauge links A_xμ with β_g (β_g = ∞ is this ungauged model), vortex fugacity (Villain).
Hot loops use numba as ising.py.
"""

import numpy as np
from numba import njit

# ---------------------------------------------------------------- fields and action


def cold_start(L, value=1.0):
    """All φ_x = (value, 0): ordered start."""
    phi = np.zeros((L, L, L, 2))
    phi[..., 0] = value
    return phi


def hot_start(L, rng, lam=0.0):
    """Disordered start. Gaussian φ_x (variance 1/2 per component) for finite λ;
    for λ = ∞ unit vectors with a random phase (the Gaussian would leave the circle)."""
    if np.isinf(lam):
        th = rng.uniform(0, 2 * np.pi, size=(L, L, L))
        return np.stack([np.cos(th), np.sin(th)], axis=-1)
    return rng.normal(0.0, np.sqrt(0.5), size=(L, L, L, 2))


@njit
def _potential(r2, lam):
    # φ² + λ(φ²-1)²; for λ = ∞ the second term is zero on |φ| = 1 and the first is the constant 1
    if np.isinf(lam):
        return 1.0
    return r2 + lam * (r2 - 1.0) ** 2


def action(phi, kappa, lam):
    """S[φ] above, for phi of shape (L, L, L, 2).

    Hopping term: np.roll(phi, -1, axis=a)[x] = φ_{x+e_a}, so Σ φ·roll counts each bond once.
    """
    hop = sum(np.sum(phi * np.roll(phi, -1, axis=a)) for a in range(3))
    r2 = np.sum(phi**2, axis=-1)
    pot = r2.size * 1.0 if np.isinf(lam) else np.sum(r2 + lam * (r2 - 1.0) ** 2)
    return -2.0 * kappa * hop + pot


@njit
def _neighbour_sum(phi, x, y, z):
    # h = Σ of the 6 neighbours of x (periodic). Only h couples φ_x to the rest: S_x = -2κ φ_x·h + V(φ_x).
    L = phi.shape[0]
    h0 = (
        phi[(x + 1) % L, y, z, 0] + phi[(x - 1) % L, y, z, 0]
        + phi[x, (y + 1) % L, z, 0] + phi[x, (y - 1) % L, z, 0]
        + phi[x, y, (z + 1) % L, 0] + phi[x, y, (z - 1) % L, 0]
    )  # fmt: skip
    h1 = (
        phi[(x + 1) % L, y, z, 1] + phi[(x - 1) % L, y, z, 1]
        + phi[x, (y + 1) % L, z, 1] + phi[x, (y - 1) % L, z, 1]
        + phi[x, y, (z + 1) % L, 1] + phi[x, y, (z - 1) % L, 1]
    )  # fmt: skip
    return h0, h1


@njit
def local_delta_action(phi, x, y, z, new0, new1, kappa, lam):
    """ΔS for changing φ_x = phi[x,y,z] to (new0, new1): S_after - S_before.

    Of the whole sum only the 6 bonds at x and the potential at x change, so
    ΔS = -2κ (new - old)·h + V(new) - V(old), h = Σ neighbours. Test: equals the full ΔS.
    """
    h0, h1 = _neighbour_sum(phi, x, y, z)
    o0 = phi[x, y, z, 0]
    o1 = phi[x, y, z, 1]
    d_hop = (new0 - o0) * h0 + (new1 - o1) * h1
    d_pot = _potential(new0 * new0 + new1 * new1, lam) - _potential(o0 * o0 + o1 * o1, lam)
    return -2.0 * kappa * d_hop + d_pot


# ---------------------------------------------------------------- updates


@njit
def metropolis_sweep(phi, kappa, lam, step, rng):
    """One sweep of local Metropolis, sites in lexicographic order. Returns the acceptance rate.

    Proposal for finite λ: φ_x + step·(u1, u2), u uniform in [-1, 1]² (symmetric, so the
    acceptance is min(1, e^-ΔS)). For λ = ∞: rotate φ_x by a uniform angle in [-step, step]
    (symmetric too, |φ| unchanged). Tune `step` for an acceptance of ~40-50%.
    Lexicographic order satisfies balance (not detailed balance step by step), which is enough.
    """
    L = phi.shape[0]
    acc = 0
    inf = np.isinf(lam)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                if inf:
                    a = step * (2.0 * rng.random() - 1.0)
                    c, s = np.cos(a), np.sin(a)
                    n0 = c * phi[x, y, z, 0] - s * phi[x, y, z, 1]
                    n1 = s * phi[x, y, z, 0] + c * phi[x, y, z, 1]
                else:
                    n0 = phi[x, y, z, 0] + step * (2.0 * rng.random() - 1.0)
                    n1 = phi[x, y, z, 1] + step * (2.0 * rng.random() - 1.0)
                dS = local_delta_action(phi, x, y, z, n0, n1, kappa, lam)
                if dS <= 0.0 or rng.random() < np.exp(-dS):
                    phi[x, y, z, 0] = n0
                    phi[x, y, z, 1] = n1
                    acc += 1
    return acc / L**3


@njit
def overrelaxation_sweep(phi):
    """Microcanonical reflection of φ_x about the direction of its neighbour sum h.

    φ_x -> 2 (φ_x·ĥ) ĥ - φ_x. A reflection keeps |φ_x| (so the potential) and φ_x·h (so the
    hopping term): ΔS = 0, accepted always, and it is an involution (measure preserving). It does
    not change the energy, so alone it is not ergodic: it moves along the S = const surface,
    but it decorrelates the phase much faster than Metropolis. κ does not appear: ĥ is
    independent of it.
    """
    L = phi.shape[0]
    for x in range(L):
        for y in range(L):
            for z in range(L):
                h0, h1 = _neighbour_sum(phi, x, y, z)
                h2 = h0 * h0 + h1 * h1
                if h2 == 0.0:
                    continue
                p0 = phi[x, y, z, 0]
                p1 = phi[x, y, z, 1]
                f = 2.0 * (p0 * h0 + p1 * h1) / h2
                phi[x, y, z, 0] = f * h0 - p0
                phi[x, y, z, 1] = f * h1 - p1


@njit
def wolff_update(phi, kappa, rng):
    """Embedded-Ising cluster update (Wolff 1989; Brower-Tamayo 1989 for O(n) φ⁴). Returns cluster size.

    Pick a random unit vector r. Write φ_x = (φ_x·r) r + φ_x^⊥. The reflection
    φ_x -> φ_x - 2 (φ_x·r) r changes only s_x = φ_x·r -> -s_x: |φ_x|, hence the potential,
    is untouched. The hopping term is -2κ Σ s_x s_y + (⊥ part, untouched): an Ising model with
    spins s_x of variable magnitude and bond couplings J_xy = 2κ |s_x||s_y| ≥ 0 when s_x s_y > 0.
    Wolff for that model: from a random seed site, add the neighbour y of a site in the
    cluster with probability p = 1 - exp(-4κ s_x s_y) if s_x s_y > 0 (else 0), then flip the
    whole cluster. (Ising check: H = -J s s', p = 1 - e^{-2βJ}, here βJ = 2κ|s||s'|.)
    The cluster is non-local and fights critical slowing down near κ_c.
    """
    L = phi.shape[0]
    a = 2.0 * np.pi * rng.random()
    r0, r1 = np.cos(a), np.sin(a)
    in_cluster = np.zeros((L, L, L), dtype=np.bool_)
    stack = np.empty((L**3, 3), dtype=np.int64)
    x0 = rng.integers(0, L)
    y0 = rng.integers(0, L)
    z0 = rng.integers(0, L)
    stack[0, 0] = x0
    stack[0, 1] = y0
    stack[0, 2] = z0
    in_cluster[x0, y0, z0] = True
    n = 1  # sites added so far (the array also stores the cluster for the final flip)
    head = 0  # next site whose neighbours are explored
    while head < n:
        x = stack[head, 0]
        y = stack[head, 1]
        z = stack[head, 2]
        head += 1
        sx = phi[x, y, z, 0] * r0 + phi[x, y, z, 1] * r1
        for k in range(6):
            nx, ny, nz = x, y, z
            if k == 0:
                nx = (x + 1) % L
            elif k == 1:
                nx = (x - 1) % L
            elif k == 2:
                ny = (y + 1) % L
            elif k == 3:
                ny = (y - 1) % L
            elif k == 4:
                nz = (z + 1) % L
            else:
                nz = (z - 1) % L
            if in_cluster[nx, ny, nz]:
                continue
            sy = phi[nx, ny, nz, 0] * r0 + phi[nx, ny, nz, 1] * r1
            if sx * sy > 0.0 and rng.random() < 1.0 - np.exp(-4.0 * kappa * sx * sy):
                in_cluster[nx, ny, nz] = True
                stack[n, 0] = nx
                stack[n, 1] = ny
                stack[n, 2] = nz
                n += 1
    for i in range(n):
        x = stack[i, 0]
        y = stack[i, 1]
        z = stack[i, 2]
        s = phi[x, y, z, 0] * r0 + phi[x, y, z, 1] * r1
        phi[x, y, z, 0] -= 2.0 * s * r0
        phi[x, y, z, 1] -= 2.0 * s * r1
    return n


def sweep(phi, kappa, lam, step, rng, n_wolff=2):
    """Mixed update used in the notebook: Metropolis + overrelaxation + n_wolff clusters."""
    metropolis_sweep(phi, kappa, lam, step, rng)
    overrelaxation_sweep(phi)
    for _ in range(n_wolff):
        wolff_update(phi, kappa, rng)


# ---------------------------------------------------------------- observables


def magnetization(phi):
    """M = Σ_x φ_x / V (a 2-vector); |M| is the order parameter of the U(1) 0-form symmetry."""
    return phi.reshape(-1, 2).mean(axis=0)


def binder_cumulant(m2, m4):
    """U = 1 - <|M|⁴> / (2 <|M|²>²) for O(2) (m2, m4: series of |M|², |M|⁴).

    General n components: U = 1 - n <|M|⁴> / ((n+2) <|M|²>²): Gaussian M gives <|M|⁴> =
    (n+2)/n <|M|²>², U = 0; fully ordered <|M|⁴> = <|M|²>², U = 1 - n/(n+2) = 2/(n+2) = 1/2 for n = 2. Curves for different L cross at κ_c, since U is a function of L/ξ only.
    """
    m2 = np.asarray(m2)
    m4 = np.asarray(m4)
    return 1.0 - np.mean(m4) / (2.0 * np.mean(m2) ** 2)


def susceptibility(m2, V):
    """χ = V <|M|²> (M = mean of φ; in the ordered phase <|M|²> does not vanish)."""
    return V * np.mean(m2)


def helicity_terms(phi, kappa):
    """Per-configuration pieces (a, b) of the helicity modulus, Υ = <a> - <b> (helicity_modulus).

    Twist the boundary conditions along direction μ by an angle α: every bond μ is rotated by
    δ = α/L, φ_y -> R(δ) φ_y. The free energy F(α) = -ln Z gives ΔF = ½ Υ L^{d-2} α², i.e.
    Υ L = ∂²F/∂α² = (1/L²) ∂²F/∂δ² (d = 3). With S(δ) = -K Σ_b φ_x·R(δ)φ_y, K = 2κ:
        S'(0)  = K Σ_b φ_x × φ_y   (φ_x1 φ_y2 - φ_x2 φ_y1),   <S'> = 0 by symmetry
        S''(0) = K Σ_b φ_x·φ_y
        ∂²F/∂δ² = <S''> - <S'²> + <S'>²
    hence Υ_μ = (1/V)(<K Σ_b φ·φ'> - <(K Σ_b φ×φ')²>), V = L³ (checked against finite
    differences of the twisted action in test_phi4.py). Averaged over μ:
    a = (1/3V) Σ_μ K Σ_b φ·φ', b = (1/3V) Σ_μ (K Σ_b φ×φ')².
    Υ > 0 in the ordered phase (superfluid density), → 0 in the disordered one; L·Υ crosses at κ_c.
    """
    V = phi.shape[0] ** 3
    K = 2.0 * kappa
    a = 0.0
    b = 0.0
    for ax in range(3):
        q = np.roll(phi, -1, axis=ax)
        a += K * np.sum(phi * q)
        b += (K * np.sum(phi[..., 0] * q[..., 1] - phi[..., 1] * q[..., 0])) ** 2
    return a / (3 * V), b / (3 * V)


def helicity_modulus(a, b):
    """Υ = <a> - <b> from the series of helicity_terms. (L·Υ is the quantity that crosses.)"""
    return np.mean(a) - np.mean(b)


def vortex_density(phi):
    """Mean |n_p| over the 3 L³ plaquettes: fraction of plaquettes pierced by a vortex line.

    The phase θ = arg φ lives on sites; the difference along a link is wrapped to (-π, π]: [Δθ].
    Around a plaquette the 4 wrapped differences sum to 2π n_p, n_p ∈ Z (the unwrapped sum is 0,
    each wrap adds ±2π). n_p ≠ 0 means a vortex line crosses the plaquette (lines are closed on
    a periodic lattice). They are the objects charged under the 1-form winding symmetry; their
    density says how badly that emergent symmetry is broken.
    """
    th = np.arctan2(phi[..., 1], phi[..., 0])

    def d(a):  # wrapped difference θ_{x+e_a} - θ_x
        t = np.roll(th, -1, axis=a) - th
        return t - 2 * np.pi * np.round(t / (2 * np.pi))

    dd = [d(a) for a in range(3)]
    tot = 0.0
    for mu, nu in ((0, 1), (0, 2), (1, 2)):
        # loop x -> x+μ -> x+μ+ν -> x+ν -> x
        w = dd[mu] + np.roll(dd[nu], -1, axis=mu) - np.roll(dd[mu], -1, axis=nu) - dd[nu]
        tot += np.sum(np.abs(np.round(w / (2 * np.pi))))
    return tot / (3 * th.size)


def radial_distribution(phi, bins=50, rmax=2.5):
    """Histogram of |φ_x| (density): peaked at 1 for large λ, broad for small λ (the radial mode)."""
    r = np.sqrt(np.sum(phi**2, axis=-1)).ravel()
    return np.histogram(r, bins=bins, range=(0.0, rmax), density=True)


def correlator(phi):
    """G(r) = (1/V) Σ_x φ_x·φ_{x+r}, r = 0..L//2 along the 3 axes (averaged), via FFT.

    One configuration; average over configurations outside. Connected part: G(r) - |<φ>|²;
    ξ from its decay.
    """
    L = phi.shape[0]
    f = np.fft.fftn(phi, axes=(0, 1, 2))
    c = np.fft.ifftn(np.sum(np.abs(f) ** 2, axis=-1), axes=(0, 1, 2)).real / L**3
    return (c[: L // 2 + 1, 0, 0] + c[0, : L // 2 + 1, 0] + c[0, 0, : L // 2 + 1]) / 3


# ---------------------------------------------------------------- exact result (λ = 0)


def free_phi2(L, kappa):
    """<φ_x·φ_x> (both components) of the Gaussian theory λ = 0, exact on the L³ torus.

    Per component S = ½ Σ_k A_k |φ_k|², A_k = 2(1 - 2κ Σ_μ cos k_μ), k_μ = 2π n/L, so
    <|φ_k|²> = 1/A_k and <φ_x²> = 2 · (1/V) Σ_k 1/A_k. Needs κ < 1/6.
    """
    c = np.cos(2 * np.pi * np.arange(L) / L)
    s = c[:, None, None] + c[None, :, None] + c[None, None, :]
    return 2.0 * np.mean(1.0 / (2.0 * (1.0 - 2.0 * kappa * s)))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    phi = hot_start(4, rng)
    acc = [np.mean(np.sum(phi**2, axis=-1))]
    for _ in range(2000):
        metropolis_sweep(phi, 0.1, 0.0, 1.5, rng)
        acc.append(np.mean(np.sum(phi**2, axis=-1)))
    print("<phi^2> MC:", np.mean(acc[200:]), " exact:", free_phi2(4, 0.1))
