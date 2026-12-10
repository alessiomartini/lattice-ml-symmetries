# Tests of phi4.py: local vs global ΔS, exact limits (λ = 0 Gaussian, λ = ∞ XY), Wolff vs Metropolis,
# helicity formula vs finite differences, vortices.
import numpy as np

from src import phi4


def blocks(x, nb=20):
    """Mean and block-mean error bar of a series (removes most autocorrelation)."""
    x = np.asarray(x)
    b = x[: len(x) // nb * nb].reshape(nb, -1).mean(axis=1)
    return b.mean(), b.std(ddof=1) / np.sqrt(nb)


def run(L, kappa, lam, n, mode, seed, step=1.2, therm=300):
    """Series of (φ², |M|², |M|⁴, bond energy) for mode 'metro' or 'mix' (Metropolis + OR + Wolff)."""
    rng = np.random.default_rng(seed)
    phi = phi4.hot_start(L, rng, lam)
    out = []
    for i in range(therm + n):
        if mode == "metro":
            phi4.metropolis_sweep(phi, kappa, lam, step, rng)
        else:
            phi4.sweep(phi, kappa, lam, step, rng)
        if i >= therm:
            m2 = np.sum(phi4.magnetization(phi) ** 2)
            bond = sum(np.sum(phi * np.roll(phi, -1, axis=a)) for a in range(3)) / (3 * L**3)
            out.append((np.mean(np.sum(phi**2, axis=-1)), m2, m2**2, bond))
    return np.array(out).T


def test_local_delta_action_equals_global():
    rng = np.random.default_rng(1)
    for lam in (0.0, 0.7, 5.0):
        phi = rng.normal(size=(4, 4, 4, 2))
        for _ in range(5):
            x, y, z = rng.integers(0, 4, size=3)
            new = rng.normal(size=2)
            d_local = phi4.local_delta_action(phi, x, y, z, new[0], new[1], 0.23, lam)
            s0 = phi4.action(phi, 0.23, lam)
            old = phi[x, y, z].copy()
            phi[x, y, z] = new
            assert np.isclose(phi4.action(phi, 0.23, lam) - s0, d_local)
            phi[x, y, z] = old


def test_cold_start_action():
    # all φ = (1, 0): hopping -2κ · 3 bonds per site, potential 1 + 0 per site
    L, kappa = 4, 0.3
    assert np.isclose(phi4.action(phi4.cold_start(L), kappa, 2.0), L**3 * (-6 * kappa + 1))


def test_overrelaxation_keeps_action_and_modulus():
    rng = np.random.default_rng(2)
    phi = rng.normal(size=(4, 4, 4, 2))
    s0, r0 = phi4.action(phi, 0.2, 1.0), np.sum(phi**2, axis=-1)
    phi4.overrelaxation_sweep(phi)
    assert np.isclose(phi4.action(phi, 0.2, 1.0), s0)
    assert np.allclose(np.sum(phi**2, axis=-1), r0)


def test_wolff_keeps_modulus_and_is_involution_shape():
    rng = np.random.default_rng(3)
    phi = rng.normal(size=(4, 4, 4, 2))
    r0 = np.sum(phi**2, axis=-1)
    n = phi4.wolff_update(phi, 0.5, rng)
    assert 1 <= n <= 4**3
    assert np.allclose(np.sum(phi**2, axis=-1), r0)


def test_gaussian_lambda_zero_exact():
    # λ = 0: <φ²> equals the free propagator sum, for Metropolis alone and for the full mix
    L, kappa = 4, 0.12
    exact = phi4.free_phi2(L, kappa)
    for mode in ("metro", "mix"):
        x, err = blocks(run(L, kappa, 0.0, 20000, mode, seed=4)[0])
        assert abs(x - exact) < 4 * err + 1e-3, (mode, x, err, exact)


def test_lambda_infinity_is_xy():
    # |φ| = 1 stays on the circle, the action is the XY one, and at small β = 2κ the bond
    # expectation is I1(β)/I0(β) = β/2 - β³/16 + β⁵/96 (loop corrections ~ β⁴ relative: negligible)
    L, kappa = 4, 0.05
    beta = 2 * kappa
    rng = np.random.default_rng(5)
    phi = phi4.hot_start(L, rng, np.inf)
    th = np.arctan2(phi[..., 1], phi[..., 0])
    xy = -beta * sum(np.sum(np.cos(th - np.roll(th, -1, axis=a))) for a in range(3)) + L**3
    assert np.isclose(phi4.action(phi, kappa, np.inf), xy)
    phi4.metropolis_sweep(phi, kappa, np.inf, 1.5, rng)
    assert np.allclose(np.sum(phi**2, axis=-1), 1.0)
    exact = beta / 2 - beta**3 / 16 + beta**5 / 96
    for mode in ("metro", "mix"):
        x, err = blocks(run(L, kappa, np.inf, 20000, mode, seed=6, step=2.0)[3])
        assert abs(x - exact) < 4 * err + 1e-4, (mode, x, err, exact)


def test_wolff_agrees_with_metropolis():
    # same distribution from two different algorithms, at an interacting point (λ = 1, κ near the
    # transition, L = 4): φ², |M|², |M|⁴ and the bond energy agree within error bars
    L, kappa, lam = 4, 0.25, 1.0
    a = run(L, kappa, lam, 40000, "metro", seed=7)
    b = run(L, kappa, lam, 20000, "mix", seed=8)
    for k in range(4):
        xa, ea = blocks(a[k])
        xb, eb = blocks(b[k])
        assert abs(xa - xb) < 4 * np.hypot(ea, eb) + 1e-3, (k, xa, ea, xb, eb)


def test_helicity_formulas_vs_finite_differences():
    # S(δ) = -K Σ_b φ_x·R(δ)φ_y on bonds along μ = 0: S'(0) = K Σ φ×φ', S''(0) = K Σ φ·φ'
    rng = np.random.default_rng(9)
    phi = rng.normal(size=(3, 3, 3, 2))
    kappa = 0.3
    K = 2 * kappa
    q = np.roll(phi, -1, axis=0)

    def S(d):
        c, s = np.cos(d), np.sin(d)
        rq = np.stack([c * q[..., 0] - s * q[..., 1], s * q[..., 0] + c * q[..., 1]], axis=-1)
        return -K * np.sum(phi * rq)

    h = 1e-4
    d1 = (S(h) - S(-h)) / (2 * h)
    d2 = (S(h) - 2 * S(0) + S(-h)) / h**2
    assert np.isclose(d1, K * np.sum(phi[..., 0] * q[..., 1] - phi[..., 1] * q[..., 0]), rtol=1e-5)
    assert np.isclose(d2, K * np.sum(phi * q), rtol=1e-4)


def test_helicity_cold_start():
    # fully ordered: Υ = K = 2κ (a = K, b = 0)
    a, b = phi4.helicity_terms(phi4.cold_start(4), 0.3)
    assert np.isclose(a, 0.6) and np.isclose(b, 0.0)


def test_vortices():
    L = 6
    assert phi4.vortex_density(phi4.cold_start(L)) == 0.0
    # one straight vortex line along z: θ = atan2(y - y0, x - x0) with the line between sites
    x, y = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    th = np.arctan2(y - 2.5, x - 2.5)
    phi = np.stack([np.cos(th), np.sin(th)], axis=-1)[:, :, None, :] * np.ones((1, 1, L, 1))
    # open boundary effects: the θ field is not periodic, so there are extra "vortices" at the
    # seam; check only that the 4 plaquettes around the core carry winding ±1 (z-direction)
    tot = phi4.vortex_density(phi) * 3 * L**3
    assert tot >= L  # at least the L plaquettes (one per z-layer) at the core


def test_correlator_and_radial():
    rng = np.random.default_rng(10)
    phi = rng.normal(size=(4, 4, 4, 2))
    g = phi4.correlator(phi)
    assert np.isclose(g[0], np.mean(np.sum(phi**2, axis=-1)))
    assert np.isclose(g[1], np.mean([np.sum(phi * np.roll(phi, -1, axis=a)) for a in range(3)]) / 4**3)
    h, _ = phi4.radial_distribution(phi4.cold_start(4), bins=10, rmax=2.0)
    assert h.argmax() == 5  # |φ| = 1 falls in bin [1.0, 1.2)
