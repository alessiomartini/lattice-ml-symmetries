"""Z2 lattice gauge theory in 3D (Wegner 1971).

Variables live on the links, not on the sites: U_mu(x) = +-1 is the link from site x to x + mu_hat,
stored as links[mu, x, y, z] (int8, shape (3, L, L, L)), periodic boundaries.

Plaquette (elementary square in the plane mu-nu at x), the product of its 4 links:
    U_p = U_mu(x) U_nu(x + mu) U_mu(x + nu) U_nu(x)
(for Z2 every link is its own inverse, so the direction around the square does not matter).

Action and weight:  S = -beta sum_p U_p,  P(U) ∝ exp(-S).  There are 3 L^3 plaquettes (3 planes per site).

Gauge symmetry: pick G(x) = +-1 on every site and set U_mu(x) -> G(x) U_mu(x) G(x + mu).
Every G appears twice in any closed loop of links, so U_p and all Wilson loops are unchanged.
It is a *local* symmetry (one G per site), unlike the global s -> -s of the Ising model, and by
Elitzur's theorem it cannot break: <U_mu(x)> = 0 at every beta. The order parameter is non-local:
the Wilson loop W(C) = product of the links around a closed curve C.

Phases (3D, duality with the 3D Ising model, beta_c = -1/2 ln tanh K_c ~ 0.7614):
- beta < beta_c, confined: <W> ~ exp(-sigma * area), at strong coupling sigma ~ -ln tanh beta;
- beta > beta_c, deconfined: <W> ~ exp(-mu * perimeter).
"""

import numpy as np
from numba import njit


def init_links(L, cold=True, rng=None):
    """Links int8 of shape (3, L, L, L): cold = all +1 (beta = inf), hot = random +-1 (beta = 0)."""
    if cold:
        return np.ones((3, L, L, L), dtype=np.int8)
    rng = np.random.default_rng() if rng is None else rng
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(3, L, L, L))


def _shift(a, d, s):
    # value at x + s * d_hat: element [x] of the result is a[x + s d_hat] (periodic)
    return np.roll(a, -s, axis=d)


def _line(links, mu, n):
    # product of n consecutive links in direction mu starting at each x: prod_{k<n} U_mu(x + k mu)
    out = np.ones(links.shape[1:], dtype=np.int8)
    for k in range(n):
        out = out * _shift(links[mu], mu, k)
    return out


def wilson_loop(links, R, T):
    """<W(R x T)>: product of the links around an R x T rectangle, averaged over all sites x and all
    ordered pairs of directions (mu, nu), mu != nu (R steps along mu, T along nu).

    Path from x: R steps along mu, then T along nu, back R along mu, back T along nu:
        W(x) = line_mu^R(x) * line_nu^T(x + R mu) * line_mu^R(x + T nu) * line_nu^T(x).
    """
    total = 0.0
    for mu in range(3):
        for nu in range(3):
            if mu == nu:
                continue
            a = _line(links, mu, R)
            b = _line(links, nu, T)
            w = a * _shift(b, mu, R) * _shift(a, nu, T) * b
            total += w.mean()
    return total / 6


def plaquette_average(links):
    """<U_p> over the 3 L^3 plaquettes: the 1 x 1 Wilson loop. Equals -S / (3 L^3 beta)."""
    return wilson_loop(links, 1, 1)


@njit
def staple_sum(links, mu, x, y, z):
    """Sum over the 4 plaquettes containing link (mu, x) of (U_p / U_mu(x)): the 'staples'.

    For each nu != mu the link belongs to two plaquettes, the forward one (x, x+mu, x+mu+nu, x+nu)
    and the backward one (x-nu, x-nu+mu, x+mu, x). Then sum_{p ∋ link} U_p = U_mu(x) * staple_sum.
    """
    L = links.shape[1]
    pos = (x, y, z)
    s = 0
    for nu in range(3):
        if nu == mu:
            continue
        xp = [pos[0], pos[1], pos[2]]  # x + mu
        xp[mu] = (xp[mu] + 1) % L
        xn = [pos[0], pos[1], pos[2]]  # x + nu
        xn[nu] = (xn[nu] + 1) % L
        xm = [pos[0], pos[1], pos[2]]  # x - nu
        xm[nu] = (xm[nu] - 1) % L
        xpm = [xp[0], xp[1], xp[2]]  # x + mu - nu
        xpm[nu] = (xpm[nu] - 1) % L
        # forward: U_nu(x+mu) U_mu(x+nu) U_nu(x)
        s += links[nu, xp[0], xp[1], xp[2]] * links[mu, xn[0], xn[1], xn[2]] * links[nu, x, y, z]
        # backward: U_nu(x+mu-nu) U_mu(x-nu) U_nu(x-nu)
        s += links[nu, xpm[0], xpm[1], xpm[2]] * links[mu, xm[0], xm[1], xm[2]] * links[nu, xm[0], xm[1], xm[2]]
    return s


@njit
def delta_action(links, beta, mu, x, y, z):
    """Change of S when link (mu, x) is flipped. Its 4 plaquettes change sign:
    dS = -beta * (-2 sum_{p ∋ link} U_p) = 2 beta U_mu(x) * staple_sum."""
    return 2.0 * beta * links[mu, x, y, z] * staple_sum(links, mu, x, y, z)


@njit
def metropolis_sweep(links, beta, rng):
    """One sweep = one Metropolis update of every link, in order, in place.
    Accept the flip with probability min(1, exp(-dS)): detailed balance with exp(-S)."""
    L = links.shape[1]
    for mu in range(3):
        for x in range(L):
            for y in range(L):
                for z in range(L):
                    dS = delta_action(links, beta, mu, x, y, z)
                    if dS <= 0 or rng.random() < np.exp(-dS):
                        links[mu, x, y, z] = -links[mu, x, y, z]
    return links


def polyakov_loop(links, mu=2):
    """<P>: product of the L links along a straight line that wraps the torus in direction mu,
    averaged over the L^2 starting points in the transverse plane.

    P is a closed loop, so it is gauge invariant, but it is not contractible: it is not the boundary
    of any surface, so the 1-form (centre) symmetry below can act on it.
    """
    return np.prod(links[mu], axis=mu, dtype=np.int64).mean()


def center_transform(links, mu=2, x0=0):
    """1-form (centre) symmetry: flip every link U_mu(x) with x_mu = x0, i.e. all links of direction mu
    that cross the plane between x_mu = x0 and x0 + 1 (the input is not changed).

    - A plaquette in a plane (mu, nu) containing a flipped link contains exactly two of them
      (U_mu(x) and U_mu(x + nu), both at x_mu = x0): the action is unchanged. Same for every
      contractible Wilson loop: it crosses the plane as many times forwards as backwards.
    - A Polyakov loop along mu crosses the plane once: P -> -P.
    - A gauge transformation leaves P unchanged, so this is not a gauge transformation: it is a
      physical symmetry, whose charged objects are lines (1-dimensional), hence "1-form" (Gaiotto,
      Kapustin, Seiberg, Willett 2015). Its order parameter is P: <|P|> ~ 0 in the confined phase
      (symmetry unbroken), ~ 1 in the deconfined phase (symmetry spontaneously broken).
    """
    out = links.copy()
    idx = [mu, slice(None), slice(None), slice(None)]
    idx[1 + mu] = x0
    out[tuple(idx)] *= -1
    return out


def random_gauge_transform(links, rng):
    """New links U_mu(x) -> G(x) U_mu(x) G(x + mu) with random G(x) = +-1 (the input is not changed)."""
    G = rng.choice(np.array([-1, 1], dtype=np.int8), size=links.shape[1:])
    out = np.empty_like(links)
    for mu in range(3):
        out[mu] = G * links[mu] * _shift(G, mu, 1)
    return out
