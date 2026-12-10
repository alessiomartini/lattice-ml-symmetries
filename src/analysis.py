"""Statistical analysis of Monte Carlo time series: autocorrelation time and histogram reweighting.

Intuition: consecutive Monte Carlo samples are not independent (one sweep changes the configuration only a
little), so N samples carry the information of only about N / (2 tau_int) independent ones. Error bars that
ignore this are too small. Reweighting reuses ONE run at temperature T0 to estimate observables at nearby
temperatures, by giving each sample the weight it would have had there.
"""
import numpy as np


def tau_int(x, c=6):
    """Integrated autocorrelation time of the 1D series x, in units of its steps.

    tau = 1/2 + sum_W rho(W), truncated at the first W >= c * tau (Sokal's automatic window: summing the
    noisy tail of rho would only add noise). rho(W) for all W at once via FFT (Wiener-Khinchin theorem:
    the autocorrelation is the inverse transform of the power spectrum), zero-padded to 2n so the
    circular FFT does not wrap the end of the series onto its start."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    tau = 0.5
    for W in range(1, n):
        tau += acf[W]
        if W >= c * tau:
            break
    return max(tau, 0.5)


# ---------------------------------------------------------------------------
# Single-histogram reweighting (Ferrenberg & Swendsen, PRL 61, 2635 (1988))
# ---------------------------------------------------------------------------
#
# A run at inverse temperature beta0 samples configurations with probability p0(s) ~ exp(-beta0 E(s)).
# The average of any observable O at a different beta is
#
#     <O>_beta = sum_s O(s) exp(-beta E(s)) / sum_s exp(-beta E(s))
#              = < O exp(-(beta - beta0) E) >_beta0 / < exp(-(beta - beta0) E) >_beta0
#
# i.e. a weighted average of the SAME samples, with weights w_k = exp(-(beta - beta0) E_k).
# The denominator is the ratio of partition functions Z(beta) / Z(beta0): the moment generating
# function of E, evaluated at t = -(beta - beta0).
#
# Limits: the weights pick out the tail of the sampled energy histogram. Far from beta0 a handful of
# samples carry all the weight and the estimate is pure noise. The effective sample size
# ESS = (sum w)^2 / sum w^2 measures this: ESS = n at beta = beta0, ESS -> 1 far away.
# The usable window shrinks as 1/sqrt(N), because the histogram width is sigma_E ~ sqrt(N c) / beta.

def reweight(e, m, N, beta0, betas, log_w0=None):
    """Moments of the energy and magnetization densities at each beta in `betas`, from samples at beta0.

    Args:
        e, m: energy and magnetization PER SITE of each sample (1D arrays of the same length).
        N: number of sites (E = N e is the extensive energy that enters the Boltzmann weight).
        beta0: inverse temperature at which the samples were drawn.
        betas: inverse temperatures to reweight to.
        log_w0: optional log-weights of the samples (default: all equal, as for Monte Carlo samples).

    Returns:
        dict of arrays, one value per beta: "e", "e2", "absm", "m2", "m4" (weighted means of e, e^2, |m|,
        m^2, m^4) and "ess" (effective sample size of the weights).
    """
    e, m = np.asarray(e, dtype=np.float64), np.asarray(m, dtype=np.float64)
    log_w0 = np.zeros_like(e) if log_w0 is None else np.asarray(log_w0, dtype=np.float64)
    out = {k: np.empty(len(betas)) for k in ("e", "e2", "absm", "m2", "m4", "ess")}
    for i, beta in enumerate(betas):
        log_w = log_w0 - (beta - beta0) * N * e
        w = np.exp(log_w - log_w.max())  # log-sum-exp trick: subtract the maximum to avoid overflow
        w /= w.sum()
        out["e"][i], out["e2"][i] = w @ e, w @ e**2
        out["absm"][i], out["m2"][i], out["m4"][i] = w @ np.abs(m), w @ m**2, w @ m**4
        out["ess"][i] = 1 / (w @ w)
    return out


def thermodynamics(mom, betas, N):
    """Observables from the reweighted moments (same definitions as notebook 03).

    c   = beta^2 N (<e^2> - <e>^2)                 specific heat per site
    chi = beta N (<m^2> - <|m|>^2)                 susceptibility per site
    U4  = 1 - <m^4> / (3 <m^2>^2)                  Binder cumulant: 2/3 in the ordered phase, 0 in the
                                                   disordered phase, ~0.61 at T_c for every L
    """
    betas = np.asarray(betas)
    return {"e": mom["e"], "absm": mom["absm"],
            "c": betas**2 * N * (mom["e2"] - mom["e"] ** 2),
            "chi": betas * N * (mom["m2"] - mom["absm"] ** 2),
            "U4": 1 - mom["m4"] / (3 * mom["m2"] ** 2)}


def reweight_jackknife(e, m, N, beta0, betas, block):
    """Reweighted observables with block-jackknife errors.

    The series is cut into blocks of `block` samples (block >= ~4 tau_int, so blocks are nearly
    independent); the reweighting is repeated leaving out one block at a time.

    Returns:
        (mean, err, ess): dicts of arrays from ``thermodynamics`` and the effective sample size.
    """
    nb = len(e) // block
    e, m = e[: nb * block], m[: nb * block]
    full = reweight(e, m, N, beta0, betas)
    mean = thermodynamics(full, betas, N)
    keep = np.ones(len(e), dtype=bool)
    samples = []
    for k in range(nb):
        keep[:] = True
        keep[k * block:(k + 1) * block] = False
        samples.append(thermodynamics(reweight(e[keep], m[keep], N, beta0, betas), betas, N))
    err = {k: np.sqrt((nb - 1) / nb * np.sum([(s[k] - np.mean([t[k] for t in samples], 0)) ** 2 for s in samples], 0))
           for k in mean}
    return mean, err, full["ess"]
