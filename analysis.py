# Statistical analysis of Monte Carlo time series.
import numpy as np


def tau_int(x, c=6):
    # Integrated autocorrelation time of the 1D series x, in units of its steps.
    # tau = 1/2 + sum_W rho(W), truncated at the first W >= c * tau (Sokal's automatic window).
    # rho(W) for all W at once via FFT (Wiener-Khinchin), zero-padded to 2n to avoid wrap-around.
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
