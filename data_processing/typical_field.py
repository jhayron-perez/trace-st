"""Typical field of the three-variable synthetic case.

An independent field without lagged links that has the median statistics of the case's variables: per-cell mean and
standard deviation (median over the variables), pooled lag-1 autocorrelation and e-folding lengths in latitude and
longitude (median over the variables). It is the added "typical" variable of Scripts_Paper/3_SyntheticRuns_Multivariate.py
(--extra-mix typical). Realization k of the synthetic case uses seed typical_seed(4, 100 + k).
"""
import numpy as np

BASE_SEED = 20261123
INV_E = float(np.exp(-1.0))
MAX_LAG = 60


def typical_seed(case_idx, member):
    """Seed of realization `member` of case `case_idx` (synthetic case = 4): BASE_SEED + 1e6 * case_idx + member."""
    return int(BASE_SEED + 1000000 * int(case_idx) + int(member))


def _efold(ac):
    """First lag (1..) where ac < 1/e, linearly interpolated; censored at len(ac) when never reached."""
    for k in range(1, len(ac)):
        if ac[k] < INV_E:
            return float(k - 1 + (ac[k - 1] - INV_E) / max(ac[k - 1] - ac[k], 1e-12))
    return float(len(ac))


def field_stats(x, max_lag=MAX_LAG):
    """x (T, NY, NX): mean map, sd map, pooled lag-1 rho of the standardized anomalies, e-folding lengths (lat, lon)."""
    x = np.asarray(x, dtype=np.float32)
    m = x.mean(0)
    a = x - m
    sd = np.sqrt((a.astype(np.float64) ** 2).mean(0)).astype(np.float32)
    ok = sd > 1e-6
    z = np.where(ok[None], a / np.where(ok, sd, 1.0)[None], 0.0).astype(np.float32)
    den = float((z.astype(np.float64) ** 2).sum()) + 1e-30
    rho = float((z[1:].astype(np.float64) * z[:-1]).sum() / den)
    nlat, nlon = z.shape[1], z.shape[2]
    ac_lat = [1.0] + [float((z[:, k:, :].astype(np.float64) * z[:, :-k, :]).sum() / den * z.shape[1] / (nlat - k)) for k in range(1, min(max_lag, nlat - 1) + 1)]
    ac_lon = [1.0] + [float((z[:, :, k:].astype(np.float64) * z[:, :, :-k]).sum() / den * z.shape[2] / (nlon - k)) for k in range(1, min(max_lag, nlon - 1) + 1)]
    return dict(mean=m, sd=sd, z=z, rho=rho, L_lat=_efold(ac_lat), L_lon=_efold(ac_lon))


def _phi_for(r_hat, nt):
    """AR(1) coefficient whose pooled lag-1 estimate, after removing each cell's time mean over nt steps (as field_stats
    does for the source and the generated fields), equals r_hat: r_hat ~ phi - (1 + 3 phi) / nt (short series)."""
    phi = float(r_hat)
    for _ in range(20):
        phi = float(r_hat) + (1.0 + 3.0 * phi) / float(nt)
    return float(np.clip(phi, 0.0, 0.995))


def typical_targets(arrs):
    """Median statistics over the (T, NY, NX) arrays of the case's variables."""
    st = [field_stats(x) for x in arrs]
    return dict(mean=np.median(np.stack([s["mean"] for s in st]), 0).astype(np.float32),
                sd=np.median(np.stack([s["sd"] for s in st]), 0).astype(np.float32),
                rho=float(np.median([s["rho"] for s in st])), L_lat=float(np.median([s["L_lat"] for s in st])),
                L_lon=float(np.median([s["L_lon"] for s in st])), nt=int(np.asarray(arrs[0]).shape[0]))


def _unit_ar1_field(nt, ny, nx, phi, s_lat, s_lon, pad_lat, pad_lon, rng, chunk=48):
    """Unit-variance AR(1)-in-time field (nt, ny, nx): white noise on a zero-padded grid, Gaussian spatial kernel
    (s_lat, s_lon) in cells, innovation variance 1 - phi^2."""
    NY, NX = ny + 2 * pad_lat, nx + 2 * pad_lon
    fy = np.fft.fftfreq(NY)[:, None]
    G = np.exp(-2.0 * np.pi ** 2 * (s_lat ** 2 * fy ** 2 + s_lon ** 2 * np.fft.rfftfreq(NX)[None, :] ** 2))
    var = np.mean(np.exp(-4.0 * np.pi ** 2 * (s_lat ** 2 * fy ** 2 + s_lon ** 2 * np.fft.fftfreq(NX)[None, :] ** 2)))
    G = G / np.sqrt(var)
    a, b = float(phi), float(np.sqrt(max(1.0 - phi ** 2, 0.0)))
    out = np.empty((nt, ny, nx), dtype=np.float32)
    prev = None
    for t0 in range(0, nt, chunk):
        c = min(chunk, nt - t0)
        F = np.fft.rfft2(rng.standard_normal((c, NY, NX)))
        e = np.fft.irfft2(F * G, s=(NY, NX))[:, pad_lat:pad_lat + ny, pad_lon:pad_lon + nx]
        for i in range(c):
            prev = e[i] if prev is None else a * prev + b * e[i]
            out[t0 + i] = prev
    return out


def typical_field(targets, seed):
    """One realization (T, NY, NX) float32 with the typical-field `targets` (see typical_targets); not clipped."""
    T = targets["nt"]
    NY, NX = targets["sd"].shape
    sl, sn = max(targets["L_lat"] / 2.0, 1e-3), max(targets["L_lon"] / 2.0, 1e-3)
    phi = _phi_for(targets["rho"], T)
    u = _unit_ar1_field(T, NY, NX, phi, sl, sn, int(np.ceil(4.0 * sl)) + 1, int(np.ceil(4.0 * sn)) + 1,
                        np.random.default_rng(int(seed)))
    # the targets are sample sds of a T-step series (cell mean removed): inflate by the expected deflation of the
    # sample variance of an AR(1) process of coefficient phi (variance of the sample mean), so that the realized
    # sample variance, as measured by field_stats, equals the target
    vmean = ((1.0 + phi) / (1.0 - phi) - 2.0 * phi * (1.0 - phi ** T) / (T * (1.0 - phi) ** 2)) / T
    x = targets["mean"][None] + targets["sd"][None] * u / np.sqrt(max(1.0 - vmean, 0.2))
    return x.astype(np.float32)
