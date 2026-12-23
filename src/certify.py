"""The certificate (plan v1, Sections 4.5 and 4.8; amendment 2.1 and 2.6).

Conformal risk control (CRC) over a grid of clearance levels lambda. For one bin b and one mission m the loss is the
share of the people present in bin-b cells who sit in a cleared cell,

    L_m(lambda) = #{people in b with r <= lambda} / #{people in b},                       (plan v1, Eq. 5)

non-decreasing in lambda and at most 1. From n calibration missions CRC picks

    lambda_hat = sup{ lambda : (n / (n + 1)) * mean_m L_m(lambda) + 1 / (n + 1) <= alpha },  (plan v1, Eq. 6)

and a fresh mission from the same distribution then satisfies E[L(lambda_hat)] <= alpha (Eq. 7). The function works on
a loss matrix (missions x lambda grid), so the same code serves scout-only, second-look and baseline policies: only the
per-person statistic r changes. Learn-then-Test (LTT) gives the high-probability variant on the same grid, weighted CRC
the bin-mix-shift variant (Eq. 10), and the drift check is the in-flight two-sample test on empty-cell scores."""
from __future__ import annotations

import math

import numpy as np

import config


# ----------------------------------------------------------------------------------------------------- loss matrix
def loss_matrix(r_values: list, grid=None) -> np.ndarray:
    """r_values: one list of per-person statistics per mission (people of one bin). Returns missions x grid losses:
    the share of that mission's people whose statistic is at or below each lambda (= the share cleared, so missed)."""
    grid = np.asarray(config.LAMBDA_GRID if grid is None else grid, dtype=float)
    rows = []
    for rv in r_values:
        rv = np.asarray(rv, dtype=float)
        if rv.size == 0:
            continue
        rows.append((rv[:, None] <= grid[None, :]).mean(axis=0))
    return np.asarray(rows, dtype=float).reshape(-1, grid.size)


# ------------------------------------------------------------------------------------------------------------- CRC
def crc(losses: np.ndarray, alpha: float, grid=None, bound: float = 1.0) -> dict:
    """lambda_hat for one bin from its loss matrix. Returns {'lambda': value or None, 'index', 'n', 'risk_at'} where
    risk_at is the calibration mean loss at lambda_hat. None means no lambda on the grid satisfies the inequality
    (too few missions for this alpha): the bin is refused."""
    grid = np.asarray(config.LAMBDA_GRID if grid is None else grid, dtype=float)
    n = losses.shape[0]
    if n == 0:
        return {"lambda": None, "index": None, "n": 0, "risk_at": None}
    adjusted = (n / (n + 1.0)) * losses.mean(axis=0) + bound / (n + 1.0)
    ok = np.flatnonzero(adjusted <= alpha)
    if ok.size == 0:
        return {"lambda": None, "index": None, "n": int(n), "risk_at": None}
    i = int(ok.max())                                   # losses are monotone in lambda, so the largest feasible index
    return {"lambda": float(grid[i]), "index": i, "n": int(n), "risk_at": float(losses[:, i].mean())}


def min_missions_for(alpha: float, bound: float = 1.0) -> int:
    """The smallest n for which CRC can return any lambda: bound / (n + 1) <= alpha."""
    return max(0, int(math.ceil(bound / alpha)) - 1)


# ------------------------------------------------------------------------------------------------------------- LTT
def _hoeffding_bentkus_p(rhat: float, n: int, alpha: float) -> float:
    """p-value of H0: risk > alpha given an empirical mean rhat of n bounded losses (Hoeffding-Bentkus, as in LTT)."""
    from scipy.stats import binom
    rhat = min(max(rhat, 0.0), 1.0)
    if rhat >= alpha:
        return 1.0
    kl = rhat * math.log(rhat / alpha) + (1 - rhat) * math.log((1 - rhat) / (1 - alpha)) if 0 < rhat < 1 else \
        ((1 - rhat) * math.log((1 - rhat) / (1 - alpha)) if rhat == 0 else 0.0)
    p_h = math.exp(-n * kl)
    p_b = math.e * binom.cdf(math.ceil(n * rhat), n, alpha)
    return float(min(1.0, p_h, p_b))


def ltt(losses: np.ndarray, alpha: float, delta: float | None = None, grid=None) -> dict:
    """Learn-then-Test with a fixed-sequence test from the smallest lambda upwards: every lambda whose p-value is at
    or below delta is accepted until the first rejection; lambda_hat is the largest accepted. With probability at
    least 1 - delta the risk at lambda_hat is at most alpha."""
    grid = np.asarray(config.LAMBDA_GRID if grid is None else grid, dtype=float)
    delta = config.LTT_DELTA if delta is None else delta
    n = losses.shape[0]
    if n == 0:
        return {"lambda": None, "index": None, "n": 0, "delta": delta}
    means = losses.mean(axis=0)
    last = None
    for i in range(grid.size):
        if _hoeffding_bentkus_p(float(means[i]), n, alpha) <= delta:
            last = i
        else:
            break
    if last is None:
        return {"lambda": None, "index": None, "n": int(n), "delta": delta}
    return {"lambda": float(grid[last]), "index": last, "n": int(n), "delta": delta, "risk_at": float(means[last])}


# ---------------------------------------------------------------------------------------------------- weighted CRC
def weighted_crc(losses: np.ndarray, weights: np.ndarray, alpha: float, w_test: float = 1.0, grid=None,
                 bound: float = 1.0) -> dict:
    """CRC under a bin-mix shift (plan v1, Eq. 10): calibration missions weighted by the likelihood ratio of the test
    to the calibration bin composition; w_test is the weight of the fresh mission."""
    grid = np.asarray(config.LAMBDA_GRID if grid is None else grid, dtype=float)
    w = np.asarray(weights, dtype=float)
    if losses.shape[0] == 0:
        return {"lambda": None, "index": None, "n": 0}
    total = w.sum() + w_test
    adjusted = (w[:, None] * losses).sum(axis=0) / total + bound * w_test / total
    ok = np.flatnonzero(adjusted <= alpha)
    if ok.size == 0:
        return {"lambda": None, "index": None, "n": int(losses.shape[0]), "effective_n": float(w.sum() / w.max()) if w.max() > 0 else 0.0}
    i = int(ok.max())
    return {"lambda": float(grid[i]), "index": i, "n": int(losses.shape[0]), "risk_at": float(((w * losses[:, i]).sum() / w.sum()) if w.sum() > 0 else 0.0),
            "effective_n": float(w.sum() ** 2 / (w ** 2).sum()) if (w ** 2).sum() > 0 else 0.0}


# ------------------------------------------------------------------------------------------------------ evaluation
def missed_fraction(r_values: list, lam: float | None) -> dict:
    """Mean per-mission missed fraction at a clearance level over missions with people, with a bootstrap 95% interval."""
    if lam is None:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "n": 0, "refused": True}
    per = [float((np.asarray(rv) <= lam).mean()) for rv in r_values if len(rv)]
    if not per:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "refused": False}
    per = np.asarray(per)
    rng = np.random.default_rng(config.NS_DEV)
    boots = [per[rng.integers(0, per.size, per.size)].mean() for _ in range(500)]
    return {"mean": float(per.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "n": int(per.size), "se": float(per.std(ddof=1) / math.sqrt(per.size)) if per.size > 1 else None, "refused": False}


# ----------------------------------------------------------------------------------------------------- drift check
def drift_check(empty_scores, pool_negatives, level: float | None = None) -> dict:
    """Two-sample Kolmogorov-Smirnov test of a mission's empty-cell scout scores against the calibration negative pool
    of the same bin (amendment 2.6). Refuses the bin when the test rejects at the fixed level."""
    from scipy.stats import ks_2samp
    level = config.DRIFT_LEVEL if level is None else level
    a, b = np.asarray(empty_scores, dtype=float), np.asarray(pool_negatives, dtype=float)
    if a.size < config.DRIFT_MIN_CELLS or b.size < config.DRIFT_MIN_CELLS:
        return {"stat": None, "p": None, "refused": False, "n": int(a.size), "reason": "too few cells to test"}
    res = ks_2samp(a, b)
    return {"stat": float(res.statistic), "p": float(res.pvalue), "refused": bool(res.pvalue < level), "n": int(a.size)}
