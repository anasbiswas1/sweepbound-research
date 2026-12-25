"""Shift handling and ablation helpers (plan v1, Section 4.8 and 5.7; amendment 2.1 and 2.6).

Bin-mix shift: the test missions' light bands occur in different proportions from the calibration missions. The
per-bin certificate (one lambda per bin) is unaffected by construction; the single global lambda of plan v1 Eq. (6)
is the ablation that breaks, and weighted CRC with weights equal to the ratio of test to calibration bin frequencies
(both observable in flight) repairs it. Within-bin drift: the pictures no longer look like the bin's calibration
pool although telemetry still says the same bin; the in-flight drift check compares the scout scores of the
mission's unflagged cells (every cell the scout did not report, which is what a live mission can see; amendment 14)
with the calibration negative pool of the bin and refuses the bin when they differ."""
from __future__ import annotations

from collections import Counter

import numpy as np

import agents
import certify
import config
import estimate
import pools


def dominant_bin(mission: dict, scenario: dict) -> str:
    return scenario["scout_bins"][int(np.bincount(mission["bins"]).argmax())]


def global_lambda(missions: list, results: list, scenario: dict, alpha: float, weights=None, method: str = "crc") -> dict:
    """One lambda for all bins (plan v1, Eq. 6): per-mission loss pooled over every person in the mission."""
    rows = []
    for m, res in zip(missions, results):
        per_bin = agents.people_r_by_bin(m, scenario, res)
        rv = [x for v in per_bin.values() for x in v]
        if rv:
            rows.append(rv)
    L = certify.loss_matrix(rows)
    if L.shape[0] < config.N_MIN_CALIBRATION_MISSIONS_PER_BIN:
        return {"lambda": None, "n": int(L.shape[0]), "refused": "too few calibration missions"}
    if weights is not None:
        w = np.asarray([wt for wt, (m, res) in zip(weights, zip(missions, results)) if any(agents.people_r_by_bin(m, scenario, res).values())], dtype=float)
        return certify.weighted_crc(L, w, alpha)
    return certify.crc(L, alpha) if method == "crc" else certify.ltt(L, alpha)


def bin_mix_weights(cal_missions: list, test_missions: list, scenario: dict) -> np.ndarray:
    """Per calibration mission: the ratio of the test to the calibration frequency of its dominant bin."""
    pc = Counter(dominant_bin(m, scenario) for m in cal_missions)
    pt = Counter(dominant_bin(m, scenario) for m in test_missions)
    nc, nt = max(sum(pc.values()), 1), max(sum(pt.values()), 1)
    return np.asarray([(pt[dominant_bin(m, scenario)] / nt) / max(pc[dominant_bin(m, scenario)] / nc, 1e-9) for m in cal_missions], dtype=float)


def cleared_with_global(mission: dict, scenario: dict, result: dict, lam: float | None) -> np.ndarray:
    rv = result["r_final"].astype(float)
    blocked = result["candidate"] | mission["refused"]
    if lam is None:
        return np.zeros(rv.size, dtype=bool)
    return ~blocked & (rv <= lam)


def drift_cells(mission: dict, bi: int) -> np.ndarray:
    """The cells a drift check may use in flight (amendment 14): the bin's cells the scout did not report. Whether a
    cell holds a person is not consulted; the few unflagged cells with a person move the distance by at most their
    share of the tested cells."""
    return (mission["bins"] == bi) & ~mission["candidate"]


def drift_refusals(mission: dict, scenario: dict, cal_pools: dict) -> dict:
    """The in-flight drift check per bin of one mission: {bin: drift_check result}."""
    out = {}
    for bi, b in enumerate(scenario["scout_bins"]):
        mask = drift_cells(mission, bi)
        neg = cal_pools.get(scenario["scout_model"], {}).get(b, {}).get("negatives", [])
        out[b] = certify.drift_check(mission["s"][mask], neg)
    return out


def apply_refusals(cleared: np.ndarray, mission: dict, scenario: dict, refusals: dict) -> np.ndarray:
    out = cleared.copy()
    for bi, b in enumerate(scenario["scout_bins"]):
        if refusals.get(b, {}).get("refused"):
            out[mission["bins"] == bi] = False
    return out


# ------------------------------------------------------------------------------- flight-level drift threshold (amendment 13)
def negatives_by_flight(index: dict, scores: dict, splits: dict, split: str = "development", model: str = "scout_rgb") -> dict:
    """{bin: {flight: sorted empty-frame scores}} of one split: the same false-alarm scores as the negative pools,
    kept per flight (the split unit) so that ordinary flight-to-flight variation can be measured."""
    import detector
    out = {}
    for (ds, m), cache in scores.items():
        if m != model:
            continue
        for r in index.get(ds, []):
            dets = cache.get(r["image_id"])
            if dets is None or splits.get(pools.video_group(r)) != split:
                continue
            out.setdefault(pools.bin_key(pools.bin_of(r)), {}).setdefault(pools.video_group(r), []).append(detector.false_alarm_score(r["boxes"], dets))
    return {b: {f: np.sort(np.asarray(v, dtype=float)) for f, v in d.items()} for b, d in out.items()}


def flight_drift_thresholds(by_flight: dict, bins: list, sizes=None, n_splits: int | None = None, quantile: float | None = None,
                            seed: int | None = None) -> dict:
    """Per bin, the Kolmogorov-Smirnov distance that ordinary flight-to-flight variation produces (amendment 13).
    The development flights of the bin are split at random into two halves; one half pooled stands for the
    calibration pool, a mission's empty cells are n draws with replacement from the other half; the distance between
    the two is recorded for each n in `sizes` and each split. The threshold at n is the `quantile` of those
    distances, so a mission whose empty cells sit farther from the calibration pool than that share of ordinary
    flights is refused. Between tabulated sizes the threshold is interpolated linearly in 1 / sqrt(n)."""
    from scipy.stats import ks_2samp
    sizes = config.DRIFT_FLIGHT_SIZES if sizes is None else tuple(sizes)
    n_splits = config.DRIFT_FLIGHT_SPLITS if n_splits is None else n_splits
    quantile = config.DRIFT_FLIGHT_QUANTILE if quantile is None else quantile
    rng = np.random.default_rng(config.NS_SHIFT + 1300 if seed is None else seed)
    out = {}
    for b in bins:
        flights = [f for f, v in (by_flight.get(b) or {}).items() if v.size >= config.DRIFT_MIN_CELLS]
        if len(flights) < 2:
            out[b] = {"sizes": list(sizes), "threshold": None, "n_flights": len(flights), "n_splits": 0, "quantile": quantile,
                      "reason": "fewer than two development flights with enough empty frames"}
            continue
        stats = np.zeros((n_splits, len(sizes)))
        for k in range(n_splits):
            perm = list(rng.permutation(flights))
            half = max(1, len(perm) // 2)
            pool_a = np.concatenate([by_flight[b][f] for f in perm[:half]])
            pool_b = np.concatenate([by_flight[b][f] for f in perm[half:]])
            tau = estimate.quantile_threshold(np.sort(pool_a), config.FA_TARGET)    # a mission's tested empties are its non-candidates
            for j, n in enumerate(sizes):
                sample = rng.choice(pool_b, size=int(n * 1.5) + 10, replace=True)
                sample = sample[sample < tau][:int(n)]
                stats[k, j] = ks_2samp(sample, pool_a).statistic
        out[b] = {"sizes": list(sizes), "threshold": [float(x) for x in np.quantile(stats, quantile, axis=0)], "n_flights": len(flights),
                  "n_splits": n_splits, "quantile": quantile, "median_distance": [float(x) for x in np.median(stats, axis=0)]}
    return out


def flight_threshold_at(entry: dict, n: int) -> float | None:
    """The tabulated threshold interpolated at n empty cells (linear in 1 / sqrt(n), clamped to the tabulated range)."""
    if not entry or entry.get("threshold") is None:
        return None
    sizes = np.asarray(entry["sizes"], dtype=float); thr = np.asarray(entry["threshold"], dtype=float)
    x = 1.0 / np.sqrt(sizes); xn = 1.0 / np.sqrt(max(float(n), 1.0))
    order = np.argsort(x)
    return float(np.interp(xn, x[order], thr[order]))


def drift_check_flight(empty_scores, pool_negatives, entry: dict) -> dict:
    """The drift check with the flight-level threshold: refuses the bin when the mission's empty cells sit farther
    from the calibration pool than ordinary flights do."""
    from scipy.stats import ks_2samp
    a, b = np.asarray(empty_scores, dtype=float), np.asarray(pool_negatives, dtype=float)
    if a.size < config.DRIFT_MIN_CELLS or b.size < config.DRIFT_MIN_CELLS:
        return {"stat": None, "threshold": None, "refused": False, "n": int(a.size), "reason": "too few cells to test"}
    thr = flight_threshold_at(entry, a.size)
    if thr is None:
        return {"stat": None, "threshold": None, "refused": False, "n": int(a.size), "reason": "no flight-level threshold for this bin"}
    stat = float(ks_2samp(a, b).statistic)
    return {"stat": stat, "threshold": float(thr), "refused": bool(stat > thr), "n": int(a.size)}


def drift_refusals_flight(mission: dict, scenario: dict, cal_pools: dict, thresholds: dict) -> dict:
    """The flight-level drift check per bin of one mission (the counterpart of drift_refusals)."""
    out = {}
    for bi, b in enumerate(scenario["scout_bins"]):
        mask = drift_cells(mission, bi)
        neg = cal_pools.get(scenario["scout_model"], {}).get(b, {}).get("negatives", [])
        out[b] = drift_check_flight(mission["s"][mask], neg, thresholds.get(b, {}))
    return out


def ordering_quality(missions: list, model, scenario: dict, logistic: dict) -> dict:
    """Ablation of the estimate: how well the statistic ranks present against empty non-candidate cells (area under
    the ROC curve), for the evidence ratio in use (amendment 9), the miss curve of amendment 2.3 and the logistic
    fit of B4."""
    from scipy.stats import rankdata
    out = {}
    for name in ("evidence", "miss_curve", "logistic"):
        scores, labels = [], []
        for m in missions:
            keep = ~m["candidate"] & ~m["refused"]
            if name == "evidence":
                r = m["r"][keep]
            elif name == "miss_curve":
                r = np.zeros(int(keep.sum()))
                for bi, b in enumerate(scenario["scout_bins"]):
                    sel = (m["bins"][keep] == bi)
                    r[sel] = model.m_array(scenario["scout_model"], b, m["s"][keep][sel])
            else:
                r = np.zeros(int(keep.sum()))
                for bi, b in enumerate(scenario["scout_bins"]):
                    a, c0 = logistic[b]
                    sel = (m["bins"][keep] == bi)
                    r[sel] = 1.0 / (1.0 + np.exp(-(a * m["s"][keep][sel] + c0)))
            scores.append(r); labels.append(m["present"][keep])
        s = np.concatenate(scores); y = np.concatenate(labels)
        if y.sum() == 0 or (~y).sum() == 0:
            out[name] = None; continue
        ranks = rankdata(s)
        auc = (ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
        out[name] = float(auc)
    return out
