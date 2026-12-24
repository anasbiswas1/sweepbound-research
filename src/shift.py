"""Shift handling and ablation helpers (plan v1, Section 4.8 and 5.7; amendment 2.1 and 2.6).

Bin-mix shift: the test missions' light bands occur in different proportions from the calibration missions. The
per-bin certificate (one lambda per bin) is unaffected by construction; the single global lambda of plan v1 Eq. (6)
is the ablation that breaks, and weighted CRC with weights equal to the ratio of test to calibration bin frequencies
(both observable in flight) repairs it. Within-bin drift: the pictures no longer look like the bin's calibration
pool although telemetry still says the same bin; the in-flight drift check compares the mission's empty-cell scout
scores with the calibration negative pool of the bin and refuses the bin when they differ."""
from __future__ import annotations

from collections import Counter

import numpy as np

import agents
import certify
import config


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


def drift_refusals(mission: dict, scenario: dict, cal_pools: dict) -> dict:
    """The in-flight drift check per bin of one mission: {bin: drift_check result}."""
    out = {}
    for bi, b in enumerate(scenario["scout_bins"]):
        mask = (mission["bins"] == bi) & ~mission["present"] & ~mission["candidate"]
        neg = cal_pools.get(scenario["scout_model"], {}).get(b, {}).get("negatives", [])
        out[b] = certify.drift_check(mission["s"][mask], neg)
    return out


def apply_refusals(cleared: np.ndarray, mission: dict, scenario: dict, refusals: dict) -> np.ndarray:
    out = cleared.copy()
    for bi, b in enumerate(scenario["scout_bins"]):
        if refusals.get(b, {}).get("refused"):
            out[mission["bins"] == bi] = False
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
