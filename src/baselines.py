"""Baselines B0 to B7 (plan v1, Section 5.4) and the certification of any policy.

Certified policies (SweepBound, the independence ablation, greedy revisit B6, the exact allocator B7, the single-UAV
planner B5, scout-only, the low-altitude lawnmower B2) get one lambda per bin from calibration missions run through
the same policy; the final clearance is r <= lambda_hat. The uncalibrated baselines clear by fixed rules: B0 visited
means cleared (no detection at a fixed confidence), B1 Bayesian search with an assumed probability of detection
(constant, or a table by altitude band), B3 high survey plus low verification at fixed thresholds, B4 a Platt-type
logistic miss estimate used at the nominal level alpha without conformal adjustment."""
from __future__ import annotations

import numpy as np

import agents
import certify
import config
import estimate

CERTIFIED = ("sweepbound", "independent", "greedy_lowest", "exact", "single_uav", "second_pass", "scout_only", "low_lawnmower")
FIXED_RULE = ("b0_visited", "b1_assumed_pod", "b1_pod_table", "b3_fixed", "b4_platt", "b1_two_look_pod", "b4_platt_product")
LABELS = {"sweepbound": "SweepBound", "scout_only": "Scout-only certificate", "independent": "Independence ablation",
          "second_pass": "Second pass by score, no paired model (C2 comparator)", "sweepbound_drop": "SweepBound, one verifier lost",
          "greedy_lowest": "B6 greedy lowest score", "exact": "B7 exact allocator", "single_uav": "B5 single-UAV certified planner",
          "low_lawnmower": "B2 low-altitude lawnmower", "b0_visited": "B0 visited means cleared", "b1_assumed_pod": "B1 assumed POD 0.8",
          "b1_pod_table": "B1 POD table by altitude", "b3_fixed": "B3 high survey, low verification, fixed thresholds",
          "b4_platt": "B4 Platt-type estimate, no guarantee",
          "b1_two_look_pod": "B1 with the second look as an independent POD",
          "b4_platt_product": "B4 with the second look as an independent estimate"}


# -------------------------------------------------------------------------------------------- B2: low lawnmower
def low_lawnmower(mission: dict, scenario: dict, model: estimate.MissModel, pools_split: dict, rng: np.random.Generator,
                  total_seconds: float) -> dict:
    """Every cell is flown at the verifier's altitude in lawnmower order until the flight time is spent; a covered
    cell gets a verifier look (marginal pool for a present person: no scout look to condition on). Same output shape
    as agents.run_mission so that the certificate code applies unchanged."""
    n = mission["s"].size
    k = max(1, scenario.get("k_frames", 1))
    per_cell = k * config.VERIFIER_DWELL_S
    n_cover = int(min(n, total_seconds // per_cell))
    r_final = np.ones(n, dtype=float); v = np.full(n, np.nan); relooked = np.zeros(n, dtype=bool); found = np.zeros(n, dtype=bool)
    candidate = np.zeros(n, dtype=bool)
    order = np.arange(n)
    vmodel = scenario["verifier_model"]
    for c in order[:n_cover]:
        sb = scenario["scout_bins"][int(mission["bins"][c])]; vb = scenario["verifier_bin_of"].get(sb)
        if vb is None or mission["refused"][c]:
            continue
        tau_v = model.candidate_threshold(vmodel, vb)
        if mission["present"][c]:
            pos = pools_split.get(vmodel, {}).get(vb, {}).get("positives") or [0.0]
            vs = float(rng.choice(np.asarray(pos, dtype=float)))
        else:
            neg = pools_split.get(vmodel, {}).get(vb, {}).get("negatives") or [0.0]
            vs = float(rng.choice(np.asarray(neg, dtype=float), size=k).max())
        v[c] = vs; relooked[c] = True; r_final[c] = model.m(vmodel, vb, vs)
        if vs >= tau_v:
            candidate[c] = True; found[c] = bool(mission["present"][c])
    acc = {"policy": "low_lawnmower", "scout_seconds": 0.0, "verifier_seconds": n_cover * per_cell, "looks": n_cover,
           "empty_looks": int((~mission["present"][order[:n_cover]]).sum()), "candidate_looks": 0, "messages": 0, "broadcast_messages": 0,
           "rounds": 0, "dropped": None, "returned_cells": 0, "covered_frac": n_cover / n}
    return {"r_final": r_final, "v": v, "relooked": relooked, "found": found, "candidate": candidate, "accounting": acc}


# ----------------------------------------------------------------------------------------------- fixed rules
def platt_fit(model: estimate.MissModel, scout_model: str, b: str) -> tuple:
    """Logistic fit of the miss curve m_b(s) on the development positives: a parametric estimate of the share of
    present people at or below a score (B4). Returns (a, c) with m(s) ~ sigmoid(a * s + c)."""
    pos = model.pos.get((scout_model, b), np.zeros(0))
    if pos.size < 5:
        return (0.0, 10.0)
    xs = np.linspace(0, 1, 101)
    ys = np.clip(np.searchsorted(pos, xs, side="right") / pos.size, 1e-3, 1 - 1e-3)
    logit = np.log(ys / (1 - ys))
    A = np.stack([xs, np.ones_like(xs)], axis=1)
    coef, *_ = np.linalg.lstsq(A, logit, rcond=None)
    return (float(coef[0]), float(coef[1]))


def fixed_rule_clear(policy: str, mission: dict, scenario: dict, result: dict, alpha: float, model: estimate.MissModel,
                     platt: dict | None = None) -> np.ndarray:
    """Cleared mask of an uncalibrated baseline."""
    s = mission["s"]; blocked = result["candidate"] | mission["refused"]
    n = s.size
    if policy == "b0_visited":
        return ~blocked & (s < config.B0_CONFIDENCE)
    if policy in ("b1_assumed_pod", "b1_pod_table"):
        pod = config.ASSUMED_POD
        if policy == "b1_pod_table" and scenario["scout_alt"] is not None:
            pod = config.ASSUMED_POD_BY_BAND[min(scenario["scout_alt"], len(config.ASSUMED_POD_BY_BAND) - 1)]
        poc = mission["pi"].astype(float) * (1 - pod)                 # residual probability of containment after one look
        poc = np.where(blocked, np.inf, poc)
        order = np.argsort(poc)
        budget = alpha * float(mission["pi"].sum())
        cum = np.cumsum(poc[order])
        cleared = np.zeros(n, dtype=bool)
        ok = order[np.isfinite(cum) & (cum <= budget)]
        cleared[ok] = True
        return cleared
    if policy == "b3_fixed":
        v = result["v"]
        not_relooked = ~result["relooked"]
        return ~blocked & ((not_relooked & (s < config.B0_CONFIDENCE)) | (result["relooked"] & (np.nan_to_num(v, nan=1.0) < config.B3_CLEAR_CONFIDENCE)))
    if policy == "b4_platt":
        cleared = np.zeros(n, dtype=bool)
        for bi, b in enumerate(scenario["scout_bins"]):
            a, c0 = (platt or {}).get(b, platt_fit(model, scenario["scout_model"], b))
            est = 1.0 / (1.0 + np.exp(-(a * s + c0)))
            cleared |= (mission["bins"] == bi) & ~blocked & (est <= alpha)
        return cleared
    # amendment 13: the two uncalibrated rules extended to a second look treated as independent of the first, on the
    # look pattern of the SweepBound run (result['relooked'], result['v'])
    if policy == "b1_two_look_pod":
        pod = config.ASSUMED_POD
        looks = 1 + result["relooked"].astype(int)
        poc = mission["pi"].astype(float) * (1 - pod) ** looks        # residual probability of containment after independent looks
        poc = np.where(blocked, np.inf, poc)
        order = np.argsort(poc)
        budget = alpha * float(mission["pi"].sum())
        cum = np.cumsum(poc[order])
        cleared = np.zeros(n, dtype=bool)
        cleared[order[np.isfinite(cum) & (cum <= budget)]] = True
        return cleared
    if policy == "b4_platt_product":
        cleared = np.zeros(n, dtype=bool)
        v = np.nan_to_num(result["v"], nan=1.0)
        for bi, b in enumerate(scenario["scout_bins"]):
            a, c0 = (platt or {}).get(b, platt_fit(model, scenario["scout_model"], b))
            est = 1.0 / (1.0 + np.exp(-(a * s + c0)))
            vb = scenario["verifier_bin_of"].get(b)
            if vb is not None:
                a2, c2 = (platt or {}).get(("verifier", b), platt_fit(model, scenario["verifier_model"], vb))
                est2 = 1.0 / (1.0 + np.exp(-(a2 * v + c2)))
                est = np.where(result["relooked"], est * est2, est)   # the two miss estimates multiplied: independence assumed
            cleared |= (mission["bins"] == bi) & ~blocked & (est <= alpha)
        return cleared
    raise ValueError(policy)


# ------------------------------------------------------------------------------------------ certification
def calibrate_policy(missions: list, results: list, scenario: dict, alpha: float, method: str = "crc") -> dict:
    """lambda_hat per scout bin from calibration missions run through a policy."""
    by_bin = {}
    for m, res in zip(missions, results):
        for b, rv in agents.people_r_by_bin(m, scenario, res).items():
            by_bin.setdefault(b, []).append(rv)
    out = {}
    for b in scenario["scout_bins"]:
        L = certify.loss_matrix(by_bin.get(b, []))
        if L.shape[0] < config.N_MIN_CALIBRATION_MISSIONS_PER_BIN:
            out[b] = {"lambda": None, "n": int(L.shape[0]), "refused": "too few calibration missions"}
            continue
        out[b] = certify.crc(L, alpha) if method == "crc" else certify.ltt(L, alpha)
    return out


def evaluate(missions: list, results: list, scenario: dict, cleared_masks: list) -> dict:
    """Mean metrics over missions with people, plus a bootstrap interval on the missed fraction."""
    rows = []
    for m, res, cleared in zip(missions, results, cleared_masks):
        k = int(m["present"].sum())
        if k == 0:
            continue
        acc = res["accounting"]
        rows.append({"missed": float((cleared & m["present"]).sum() / k), "cleared": float(cleared.mean()),
                     "uncleared": float((~cleared & ~res["candidate"]).mean()), "found": float((res["found"] & m["present"]).sum() / k),
                     "flight": acc["scout_seconds"] + acc["verifier_seconds"], "verifier": acc["verifier_seconds"],
                     "looks": acc["looks"], "empty_looks": acc["empty_looks"], "messages": acc["messages"],
                     "broadcast": acc["broadcast_messages"], "candidates": int(res["candidate"].sum())})
    if not rows:
        return {"n": 0}
    arr = {k: np.asarray([r[k] for r in rows], dtype=float) for k in rows[0]}
    rng = np.random.default_rng(config.NS_DEV + 3)
    boots = [arr["missed"][rng.integers(0, len(rows), len(rows))].mean() for _ in range(500)]
    out = {k: float(v.mean()) for k, v in arr.items()}
    out.update({"n": len(rows), "missed_lo": float(np.percentile(boots, 2.5)), "missed_hi": float(np.percentile(boots, 97.5)),
                "missed_se": float(arr["missed"].std(ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else None,
                "verifier_load": float(arr["empty_looks"].sum() / max(arr["looks"].sum(), 1))})
    return out


def cleared_at(mission: dict, scenario: dict, result: dict, lam_by_bin: dict) -> np.ndarray:
    rv = result["r_final"].astype(float)
    blocked = result["candidate"] | mission["refused"]
    cleared = np.zeros(rv.size, dtype=bool)
    for bi, b in enumerate(scenario["scout_bins"]):
        lam = (lam_by_bin.get(b) or {}).get("lambda") if isinstance(lam_by_bin.get(b), dict) else lam_by_bin.get(b)
        mask = (mission["bins"] == bi) & ~blocked
        if lam is not None:
            cleared[mask] = rv[mask] <= lam
    return cleared


# --------------------------------------------------------------------------------------------- batch helpers
POLICY_RUN = {"b0_visited": "scout_only", "b1_assumed_pod": "scout_only", "b1_pod_table": "scout_only", "b4_platt": "scout_only",
              "b3_fixed": "fixed_threshold", "b1_two_look_pod": "sweepbound", "b4_platt_product": "sweepbound"}


_CTX = {}


def _run_one(args):
    i, policy, drop_agent, total_seconds, n_verifiers, budget, seed, cell_scale = args
    m, scenario, model, pools_split, lam0, table = _CTX["missions"][i], _CTX["scenario"], _CTX["model"], _CTX["pools_split"], _CTX["lam0"], _CTX["table"]
    rng = np.random.default_rng(seed + i)
    if policy == "low_lawnmower":
        return low_lawnmower(m, scenario, model, pools_split, rng, total_seconds or 0.0)
    return agents.run_mission(m, scenario, model, pools_split, POLICY_RUN.get(policy, policy), lam0, table, rng, drop_agent=drop_agent,
                              n_verifiers=n_verifiers, budget=budget, cell_scale=cell_scale)


def run_batch(missions: list, scenario: dict, model: estimate.MissModel, pools_split: dict, policy: str, lam0: float, table: dict | None,
              seed: int, drop_agent: bool = False, total_seconds: float | None = None, n_verifiers: int | None = None,
              budget: float | None = None, workers: int | None = None, cell_scale: float = 1.0) -> list:
    """Runs one policy over a batch of missions, mission i seeded by seed + i so that the result does not depend on the
    number of worker processes. Fixed-rule baselines reuse the scout-only or B3 look pattern."""
    import os
    _CTX.update({"missions": missions, "scenario": scenario, "model": model, "pools_split": pools_split, "lam0": lam0, "table": table})
    jobs = [(i, policy, drop_agent, total_seconds, n_verifiers, budget, seed, cell_scale) for i in range(len(missions))]
    workers = (os.cpu_count() or 1) if workers is None else workers
    if workers <= 1 or len(missions) < 64:
        return [_run_one(j) for j in jobs]
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=workers) as pool:
        return pool.map(_run_one, jobs, chunksize=max(1, len(jobs) // (workers * 4)))


def assess(policy: str, scenario: dict, alpha: float, model: estimate.MissModel, cal: tuple, ev: tuple, method: str = "crc") -> dict:
    """Certified policies: lambda per bin from cal = (missions, results), then evaluation on ev = (missions, results).
    Fixed-rule baselines: the rule at the nominal alpha on ev. Returns the evaluation metrics and the levels used."""
    if policy in CERTIFIED:
        lam = calibrate_policy(cal[0], cal[1], scenario, alpha, method)
        cleared = [cleared_at(m, scenario, r, lam) for m, r in zip(ev[0], ev[1])]
    else:
        platt = {b: platt_fit(model, scenario["scout_model"], b) for b in scenario["scout_bins"]} if policy in ("b4_platt", "b4_platt_product") else None
        if policy == "b4_platt_product":
            platt.update({("verifier", b): platt_fit(model, scenario["verifier_model"], scenario["verifier_bin_of"][b]) for b in scenario["scout_bins"] if b in scenario["verifier_bin_of"]})
        lam = {}
        cleared = [fixed_rule_clear(policy, m, scenario, r, alpha, model, platt) for m, r in zip(ev[0], ev[1])]
    out = evaluate(ev[0], ev[1], scenario, cleared)
    out["lambda"] = {b: (v.get("lambda") if isinstance(v, dict) else v) for b, v in lam.items()}
    out["refused_bins"] = [b for b, v in lam.items() if isinstance(v, dict) and v.get("lambda") is None] if policy in CERTIFIED else []
    return out


def per_bin_missed(policy: str, scenario: dict, missions: list, results: list, cleared_masks: list) -> dict:
    """Missed fraction per scout bin (people in that bin), with counts."""
    out = {}
    for bi, b in enumerate(scenario["scout_bins"]):
        per = []
        for m, res, cleared in zip(missions, results, cleared_masks):
            mask = (m["bins"] == bi) & m["present"]
            if mask.any():
                per.append(float((cleared & mask).sum() / mask.sum()))
        if per:
            per = np.asarray(per)
            out[b] = {"missed": float(per.mean()), "n": int(per.size), "se": float(per.std(ddof=1) / np.sqrt(per.size)) if per.size > 1 else None}
    return out


# --------------------------------------------------------------------------------------------- result storage
def results_dir():
    d = config.DATA / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_results(name: str, results: list):
    import json
    p = results_dir() / f"{name}.npz"
    arrays = {k: np.stack([r[k] for r in results]) for k in ("r_final", "v", "relooked", "found", "candidate")} if results else {}
    np.savez_compressed(p, accounting=json.dumps([r["accounting"] for r in results]), **arrays)
    return p


def load_results(name: str, n_expected: int | None = None):
    import json
    p = results_dir() / f"{name}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    acc = json.loads(str(z["accounting"]))
    if n_expected is not None and len(acc) != n_expected:
        return None
    keys = ("r_final", "v", "relooked", "found", "candidate")
    arrays = {key: z[key] for key in keys}            # read each array once (see simulator.load_batch)
    return [{**{key: arrays[key][i].copy() for key in keys}, "accounting": acc[i]} for i in range(len(acc))]
