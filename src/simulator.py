"""Mission simulator (plan v1, Section 5.3; amendment 2.2, 2.4, 2.9).

A mission is a grid of cells. Each cell carries a bin (the scout's altitude band and the cell's light band), a presence
flag, a scout score drawn from the pool of that bin and split (a positive-pool score where a person is present, a
negative-pool score where the cell is empty) and the clearance statistic r = m_b(s) from the development miss model.
People are placed by a prior (uniform or clustered); their number per mission is fixed by the profile. A scenario fixes
which pools the mission draws from: a scout bin family (one altitude band, several light bands) and the verifier that
can take second looks (thermal at the same place, or the RGB scout at a lower altitude band), with the paired pool
that joins them. Missions are deterministic in (scenario, split, profile, prior, seed). Batches are stored as npz
files under data/missions/ so later notebooks reuse them."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from collections import Counter

import config
import estimate


# ------------------------------------------------------------------------------------------------------ scenarios
def _light_bins_for(pools: dict, model: str, alt: str, n_min: int, splits=("development", "calibration")) -> list:
    """Light band values whose scout bin has at least n_min positives in every listed split."""
    out = []
    lights = set()
    for split in splits:
        for b in pools.get(model, {}).get(split, {}):
            mod, a, l = b.split("|")
            if a == alt:
                lights.add(l)
    for l in sorted(lights, key=lambda x: (x == "None", x)):
        b = f"rgb|{alt}|{l}"
        if all(len(pools.get(model, {}).get(split, {}).get(b, {"positives": []})["positives"]) >= n_min for split in splits):
            out.append(l)
    return out


def scenarios_from_pools(pools: dict, pairs: list, bands: dict, n_min: int | None = None) -> list:
    """One scenario per usable scout altitude band: the highest recorded band with enough positives (sea-type data
    with telemetry) and the unrecorded band (land data without telemetry). The verifier is the thermal detector at the
    same place when RGB-thermal pairs exist for that band, else the RGB scout at the lowest recorded band when
    high-low pairs exist, else none (scout-only scenario)."""
    n_min = config.N_MIN_POSITIVES_PER_BIN if n_min is None else n_min
    pair_keys = {(p["kind"], p["scout_bin"], p["verifier_bin"]) for p in pairs}
    out = []
    alts = []
    if bands.get("scout_band") is not None:
        alts.append(str(bands["scout_band"]))
    if any(b.split("|")[1] == "None" for b in pools.get("scout_rgb", {}).get("development", {})):
        alts.append("None")
    for alt in alts:
        lights = _light_bins_for(pools, "scout_rgb", alt, n_min)
        if not lights:
            continue
        sc = {"name": f"scout_alt_{alt}", "scout_model": "scout_rgb", "scout_alt": None if alt == "None" else int(alt),
              "light_bins": lights, "scout_bins": [f"rgb|{alt}|{l}" for l in lights],
              "verifier_model": None, "verifier_alt": None, "kind": None, "verifier_bin_of": {}, "k_frames": 1}
        thermal = [(l, vb) for l in lights for vb in sorted({k[2] for k in pair_keys if k[0] == "rgb_thermal" and k[1] == f"rgb|{alt}|{l}"})]
        low = bands.get("verifier_band")
        if thermal:
            sc.update({"verifier_model": "verifier_thermal", "kind": "rgb_thermal",
                       "verifier_bin_of": {f"rgb|{alt}|{l}": vb for l, vb in thermal}, "k_frames": 1})
        elif low is not None and alt != "None" and int(alt) != low and any(k[0] == "high_low" and k[1].startswith(f"rgb|{alt}|") for k in pair_keys):
            sc.update({"verifier_model": "scout_rgb", "verifier_alt": int(low), "kind": "high_low",
                       "verifier_bin_of": {f"rgb|{alt}|{l}": f"rgb|{low}|{l}" for l in lights},
                       "k_frames": estimate.frames_per_cell(int(alt), int(low))})
        out.append(sc)
    return out


def same_camera_scenarios(scenarios: list, pairs: list, gap: int | None = None, n_min: int | None = None) -> list:
    """Amendment 13: for each scenario, a copy whose second look is the scout camera itself at the same altitude and
    light (verifier bin = scout bin, one frame), built where the same-camera pairs of the chosen gap hold at least
    n_min people pairs on the development split for every scout bin. The base scenario's missions are reused as they
    are (the scout pass is unchanged; only the second look differs), so a derived scenario carries 'base'."""
    gap = config.SAME_CAMERA_GAP if gap is None else gap
    n_min = config.N_MIN_PAIRS_PER_CELL if n_min is None else n_min
    kind = f"rgb_rgb_g{gap}"
    counts = Counter((p["scout_bin"]) for p in pairs if p["kind"] == kind and p["split"] == "development" and not p.get("empty"))
    out = []
    for sc in scenarios:
        if any(counts.get(b, 0) < n_min for b in sc["scout_bins"]):
            continue
        d = dict(sc)
        d.update({"name": f"{sc['name']}_same_camera", "base": sc["name"], "verifier_model": sc["scout_model"], "verifier_alt": sc["scout_alt"],
                  "kind": kind, "verifier_bin_of": {b: b for b in sc["scout_bins"]}, "k_frames": 1, "same_camera_gap": gap})
        out.append(d)
    return out


def attach_levels(scenarios: list, path: Path | None = None) -> list:
    """Reads the development levels written by notebook 03 (reports/03_levels.json) into each scenario as
    scenario['lambda0']: the scout-only CRC level at LAMBDA_0_ALPHA on the development missions, the smallest over
    the scenario's bins. The allocation uses it as the resolution level; the certificate uses lambda hat."""
    path = (config.REPORTS / "03_levels.json") if path is None else path
    levels = json.loads(path.read_text()) if path.exists() else {}
    for sc in scenarios:
        sc["lambda0"] = levels.get(sc["name"], {}).get("lambda0")
    return scenarios


def restatistic(mission: dict, model: estimate.MissModel, scenario: dict, kind: str) -> dict:
    """A copy of the mission with the scout statistic replaced: 'miss_curve' is the ordering of amendment 2.3 (the
    ablation of amendment 9), 'evidence' the ordering in use."""
    m = dict(mission)
    r = np.ones(mission["s"].size, dtype=float)
    for bi, b in enumerate(scenario["scout_bins"]):
        mask = mission["bins"] == bi
        if not mask.any():
            continue
        if kind == "miss_curve":
            r[mask] = model.m_array(scenario["scout_model"], b, mission["s"][mask])
        else:
            r[mask] = model.evidence_array(scenario["scout_model"], b, mission["s"][mask])
    m["r"] = r
    return m


# -------------------------------------------------------------------------------------------------------- missions
def _seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16)


def prior_map(rng: np.random.Generator, shape, kind: str, k: int, centre=None) -> np.ndarray:
    """Presence prior pi_c summing to k: flat, or a Gaussian blob around a random centre (sigma = a tenth of the side)."""
    h, w = shape
    if kind == "uniform":
        return np.full((h, w), k / (h * w), dtype=float)
    cy, cx = (rng.uniform(0, h), rng.uniform(0, w)) if centre is None else centre
    yy, xx = np.mgrid[0:h, 0:w]
    sig = max(2.0, 0.1 * max(h, w))
    dens = np.exp(-((yy + 0.5 - cy) ** 2 + (xx + 0.5 - cx) ** 2) / (2 * sig ** 2))
    dens = dens / dens.sum() * k
    return np.clip(dens, 1e-6, 0.95)


def make_mission(model: estimate.MissModel, pools: dict, scenario: dict, split: str, profile: int, prior_kind: str,
                 seed: int, grid=None, wrong_prior: bool = False, light_weights=None, pool_swap: dict | None = None) -> dict:
    """One mission as arrays over the grid (row-major). Scores are drawn from the pools of `split`; the statistic r
    (the evidence ratio of amendment 9) and the candidate thresholds come from the development model."""
    grid = config.GRID if grid is None else grid
    h, w = grid
    n = h * w
    rng = np.random.default_rng(_seed("mission", scenario["name"], split, profile, prior_kind, seed))
    sbins = scenario["scout_bins"]
    # mission light band from the development positive counts, with a blob of a neighbouring band (within-mission variation)
    weights = np.asarray([model.n_positives(scenario["scout_model"], b) for b in sbins], dtype=float) if light_weights is None else np.asarray(light_weights, dtype=float)
    weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(sbins), 1.0 / len(sbins))
    main = int(rng.choice(len(sbins), p=weights))
    bin_idx = np.full(n, main, dtype=np.int16)
    if len(sbins) > 1:
        alt_bin = main + (1 if main + 1 < len(sbins) else -1)
        bh, bw = max(1, int(h * rng.uniform(0.2, 0.4))), max(1, int(w * rng.uniform(0.2, 0.4)))
        y0, x0 = int(rng.integers(0, h - bh + 1)), int(rng.integers(0, w - bw + 1))
        blob = np.zeros((h, w), dtype=bool); blob[y0:y0 + bh, x0:x0 + bw] = True
        bin_idx[blob.ravel()] = alt_bin
    # people
    pi = prior_map(rng, (h, w), prior_kind, profile)
    place = pi.ravel() / pi.sum()
    present = np.zeros(n, dtype=bool)
    present[rng.choice(n, size=min(profile, n), replace=False, p=place)] = True
    if wrong_prior:                                      # ablation: the prior given to the planner is shifted by half the grid
        pi = np.roll(pi, (h // 2, w // 2), axis=(0, 1))
    # scores from the split's pools
    s = np.zeros(n, dtype=float)
    r = np.ones(n, dtype=float)
    cand = np.zeros(n, dtype=bool)
    refused = np.zeros(n, dtype=bool)
    for bi, b in enumerate(sbins):
        mask = bin_idx == bi
        if not mask.any():
            continue
        cell = pools.get(scenario["scout_model"], {}).get(split, {}).get((pool_swap or {}).get(b, b))   # pool_swap: within-bin drift injection
        if cell is None or not cell["positives"] or not cell["negatives"]:
            refused[mask] = True
            continue
        pos, neg = np.asarray(cell["positives"], dtype=float), np.asarray(cell["negatives"], dtype=float)
        pm, em = mask & present, mask & ~present
        s[pm] = rng.choice(pos, size=int(pm.sum()), replace=True)
        s[em] = rng.choice(neg, size=int(em.sum()), replace=True)
        r[mask] = model.evidence_array(scenario["scout_model"], b, s[mask])        # amendment 9: evidence ratio
        cand[mask] = s[mask] >= model.candidate_threshold(scenario["scout_model"], b)
    return {"scenario": scenario["name"], "split": split, "profile": int(profile), "prior": prior_kind, "seed": int(seed),
            "grid": [h, w], "bins": bin_idx, "present": present, "s": s, "r": r, "candidate": cand, "refused": refused,
            "pi": pi.ravel().astype(np.float32)}


def make_batch(model, pools, scenario, split, n_missions: int, seed_ns: int, prior_kinds=None, profiles=None, grid=None,
               wrong_prior: bool = False, light_weights=None, pool_swap: dict | None = None) -> list:
    """n_missions missions cycling over the people profiles and prior kinds, seeds seed_ns + i. light_weights shifts the
    mission light-band mix (bin-mix shift); pool_swap draws a bin's scores from another bin's pool (within-bin drift)."""
    prior_kinds = config.PRIOR_KINDS if prior_kinds is None else prior_kinds
    profiles = config.PEOPLE_PROFILES if profiles is None else profiles
    out = []
    for i in range(n_missions):
        out.append(make_mission(model, pools, scenario, split, profiles[i % len(profiles)], prior_kinds[(i // len(profiles)) % len(prior_kinds)],
                                seed_ns + i, grid, wrong_prior, light_weights, pool_swap))
    return out


# -------------------------------------------------------------------------------------------- per-person statistics
def people_r_by_bin(mission: dict, scenario: dict, r_key: str = "r") -> dict:
    """{scout bin key: [r of each present person in that bin]} with candidates (reported, never cleared) and refused
    cells (never cleared) carrying +inf so they count as present but never as missed."""
    out = {}
    rv = mission[r_key].astype(float).copy()
    rv[mission["candidate"] | mission["refused"]] = np.inf
    for bi, b in enumerate(scenario["scout_bins"]):
        mask = (mission["bins"] == bi) & mission["present"]
        if mask.any():
            out[b] = rv[mask].tolist()
    return out


def clearance_summary(mission: dict, scenario: dict, lam_by_bin: dict, r_key: str = "r") -> dict:
    """At the chosen levels: the share of cells cleared, the share of present people missed, candidates, refused."""
    rv = mission[r_key].astype(float)
    cleared = np.zeros(rv.size, dtype=bool)
    for bi, b in enumerate(scenario["scout_bins"]):
        lam = lam_by_bin.get(b)
        mask = (mission["bins"] == bi) & ~mission["candidate"] & ~mission["refused"]
        if lam is not None:
            cleared[mask] = rv[mask] <= lam
    k = int(mission["present"].sum())
    return {"cleared_frac": float(cleared.mean()), "missed_frac": float((cleared & mission["present"]).sum() / max(k, 1)),
            "candidates": int(mission["candidate"].sum()), "refused_frac": float(mission["refused"].mean()),
            "uncleared_frac": float((~cleared & ~mission["candidate"]).mean()), "people": k}


# ---------------------------------------------------------------------------------------------------------- storage
def missions_dir() -> Path:
    d = config.DATA / "missions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_batch(name: str, missions: list) -> Path:
    p = missions_dir() / f"{name}.npz"
    meta = [{k: m[k] for k in ("scenario", "split", "profile", "prior", "seed", "grid")} for m in missions]
    arrays = {}
    for key in ("bins", "present", "s", "r", "candidate", "refused", "pi"):
        arrays[key] = np.stack([m[key] for m in missions]) if missions else np.zeros((0, 0))
    np.savez_compressed(p, meta=json.dumps(meta), **arrays)
    return p


def load_batch(name: str) -> list | None:
    p = missions_dir() / f"{name}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    keys = ("bins", "present", "s", "r", "candidate", "refused", "pi")
    arrays = {key: z[key] for key in keys}            # read each array once: z[key] re-reads the file on every access,
    out = []                                          # and a slice of that fresh copy would keep the whole copy alive
    for i, m in enumerate(meta):
        m = dict(m)
        for key in keys:
            m[key] = arrays[key][i].copy()
        out.append(m)
    return out
