"""Splits, bins and score pools (plan v1, Sections 4.2 and 5.3; amendment 2).

From the image index and the score caches this module builds, per split and per bin:
  positives  one matched detector score per annotated person (0 when nothing overlapped the person)
  negatives  one false-alarm score per image: the highest detection that overlaps no person
  pairs      the same person seen by a scout look and a verifier look (WiSARD RGB and thermal at the same instant;
             tracked people seen at a higher and a lower altitude band in the same video)
and the prior-free miss curve of every bin, m_b(s) = P(S <= s | a person is present, b), as an empirical CDF.
Nothing here uses a presence prior. Pools live in data/pools/ (gitignored, rebuilt from the index and caches)."""
from __future__ import annotations

import json
import random

import numpy as np
import re
from collections import Counter, defaultdict
from pathlib import Path

import config
import detector

SPLITS = ("development", "calibration", "test")


def pools_dir() -> Path:
    d = config.DATA / "pools"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------------------------------------------ grouping
_CLIP_SUFFIX = re.compile(r"^(?P<base>.+?)(?:[_\-\s]*(?:clip|part|seg|c|p)?[_\-\s]*\d{1,3})$", re.IGNORECASE)


def video_group(record: dict) -> str:
    """Split unit: the video, flight or clip family a frame comes from (amendment 2.11).
    MOBDrone clips cut from one video share a name stem; the trailing clip number is dropped."""
    ds, g = record["dataset"], record["group"]
    if ds == "mobdrone":
        m = _CLIP_SUFFIX.match(g)
        return f"{ds}:{m.group('base') if m else g}"
    return f"{ds}:{g}"


def assign_splits(index: dict, fractions: dict | None = None, seed: int | None = None) -> dict:
    """Group -> split, drawn per dataset so every dataset is present in every split."""
    fractions = fractions or config.SPLIT_FRACTIONS
    rng = random.Random(config.NS_FIXTURE if seed is None else seed)
    out = {}
    for ds, recs in sorted(index.items()):
        groups = sorted({video_group(r) for r in recs})
        rng.shuffle(groups)
        n = len(groups)
        n_dev = int(round(n * fractions["development"]))
        n_cal = int(round(n * fractions["calibration"]))
        if n >= 3:
            n_dev, n_cal = max(1, n_dev), max(1, n_cal)
            if n_dev + n_cal >= n:
                n_cal = max(1, n - n_dev - 1)
        for i, g in enumerate(groups):
            out[g] = "development" if i < n_dev else ("calibration" if i < n_dev + n_cal else "test")
    return out


# ---------------------------------------------------------------------------------------------------------- bins
def alt_band(alt):
    if alt is None:
        return None
    for i, (lo, hi) in enumerate(config.ALT_BANDS_M):
        if lo < alt <= hi or (i == 0 and alt <= hi):
            return i
    return len(config.ALT_BANDS_M) - 1 if alt > config.ALT_BANDS_M[-1][1] else None


def lum_band(lum):
    if lum is None:
        return None
    for i, (lo, hi) in enumerate(config.LUM_BANDS):
        if lo <= lum < hi:
            return i
    return len(config.LUM_BANDS) - 1


def tod_band(tod):
    if not tod:
        return None
    t = str(tod).lower()
    for k in ("night", "dusk", "dawn", "day"):
        if k in t:
            return k
    return t


def bin_of(record: dict) -> tuple:
    """(modality, altitude band or None, light band): light is the luminance band for RGB and the time-of-day tag
    for thermal (luminance is not illumination on a thermal image; amendment 2.9)."""
    if record["modality"] == "thermal":
        return ("thermal", alt_band(record["altitude_m"]), tod_band(record["time_of_day"]))
    return ("rgb", alt_band(record["altitude_m"]), lum_band(record["lum_mean"]))


def bin_key(b: tuple) -> str:
    return "|".join("None" if v is None else str(v) for v in b)


# --------------------------------------------------------------------------------------------------------- pools
def build_pools(index: dict, scores: dict, splits: dict) -> dict:
    """index: dataset -> records; scores: (dataset, model) -> {image_id: dets}; splits: group -> split.
    Returns {model: {split: {bin_key: {"positives": [...], "negatives": [...], "datasets": {...}}}}}."""
    out = {}
    for (ds, model), cache in scores.items():
        recs = index.get(ds, [])
        slot = out.setdefault(model, {s: {} for s in SPLITS})
        for r in recs:
            dets = cache.get(r["image_id"])
            if dets is None:
                continue
            split = splits.get(video_group(r))
            if split is None:
                continue
            b = bin_key(bin_of(r))
            cell = slot[split].setdefault(b, {"positives": [], "negatives": [], "datasets": Counter(), "images": 0})
            cell["images"] += 1
            cell["datasets"][ds] += 1
            cell["positives"].extend(detector.match_scores(r["boxes"], dets))
            cell["negatives"].append(detector.false_alarm_score(r["boxes"], dets))
    for model in out.values():
        for split in model.values():
            for cell in split.values():
                cell["datasets"] = dict(cell["datasets"])
    return out


# --------------------------------------------------------------------------------------------------------- pairs
def _norm_centres(r: dict):
    return [(((x1 + x2) / 2) / r["width"], ((y1 + y2) / 2) / r["height"]) for x1, y1, x2, y2 in r["boxes"]]


def build_pairs(index: dict, scores: dict, splits: dict, seed: int | None = None) -> list:
    """Paired looks at the same person. Each pair: {kind, split, scout_bin, verifier_bin, s_scout, s_verifier, group}.
    kind 'rgb_thermal': WiSARD frames sharing pair_id (scout = RGB scout detector, verifier = thermal detector).
    kind 'high_low': tracked person in a video seen in a higher and a lower altitude band (both RGB scout detector)."""
    rng = random.Random(config.NS_FIXTURE if seed is None else seed)
    pairs = []
    scout = {ds: cache for (ds, model), cache in scores.items() if model == "scout_rgb"}
    thermal = {ds: cache for (ds, model), cache in scores.items() if model == "verifier_thermal"}
    # RGB and thermal at the same instant
    for ds, recs in index.items():
        if ds not in scout or ds not in thermal:
            continue
        by_pair = defaultdict(dict)
        for r in recs:
            if r["pair_id"]:
                by_pair[r["pair_id"]][r["modality"]] = r
        for pid, d in by_pair.items():
            ra, rb = d.get("rgb"), d.get("thermal")
            if ra is None or rb is None or not ra["boxes"] or not rb["boxes"]:
                continue
            da, db = scout[ds].get(ra["image_id"]), thermal[ds].get(rb["image_id"])
            if da is None or db is None:
                continue
            if len(ra["boxes"]) != len(rb["boxes"]):
                continue                                           # amendment 9: only instants where both frames hold the same people
            sa, sb = detector.match_scores(ra["boxes"], da), detector.match_scores(rb["boxes"], db)
            # one pair per person (amendment 9): the two cameras share a mount, so when both frames hold the same number
            # of people the people keep their left-to-right order; the i-th box from the left on one side is paired with
            # the i-th on the other. Each pair is one person's scout score and verifier score.
            oa = np.argsort([(b[0] + b[2]) / (2.0 * max(ra["width"], 1)) for b in ra["boxes"]], kind="stable")
            ob = np.argsort([(b[0] + b[2]) / (2.0 * max(rb["width"], 1)) for b in rb["boxes"]], kind="stable")
            for ia, ib in zip(oa, ob):
                pairs.append({"kind": "rgb_thermal", "split": splits.get(video_group(ra)), "scout_bin": bin_key(bin_of(ra)),
                              "verifier_bin": bin_key(bin_of(rb)), "s_scout": float(sa[ia]), "s_verifier": float(sb[ib]), "group": video_group(ra),
                              "people_in_frame": len(ra["boxes"])})
    # the same tracked person at two altitude bands
    for ds, recs in index.items():
        if ds not in scout:
            continue
        tracks = defaultdict(list)
        for r in recs:
            if not r["track_ids"] or r["altitude_m"] is None:
                continue
            dets = scout[ds].get(r["image_id"])
            if dets is None:
                continue
            ms = detector.match_scores(r["boxes"], dets)
            for k, tid in enumerate(r["track_ids"]):
                tracks[(r["group"], tid)].append((alt_band(r["altitude_m"]), ms[k], bin_key(bin_of(r)), video_group(r)))
        for (g, tid), obs in tracks.items():
            highs = [o for o in obs if o[0] is not None]
            cands = [(a, b) for a in highs for b in highs if a[0] > b[0]]
            rng.shuffle(cands)
            for a, b in cands[:config.PAIR_SAMPLES_PER_TRACK]:
                pairs.append({"kind": "high_low", "split": splits.get(a[3]), "scout_bin": a[2], "verifier_bin": b[2],
                              "s_scout": a[1], "s_verifier": b[1], "group": a[3]})
    return pairs


def score_band(s: float) -> int:
    for i, (lo, hi) in enumerate(config.SCOUT_SCORE_BANDS):
        if lo <= s < hi:
            return i
    return len(config.SCOUT_SCORE_BANDS) - 1


def pair_table(pairs: list) -> dict:
    """Counts per (kind, split, scout bin, scout score band): how thin each conditioning cell is (amendment 2.10)."""
    t = Counter((p["kind"], p["split"], p["scout_bin"], score_band(p["s_scout"])) for p in pairs)
    return {"|".join(map(str, k)): v for k, v in sorted(t.items())}


# --------------------------------------------------------------------------------------------------- miss curves
def miss_curve(positives: list) -> dict:
    """Empirical CDF of positive scores: m(s) = share of present people scoring at or below s."""
    xs = sorted(float(v) for v in positives)
    return {"scores": xs, "n": len(xs)}


def miss_at(curve: dict, s: float) -> float:
    import bisect
    xs = curve["scores"]
    return bisect.bisect_right(xs, s) / len(xs) if xs else 1.0


def choose_bands(pools: dict, model: str = "scout_rgb", split: str = "calibration", n_min: int | None = None) -> dict:
    """Scout band = highest altitude band with enough calibration positives; verifier band = lowest (amendment 2.9)."""
    n_min = config.N_MIN_POSITIVES_PER_BIN if n_min is None else n_min
    counts = Counter()
    for b, cell in pools.get(model, {}).get(split, {}).items():
        mod, a, _ = b.split("|")
        if mod == "rgb" and a != "None":
            counts[int(a)] += len(cell["positives"])
    ok = [a for a, n in sorted(counts.items()) if n >= n_min]
    return {"positives_per_band": dict(sorted(counts.items())), "scout_band": max(ok) if ok else None,
            "verifier_band": min(ok) if ok else None, "n_min": n_min}


def summarise(pools: dict, pairs: list, bands: dict) -> dict:
    out = {"bands": bands, "pairs": {"total": len(pairs), "by_kind": dict(Counter(p["kind"] for p in pairs)),
                                     "by_split": dict(Counter(str(p["split"]) for p in pairs))}, "pools": {}}
    for model, by_split in pools.items():
        out["pools"][model] = {}
        for split, cells in by_split.items():
            out["pools"][model][split] = {b: {"images": c["images"], "positives": len(c["positives"]), "negatives": len(c["negatives"]),
                                              "refused": len(c["positives"]) < config.N_MIN_POSITIVES_PER_BIN,
                                              "datasets": c["datasets"]} for b, c in sorted(cells.items())}
    return out


def save(name: str, obj) -> Path:
    p = pools_dir() / f"{name}.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(p)
    return p


def load(name: str):
    p = pools_dir() / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None
