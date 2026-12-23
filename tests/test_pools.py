"""Splits, bins, pools, pairs and miss curves on synthetic index records and score caches (no detector needed)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
import pools  # noqa: E402


def _rec(ds, i, group, alt, lum, boxes, modality="rgb", tod=None, pair_id=None, tracks=None):
    return {"dataset": ds, "image_id": f"{ds}:{group}/{i}", "path": f"{group}/{i}.jpg", "width": 640, "height": 360,
            "modality": modality, "altitude_m": alt, "altitude_source": "frame" if alt else None, "time_of_day": tod,
            "lum_mean": lum, "group": group, "frame_index": i, "pair_id": pair_id, "boxes": boxes, "track_ids": tracks, "meta": {}}


def _synthetic(seed=3):
    rng = random.Random(seed)
    index = {"mobdrone": [], "wisard": [], "seadronessee": []}
    scores = {("mobdrone", "scout_rgb"): {}, ("wisard", "scout_rgb"): {}, ("wisard", "verifier_thermal"): {}, ("seadronessee", "scout_rgb"): {}}
    for v in range(6):                                      # 6 videos, 2 clips each, altitude per clip
        for clip in range(2):
            group = f"DJI_{v:02d}_clip{clip}"
            alt = [15, 45, 80][v % 3]
            for i in range(10):
                boxes = [[100, 100, 130, 150]] if i % 2 == 0 else []
                r = _rec("mobdrone", i, group, alt, 150, boxes)
                index["mobdrone"].append(r)
                dets = ([[102, 103, 128, 149, rng.uniform(0.2, 0.9)]] if boxes else []) + [[300, 200, 320, 240, rng.uniform(0, 0.3)]]
                scores[("mobdrone", "scout_rgb")][r["image_id"]] = dets
    for f in range(4):                                      # wisard flights with rgb/thermal pairs
        tod = "Night" if f % 2 else "Day"
        for i in range(8):
            boxes = [[200, 100, 230, 150]]
            ra = _rec("wisard", i, f"flight{f}", None, 40 if tod == "Night" else 160, boxes, "rgb", tod, f"flight{f}:{i}")
            rb = _rec("wisard", i, f"flight{f}", None, 90, [[180, 110, 210, 160]], "thermal", tod, f"flight{f}:{i}")
            index["wisard"] += [ra, rb]
            scores[("wisard", "scout_rgb")][ra["image_id"]] = [[201, 101, 229, 149, rng.uniform(0, 1)]]
            scores[("wisard", "verifier_thermal")][rb["image_id"]] = [[181, 111, 209, 159, rng.uniform(0, 1)]]
    for v in range(3):                                      # tracked people across altitudes
        for i in range(12):
            alt = 20 if i < 6 else 80
            r = _rec("seadronessee", i, f"mot:{v}", alt, 140, [[50, 50, 70, 80]], tracks=[7])
            index["seadronessee"].append(r)
            scores[("seadronessee", "scout_rgb")][r["image_id"]] = [[51, 51, 69, 79, rng.uniform(0, 1)]]
    return index, scores


def test_video_group_strips_clip_numbers():
    r = _rec("mobdrone", 0, "DJI_0042_clip3", 30, 100, [])
    assert pools.video_group(r) == "mobdrone:DJI_0042"
    r2 = _rec("wisard", 0, "flight_a", None, 100, [])
    assert pools.video_group(r2) == "wisard:flight_a"


def test_splits_cover_every_dataset_and_keep_clips_together():
    index, _ = _synthetic()
    splits = pools.assign_splits(index, seed=1)
    for ds, recs in index.items():
        assert {splits[pools.video_group(r)] for r in recs} == set(pools.SPLITS), ds
    g = {pools.video_group(r) for r in index["mobdrone"]}
    assert len(g) == 6                                      # clips of one video are one group


def test_bins():
    assert pools.alt_band(10) == 0 and pools.alt_band(45) == 1 and pools.alt_band(80) == 2 and pools.alt_band(200) == 3
    assert pools.alt_band(None) is None
    assert pools.lum_band(10) == 0 and pools.lum_band(100) == 1 and pools.lum_band(250) == 2
    assert pools.bin_of(_rec("wisard", 0, "f", None, 30, [], "thermal", "Night")) == ("thermal", None, "night")
    assert pools.bin_of(_rec("mobdrone", 0, "c", 45, 30, [])) == ("rgb", 1, 0)


def test_pools_pairs_and_curves():
    index, scores = _synthetic()
    splits = pools.assign_splits(index, seed=1)
    p = pools.build_pools(index, scores, splits)
    assert set(p) == {"scout_rgb", "verifier_thermal"}
    cal = p["scout_rgb"]["calibration"]
    assert cal and all(len(c["negatives"]) == c["images"] for c in cal.values())
    pos = sum(len(c["positives"]) for c in cal.values())
    assert pos > 0 and all(0 <= s <= 1 for c in cal.values() for s in c["positives"])
    pairs = pools.build_pairs(index, scores, splits, seed=1)
    kinds = {q["kind"] for q in pairs}
    assert kinds == {"rgb_thermal", "high_low"}
    assert sum(1 for q in pairs if q["kind"] == "rgb_thermal") == 32
    hl = [q for q in pairs if q["kind"] == "high_low"]
    assert hl and all(int(q["scout_bin"].split("|")[1]) > int(q["verifier_bin"].split("|")[1]) for q in hl)
    assert all(q["split"] in pools.SPLITS for q in pairs)
    table = pools.pair_table(pairs)
    assert sum(table.values()) == len(pairs)
    curve = pools.miss_curve([0.1, 0.4, 0.4, 0.9])
    assert pools.miss_at(curve, 0.05) == 0.0 and pools.miss_at(curve, 0.4) == 0.75 and pools.miss_at(curve, 1.0) == 1.0
    bands = pools.choose_bands(p, n_min=1)
    assert bands["scout_band"] is not None and bands["verifier_band"] is not None and bands["scout_band"] >= bands["verifier_band"]
    summ = pools.summarise(p, pairs, bands)
    assert summ["pairs"]["total"] == len(pairs) and "scout_rgb" in summ["pools"]
