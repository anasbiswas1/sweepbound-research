"""Amendment 13: the monotone evidence ratio, same-camera pairs with empty pairs, the two-look uncalibrated rules and
the flight-level drift threshold, on synthetic pools and records."""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agents  # noqa: E402
import baselines  # noqa: E402
import config  # noqa: E402
import estimate  # noqa: E402
import pools  # noqa: E402
import shift  # noqa: E402
import simulator  # noqa: E402
from test_estimate_simulator import _pools  # noqa: E402
from test_pools import _rec  # noqa: E402


def test_isotonic_and_monotone_table():
    assert np.allclose(estimate.isotonic_nondecreasing([1, 3, 2, 5, 4, 4.5, 10]), [1, 2.5, 2.5, 4.5, 4.5, 4.5, 10])
    assert np.allclose(estimate.isotonic_nondecreasing([5, 4, 3, 2, 1]), [3, 3, 3, 3, 3])
    w = estimate.isotonic_nondecreasing([0.0, 10.0, 0.0], w=[1.0, 1.0, 100.0])        # a heavy violator pulls the block down
    assert w[1] == w[2] and w[1] < 1.0
    rng = np.random.default_rng(5)
    neg = np.concatenate([np.zeros(300), rng.beta(1, 6, 2000)])
    pos = rng.beta(4, 2, 60)                                                         # few people: a noisy raw ratio
    edges = estimate.evidence_edges(neg)
    raw, mono = estimate.lr_table(pos, neg, edges), estimate.lr_table_monotone(pos, neg, edges)
    assert raw.shape == mono.shape and np.all(np.diff(mono[1:]) >= -1e-12) and mono[0] == raw[0]
    mono_all = estimate.lr_table_monotone(pos, neg, edges, include_zero=True)
    assert np.all(np.diff(mono_all) >= -1e-12) and mono_all[0] <= mono_all[1]
    assert not np.all(np.diff(raw[1:]) >= 0) or np.allclose(raw, mono)                # already monotone: unchanged
    # the model switch: 'monotone' tables are non-decreasing over the detection parts; 'evidence' is the raw table
    p, pairs, bands = _pools()
    m_raw, m_mono = estimate.MissModel(p, pairs), estimate.MissModel(p, pairs, statistic="monotone")
    for b in ("rgb|1|0", "rgb|1|2", "rgb|None|2"):
        t_raw, t_mono = m_raw.evidence_table("scout_rgb", b), m_mono.evidence_table("scout_rgb", b)
        assert t_raw["statistic"] == "evidence" and t_mono["statistic"] == "monotone"
        assert np.all(np.diff(np.asarray(t_mono["ratio"][1:])) >= -1e-12) and t_mono["ratio_raw"] == t_raw["ratio"]
    s = np.array([0.05, 0.3, 0.6, 0.9])
    assert np.all(np.diff(m_mono.evidence_array("scout_rgb", "rgb|1|0", s)) >= -1e-12)
    m_all = estimate.MissModel(p, pairs, statistic="monotone_all")
    t_all = m_all.evidence_table("scout_rgb", "rgb|1|0")
    assert t_all["statistic"] == "monotone_all" and np.all(np.diff(np.asarray(t_all["ratio"])) >= -1e-12)


def _same_camera_records(seed=4, corr=True):
    """Two WiSARD-style RGB sequences (one flight each: development and calibration) of 40 labelled frames with one
    person each, plus empty frames. Scores of neighbouring frames follow each other when corr."""
    rng = random.Random(seed)
    index = {"wisard": []}
    scores = {("wisard", "scout_rgb"): {}}
    splits = {}
    for g, split in (("200101_A_Enterprise", "development"), ("200102_B_Enterprise", "calibration"), ("200103_C_Enterprise", "development")):
        splits[f"wisard:{g}"] = split
        base_p, base_e = rng.uniform(0.3, 0.8), rng.uniform(0.0, 0.2)
        for i in range(40):
            boxes = [[100, 100, 130, 150]] if i % 4 != 3 else []
            r = _rec("wisard", i, g, None, 150, boxes)
            r["meta"] = {"sequence": f"{g}_VIS_0003", "site": "A", "date": "200101", "partner": None}
            index["wisard"].append(r)
            sp = min(0.99, max(0.01, base_p + (rng.gauss(0, 0.05) if corr else rng.uniform(-0.3, 0.3))))
            se = min(0.99, max(0.0, base_e + (rng.gauss(0, 0.03) if corr else rng.uniform(0, 0.3))))
            dets = ([[102, 103, 128, 149, sp]] if boxes else []) + [[300, 200, 320, 240, se]]
            scores[("wisard", "scout_rgb")][r["image_id"]] = dets
    return index, scores, splits


def test_same_camera_pairs_and_summary():
    index, scores, splits = _same_camera_records()
    pairs = pools.build_same_camera_pairs(index, scores, splits, gaps=(1, 5))
    kinds = {p["kind"] for p in pairs}
    assert kinds == {"rgb_rgb_g1", "rgb_rgb_g5"}
    people = [p for p in pairs if not p.get("empty")]; empties = [p for p in pairs if p.get("empty")]
    assert people and empties and all(p["scout_bin"] == p["verifier_bin"] for p in pairs)
    assert all(p["frame_gap"] == 1 for p in pairs if p["kind"] == "rgb_rgb_g1")
    assert all(p["frame_gap"] == 5 for p in pairs if p["kind"] == "rgb_rgb_g5")
    # a person pair needs the same number of people in both frames; an empty pair needs none of that
    g1_people = [p for p in people if p["kind"] == "rgb_rgb_g1"]
    assert len(g1_people) == 3 * 20                       # per sequence: steps (i, i+1) with a person in both frames, i % 4 in {0, 1}: 20 of 39
    summary = pools.same_camera_summary(pairs)
    assert set(summary) == kinds and summary["rgb_rgb_g1"]["people_pairs"] == len(g1_people)
    assert summary["rgb_rgb_g1"]["frame_gap_median"] == 1.0


def test_same_camera_count_detail():
    index, scores, splits = _same_camera_records()
    pairs = pools.build_same_camera_pairs(index, scores, splits, gaps=(1,))
    # per sequence: frames 0..39, person in frames with i % 4 != 3; steps (i, i+1) with people in both: i % 4 in {0, 1}: 20 steps
    assert sum(1 for p in pairs if not p.get("empty")) == 3 * 20
    assert sum(1 for p in pairs if p.get("empty")) == 3 * 39


def test_empty_pairs_in_model_and_simulator():
    p, pairs, bands = _pools()
    index, scores, splits = _same_camera_records()
    sc_pairs = pools.build_same_camera_pairs(index, scores, splits, gaps=(1,))
    for q in sc_pairs:                                                                  # move them onto a bin of the synthetic pools
        q["scout_bin"] = q["verifier_bin"] = "rgb|None|2"
    m = estimate.MissModel(p, pairs + sc_pairs)
    key = ("rgb_rgb_g1", "rgb|None|2", "rgb|None|2")
    assert key in m.pairs and key in m.pairs_empty and ("rgb_thermal", "rgb|None|2", "thermal|None|None") not in m.pairs_empty
    # without empty pairs the ratio is the one before amendment 13
    m0 = estimate.MissModel(p, pairs)
    v = np.array([0.02, 0.5, 0.9]); s = np.full(3, 0.4)
    old = m0.verifier_lr("rgb_thermal", "rgb|None|2", "thermal|None|None", "verifier_thermal", v, s)
    new = m.verifier_lr("rgb_thermal", "rgb|None|2", "thermal|None|None", "verifier_thermal", v, s)
    assert np.allclose(old, new)
    assert m.conditional_empty_shares("rgb_thermal", "rgb|None|2", "thermal|None|None", 0) is None
    rng = np.random.default_rng(1)
    assert m0.truth_verifier_score("rgb_thermal", "rgb|None|2", "thermal|None|None", 0.3, "calibration", rng, empty=True) is None
    # with empty pairs: the empty-side draw comes from the pairs (scores near the scout score), when the band is thick
    n_band = {b: m.n_pairs("rgb_rgb_g1", "rgb|None|2", "rgb|None|2", b) for b in range(len(config.SCOUT_SCORE_BANDS))}
    assert sum(n_band.values()) == 40                                                 # the two development sequences
    d = m.truth_verifier_score("rgb_rgb_g1", "rgb|None|2", "rgb|None|2", 0.1, "calibration", rng, empty=True)
    assert d is not None and 0 <= d <= 1
    sc = {"name": "x", "scout_model": "scout_rgb", "scout_alt": None, "light_bins": [2], "scout_bins": ["rgb|None|2"], "verifier_model": "scout_rgb",
          "verifier_alt": None, "kind": "rgb_rgb_g1", "verifier_bin_of": {"rgb|None|2": "rgb|None|2"}, "k_frames": 1, "lambda0": 0.5}
    mission = simulator.make_mission(m, p, sc, "calibration", 3, "uniform", 7, grid=(12, 12))
    empty_cell = int(np.flatnonzero(~mission["present"])[0])
    vv, r, hit = agents.execute_look(empty_cell, mission, sc, m, {k: p[k]["calibration"] for k in p}, rng, "paired")
    assert 0 <= vv <= 1 and np.isfinite(r)


def test_same_camera_scenarios_and_two_look_rules():
    p, pairs, bands = _pools()
    base = simulator.scenarios_from_pools(p, pairs, bands, n_min=100)
    rng = np.random.default_rng(3)
    sc_pairs = []
    for sc in base:
        for b in sc["scout_bins"]:
            for _ in range(config.N_MIN_PAIRS_PER_CELL + 5):
                s = float(rng.beta(4, 2)); sc_pairs.append({"kind": "rgb_rgb_g5", "split": "development", "scout_bin": b, "verifier_bin": b,
                                                            "s_scout": s, "s_verifier": float(np.clip(s + rng.normal(0, 0.1), 0, 1)), "group": "g", "frame_gap": 5})
    derived = simulator.same_camera_scenarios(base, sc_pairs, gap=5)
    assert len(derived) == len(base) and all(d["kind"] == "rgb_rgb_g5" and d["verifier_model"] == d["scout_model"] for d in derived)
    assert all(d["verifier_bin_of"] == {b: b for b in d["scout_bins"]} and d["base"] in {s["name"] for s in base} for d in derived)
    assert simulator.same_camera_scenarios(base, sc_pairs, gap=1) == []                 # no pairs of that gap
    # the two-look rules on a run of the derived scenario
    m = estimate.MissModel(p, pairs + sc_pairs)
    d = [x for x in derived if x["scout_alt"] is None][0]; d["lambda0"] = 0.5
    table = agents.gain_table(m, d, 0.5, np.random.default_rng(2), n_draw=200)
    missions = simulator.make_batch(m, p, d, "calibration", 4, 9, grid=(12, 12))
    res = baselines.run_batch(missions, d, m, {k: p[k]["calibration"] for k in p}, "sweepbound", 0.5, table, 5, workers=1)
    platt = {b: baselines.platt_fit(m, "scout_rgb", b) for b in d["scout_bins"]}
    platt.update({("verifier", b): baselines.platt_fit(m, d["verifier_model"], d["verifier_bin_of"][b]) for b in d["scout_bins"]})
    for pol in ("b1_two_look_pod", "b4_platt_product"):
        masks = [baselines.fixed_rule_clear(pol, mm, d, r, 0.1, m, platt) for mm, r in zip(missions, res)]
        assert all(x.dtype == bool and x.shape == mm["s"].shape for x, mm in zip(masks, missions))
    # one more look never lowers the POD rule's residual: the two-look rule clears at least what the one-look rule clears
    for mm, r in zip(missions, res):
        one = baselines.fixed_rule_clear("b1_assumed_pod", mm, d, r, 0.1, m)
        two = baselines.fixed_rule_clear("b1_two_look_pod", mm, d, r, 0.1, m)
        assert two.sum() >= one.sum()
    ev = baselines.assess("b4_platt_product", d, 0.1, m, (missions, res), (missions, res))
    assert 0 <= ev["missed"] <= 1 and ev["refused_bins"] == []


def test_flight_drift_threshold():
    index, scores, splits = _same_camera_records(corr=False)
    by_flight = shift.negatives_by_flight(index, scores, splits, "development")
    assert set(by_flight) == {"rgb|None|2"} and len(by_flight["rgb|None|2"]) == 2
    thr = shift.flight_drift_thresholds(by_flight, ["rgb|None|2", "rgb|None|1"], sizes=(30, 60), n_splits=8)
    e = thr["rgb|None|2"]
    assert e["threshold"] is not None and len(e["threshold"]) == 2 and e["n_flights"] == 2 and all(0 <= x <= 1 for x in e["threshold"])
    assert thr["rgb|None|1"]["threshold"] is None
    assert shift.flight_threshold_at(e, 30) == e["threshold"][0] and shift.flight_threshold_at(e, 60) == e["threshold"][1]
    mid = shift.flight_threshold_at(e, 45)
    assert min(e["threshold"]) - 1e-12 <= mid <= max(e["threshold"]) + 1e-12
    assert shift.flight_threshold_at(e, 1000) == e["threshold"][1] and shift.flight_threshold_at(thr["rgb|None|1"], 50) is None
    pool = np.concatenate(list(by_flight["rgb|None|2"].values()))
    same = shift.drift_check_flight(pool[:40], pool, e)
    assert same["refused"] in (False, True) and same["stat"] is not None
    far = shift.drift_check_flight(np.linspace(0.6, 0.99, 40), pool, e)
    assert far["refused"] is True and far["stat"] > same["stat"]
    assert shift.drift_check_flight(pool[:5], pool, e)["reason"] == "too few cells to test"
    assert shift.drift_check_flight(pool[:40], pool, {})["reason"] == "no flight-level threshold for this bin"
