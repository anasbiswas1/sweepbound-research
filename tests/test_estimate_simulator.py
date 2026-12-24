"""Miss model and mission simulator on a synthetic pool set with known structure."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import certify  # noqa: E402
import config  # noqa: E402
import estimate  # noqa: E402
import simulator  # noqa: E402


def _pools(seed=11, corr=True):
    """Two scout light bins at altitude band 1 plus an unrecorded-altitude bin with a thermal partner. Positives beta(4,2)
    (people score high), negatives beta(1,6). Thermal pairs: correlated misses when corr (v follows s)."""
    rng = np.random.default_rng(seed)
    pools = {"scout_rgb": {s: {} for s in ("development", "calibration", "test")},
             "verifier_thermal": {s: {} for s in ("development", "calibration", "test")}}
    for split in pools["scout_rgb"]:
        for b in ("rgb|1|0", "rgb|1|2", "rgb|None|2"):
            pools["scout_rgb"][split][b] = {"positives": rng.beta(4, 2, 400).tolist(), "negatives": rng.beta(1, 6, 600).tolist(),
                                            "images": 600, "datasets": {"x": 600}}
        pools["verifier_thermal"][split]["thermal|None|None"] = {"positives": rng.beta(5, 2, 400).tolist(),
                                                                "negatives": rng.beta(1, 8, 600).tolist(), "images": 600, "datasets": {"x": 600}}
    pairs = []
    for split in ("development", "calibration"):
        for _ in range(600):
            s = rng.beta(4, 2)
            v = np.clip(s + rng.normal(0, 0.15), 0, 1) if corr else rng.beta(5, 2)
            pairs.append({"kind": "rgb_thermal", "split": split, "scout_bin": "rgb|None|2", "verifier_bin": "thermal|None|None",
                          "s_scout": float(s), "s_verifier": float(v), "group": "g"})
    bands = {"scout_band": 1, "verifier_band": 0, "positives_per_band": {"1": 800}}
    return pools, pairs, bands


def test_miss_model_basics():
    pools, pairs, bands = _pools()
    m = estimate.MissModel(pools, pairs)
    assert abs(m.m("scout_rgb", "rgb|1|0", 1.0) - 1.0) < 1e-9 and m.m("scout_rgb", "rgb|1|0", -0.1) == 0.0
    tau = m.candidate_threshold("scout_rgb", "rgb|1|0")
    neg = np.asarray(pools["scout_rgb"]["development"]["rgb|1|0"]["negatives"])
    assert (neg > tau).mean() <= config.FA_TARGET + 1e-9
    assert m.m("scout_rgb", "rgb|9|9", 0.5) == 1.0                              # unknown bin: never clearable
    assert np.isinf(m.evidence("scout_rgb", "rgb|9|9", 0.5))
    # evidence ratio (amendment 9): people score high (beta(4, 2)), empty cells low (beta(1, 6)): the ratio rises with s
    ev = m.evidence_array("scout_rgb", "rgb|1|0", np.array([0.05, 0.3, 0.6, 0.9]))
    assert np.all(np.isfinite(ev)) and np.all(np.diff(ev) >= 0) and ev[0] < 1.0 < ev[3]
    tab = m.evidence_table("scout_rgb", "rgb|1|0")
    assert len(tab["ratio"]) == len(tab["edges"]) + 2
    j = m.joint("rgb_thermal", "rgb|None|2", "thermal|None|None", 0.3, 0.3)
    assert 0 <= j <= 1
    # a strong thermal score multiplies the evidence up, a weak one down
    e_lo = m.evidence_pair("rgb_thermal", "rgb|None|2", "thermal|None|None", "verifier_thermal", 0.3, 0.05)
    e_hi = m.evidence_pair("rgb_thermal", "rgb|None|2", "thermal|None|None", "verifier_thermal", 0.3, 0.9)
    assert e_lo < m.evidence("scout_rgb", "rgb|None|2", 0.3) < e_hi
    v_only = m.evidence_verifier_only("verifier_thermal", "thermal|None|None", np.array([0.05, 0.9]))
    assert v_only[0] < 1.0 < v_only[1]


def test_correlated_misses_are_detected():
    pools, pairs, _ = _pools(corr=True)
    d = estimate.MissModel(pools, pairs).miss_correlation("rgb_thermal", "rgb|None|2", "thermal|None|None")
    assert d["excess"] is not None and d["excess"] >= 0.05 and d["spearman"] > 0.5
    pools2, pairs2, _ = _pools(seed=12, corr=False)
    d2 = estimate.MissModel(pools2, pairs2).miss_correlation("rgb_thermal", "rgb|None|2", "thermal|None|None")
    assert abs(d2["excess"]) < 0.05


def test_gain_and_sampling():
    pools, pairs, _ = _pools()
    m = estimate.MissModel(pools, pairs)
    rng = np.random.default_rng(0)
    vs = m.sample_verifier_given_scout("rgb_thermal", "rgb|None|2", "thermal|None|None", 0.6, rng, 50)
    assert vs is not None and vs.shape == (50,)
    g_low = m.gain("rgb_thermal", "rgb|None|2", "thermal|None|None", "verifier_thermal", 0.3, 0.01, lam0=0.3)   # band (0.2, 0.5): about 200 pairs
    g_high = m.gain("rgb_thermal", "rgb|None|2", "thermal|None|None", "verifier_thermal", 0.6, 0.01, lam0=0.3)  # band (0.5, 1]: about 900 pairs
    assert g_low["reason"] == "ok" and g_low["gain"] >= 0 and g_high["gain"] >= 0 and 0 <= g_low["empty_part"] <= 1 and 0 <= g_high["present_part"] <= 1
    assert m.gain("rgb_thermal", "rgb|None|2", "thermal|None|None", "verifier_thermal", 0.02, 0.01, lam0=0.3)["reason"] == "thin"  # band [0, 0.05): a handful of pairs
    assert m.gain("rgb_thermal", "rgb|1|0", "thermal|None|None", "verifier_thermal", 0.5, 0.01, lam0=0.3)["reason"] == "thin"


def test_scenarios_missions_and_scout_crc():
    pools, pairs, bands = _pools()
    m = estimate.MissModel(pools, pairs)
    scs = simulator.scenarios_from_pools(pools, pairs, bands, n_min=100)
    names = {s["name"]: s for s in scs}
    assert set(names) == {"scout_alt_1", "scout_alt_None"}
    assert names["scout_alt_None"]["kind"] == "rgb_thermal" and names["scout_alt_1"]["kind"] is None
    sc = names["scout_alt_1"]
    cal = simulator.make_batch(m, pools, sc, "calibration", 300, 1000, grid=(20, 20))
    alt = simulator.restatistic(cal[0], m, sc, "miss_curve")
    assert alt["r"].shape == cal[0]["r"].shape and not np.array_equal(alt["r"], cal[0]["r"])
    assert all(int(x["present"].sum()) == x["profile"] for x in cal)
    same = simulator.make_mission(m, pools, sc, "calibration", config.PEOPLE_PROFILES[0], config.PRIOR_KINDS[0], 1000, grid=(20, 20))
    assert np.array_equal(same["s"], cal[0]["s"])                                 # deterministic in the seed
    by_bin = {}
    for x in cal:
        for b, rv in simulator.people_r_by_bin(x, sc).items():
            by_bin.setdefault(b, []).append(rv)
    lam = {b: certify.crc(certify.loss_matrix(rvs), 0.10)["lambda"] for b, rvs in by_bin.items()}
    assert any(v is not None for v in lam.values())
    test = simulator.make_batch(m, pools, sc, "test", 500, 2000, grid=(20, 20))
    summ = [simulator.clearance_summary(x, sc, lam) for x in test]
    missed = np.mean([s["missed_frac"] for s in summ])
    assert missed <= 0.10 + 0.02                                                     # same pools: the bound holds with slack
    assert 0 < np.mean([s["cleared_frac"] for s in summ]) < 1
    # storage round trip
    p = simulator.save_batch("unit_test_batch", test[:3])
    back = simulator.load_batch("unit_test_batch")
    assert len(back) == 3 and np.array_equal(back[1]["r"], test[1]["r"]) and back[2]["profile"] == test[2]["profile"]
    p.unlink()


def test_clustered_prior_and_wrong_prior():
    pools, pairs, bands = _pools()
    m = estimate.MissModel(pools, pairs)
    sc = simulator.scenarios_from_pools(pools, pairs, bands, n_min=100)[0]
    a = simulator.make_mission(m, pools, sc, "development", 6, "clustered", 5, grid=(20, 20))
    b = simulator.make_mission(m, pools, sc, "development", 6, "clustered", 5, grid=(20, 20), wrong_prior=True)
    assert abs(a["pi"].sum() - 6) < 0.5 and np.array_equal(a["present"], b["present"]) and not np.array_equal(a["pi"], b["pi"])
    assert estimate.frames_per_cell(2, 0) >= 4 and estimate.frames_per_cell(None, 0) == 1
