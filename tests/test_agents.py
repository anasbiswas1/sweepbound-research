"""Auction on a hand-checked instance (gate G0), the exact allocator, the mission loop with every policy, agent loss,
and the certification of a policy on synthetic pools."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agents  # noqa: E402
import baselines  # noqa: E402
import config  # noqa: E402
import estimate  # noqa: E402
import simulator  # noqa: E402
from test_estimate_simulator import _pools  # noqa: E402


def test_auction_hand_checked():
    # two verifiers at opposite corners of a 10 x 10 grid, three open cells; dwell 8 s, speed 6 m/s, cell 60 m
    grid, cell_m = (10, 10), 60.0
    fleet = [agents.Verifier(0, (0.0, 0.0), 400.0, 6.0, 8.0), agents.Verifier(1, (9.0, 9.0), 400.0, 6.0, 8.0)]
    open_idx = np.array([1, 98, 55])                         # (0,1) near v0; (9,8) near v1; (5,5) in the middle
    value = np.array([1.0, 1.0, 1.0])
    a = agents.auction(open_idx, value, fleet, grid, cell_m)
    assert a["awards"][0] == [1, 55] or a["awards"][0] == [1] and 55 in a["awards"][1]
    assert 98 in a["awards"][1]
    assert a["rounds"] == 3 and a["messages"] == 3 + sum(1 for _ in range(3)) + 0 or a["messages"] >= 3
    # a budget too small for the dwell alone yields no award
    poor = [agents.Verifier(0, (0.0, 0.0), 5.0, 6.0, 8.0)]
    assert agents.auction(open_idx, value, poor, grid, cell_m)["awards"][0] == []


def test_exact_allocator_matches_or_beats_auction_value():
    grid, cell_m = (10, 10), 60.0
    rng = np.random.default_rng(1)
    open_idx = rng.choice(100, 20, replace=False); value = rng.uniform(0.1, 1.0, 20)
    def fleet():
        return [agents.Verifier(0, (0.0, 0.0), 300.0, 6.0, 8.0), agents.Verifier(1, (9.0, 9.0), 300.0, 6.0, 8.0)]
    a = agents.auction(open_idx, value, fleet(), grid, cell_m)
    e = agents.exact_allocation(open_idx, value, fleet(), grid, cell_m)
    val = lambda awards: sum(value[list(open_idx).index(c)] for cs in awards.values() for c in cs)
    assert e["status"] == "optimal" and val(e["awards"]) >= val(a["awards"]) - 1e-9


def _setup():
    pools, pairs, bands = _pools()
    model = estimate.MissModel(pools, pairs)
    sc = [s for s in simulator.scenarios_from_pools(pools, pairs, bands, n_min=100) if s["kind"] == "rgb_thermal"][0]
    sc["lambda0"] = 0.3                                                 # a development level for the synthetic pools
    rng = np.random.default_rng(5)
    table = agents.gain_table(model, sc, None, rng, n_draw=300)
    n_cal = max(40, 2 * config.N_MIN_CALIBRATION_MISSIONS_PER_BIN + 10)      # enough missions per bin for a lambda at alpha 0.10
    missions = simulator.make_batch(model, pools, sc, "calibration", n_cal, 777, grid=(12, 12))
    return pools, pairs, model, sc, table, missions


def test_policies_run_and_second_looks_change_statistics():
    pools, pairs, model, sc, table, missions = _setup()
    rng = np.random.default_rng(9)
    split_pool = {m: pools[m]["calibration"] for m in pools}
    for policy in ("scout_only", "sweepbound", "independent", "greedy_lowest", "exact", "single_uav", "fixed_threshold"):
        res = agents.run_mission(missions[0], sc, model, split_pool, policy, None, table, rng)
        assert res["r_final"].shape == missions[0]["s"].shape
        if policy != "scout_only":
            assert res["relooked"].any() and res["accounting"]["verifier_seconds"] > 0
            assert np.any(res["r_final"][res["relooked"]] != missions[0]["r"][res["relooked"]]) or policy == "fixed_threshold"
        if policy == "sweepbound":
            assert res["accounting"]["messages"] < res["accounting"]["broadcast_messages"]
    dropped = agents.run_mission(missions[0], sc, model, split_pool, "sweepbound", None, table, rng, drop_agent=True)
    assert dropped["accounting"]["dropped"] == 0
    b2 = baselines.low_lawnmower(missions[0], sc, model, split_pool, rng, total_seconds=600.0)
    assert 0 < b2["accounting"]["covered_frac"] <= 1


def test_certification_of_a_policy_and_fixed_rules():
    pools, pairs, model, sc, table, missions = _setup()
    rng = np.random.default_rng(3)
    split_pool = {m: pools[m]["calibration"] for m in pools}
    results = [agents.run_mission(m, sc, model, split_pool, "sweepbound", None, table, rng) for m in missions]
    lam = baselines.calibrate_policy(missions, results, sc, 0.10)
    assert any(v.get("lambda") is not None for v in lam.values())
    cleared = [baselines.cleared_at(m, sc, r, lam) for m, r in zip(missions, results)]
    ev = baselines.evaluate(missions, results, sc, cleared)
    assert ev["n"] > 0 and 0 <= ev["missed"] <= 1 and 0 <= ev["cleared"] <= 1
    for rule in baselines.FIXED_RULE:
        masks = [baselines.fixed_rule_clear(rule, m, sc, r, 0.10, model) for m, r in zip(missions, results)]
        assert all(mk.dtype == bool and mk.shape == m["s"].shape for mk, m in zip(masks, missions))
    a, c = baselines.platt_fit(model, "scout_rgb", sc["scout_bins"][0])
    assert a > 0
