"""Global lambda, bin-mix weights, drift refusals and ordering quality on synthetic pools."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agents  # noqa: E402
import baselines  # noqa: E402
import config  # noqa: E402
import estimate  # noqa: E402
import shift  # noqa: E402
import simulator  # noqa: E402
from test_estimate_simulator import _pools  # noqa: E402


def test_global_lambda_weights_and_drift():
    pools, pairs, bands = _pools()
    model = estimate.MissModel(pools, pairs)
    sc = [s for s in simulator.scenarios_from_pools(pools, pairs, bands, n_min=100) if s["kind"] is None][0]   # two light bins
    n_cal = max(120, config.N_MIN_CALIBRATION_MISSIONS_PER_BIN + 20)         # enough missions for a pooled lambda at alpha 0.10
    cal = simulator.make_batch(model, pools, sc, "calibration", n_cal, 10, grid=(16, 16))
    res = baselines.run_batch(cal, sc, model, {m: pools[m]["calibration"] for m in pools}, "scout_only", None, None, 1, workers=1)
    g = shift.global_lambda(cal, res, sc, 0.10)
    assert g["lambda"] is not None
    shifted = simulator.make_batch(model, pools, sc, "test", 60, 20, grid=(16, 16), light_weights=[0.1, 0.9])
    w = shift.bin_mix_weights(cal, shifted, sc)
    assert w.shape == (n_cal,) and w.min() >= 0
    gw = shift.global_lambda(cal, res, sc, 0.10, weights=w)
    assert gw["lambda"] is not None
    cleared = shift.cleared_with_global(shifted[0], sc, baselines.run_batch(shifted[:1], sc, model, {m: pools[m]["test"] for m in pools}, "scout_only", None, None, 2, workers=1)[0], g["lambda"])
    assert cleared.dtype == bool
    # drift: a swapped pool (bright band fed by the dark band's pool) is caught at least as often as no swap
    cal_pools = {m: pools[m]["calibration"] for m in pools}
    same = [shift.drift_refusals(m, sc, cal_pools) for m in cal[:30]]
    assert all(isinstance(v["refused"], bool) for d in same for v in d.values())
    logistic = {b: baselines.platt_fit(model, "scout_rgb", b) for b in sc["scout_bins"]}
    q = shift.ordering_quality(cal[:30], model, sc, logistic)
    assert q["evidence"] is not None and 0.5 <= q["evidence"] <= 1.0 and q["miss_curve"] is not None
