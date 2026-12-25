"""Amendment 14: the drift check reads only the scout's unflagged cells, never the presence labels."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import shift  # noqa: E402


def _mission(n=400, people=(3, 7, 11), seed=0):
    rng = np.random.default_rng(seed)
    m = {"bins": np.zeros(n, dtype=np.int16), "present": np.zeros(n, dtype=bool), "candidate": np.zeros(n, dtype=bool),
         "s": rng.uniform(0.0, 0.3, n), "refused": np.zeros(n, dtype=bool)}
    m["bins"][n // 2:] = 1
    m["present"][list(people)] = True
    m["candidate"][rng.choice(n, 20, replace=False)] = True
    m["s"][m["present"]] = 0.95                                      # unflagged people carry a high score
    m["candidate"][m["present"]] = False                             # and the scout did not report them
    return m


def test_drift_cells_ignore_presence():
    m = _mission()
    for bi in (0, 1):
        cells = shift.drift_cells(m, bi)
        assert cells.dtype == bool and cells.sum() > 0
        assert np.array_equal(cells, (m["bins"] == bi) & ~m["candidate"])
        assert (cells & m["present"]).sum() == (m["present"] & (m["bins"] == bi)).sum()   # the people stay in the tested set
        flipped = dict(m); flipped["present"] = ~m["present"]
        assert np.array_equal(shift.drift_cells(flipped, bi), cells)                   # the labels do not change the set


def test_refusals_run_without_labels_and_move_little():
    m = _mission()
    sc = {"scout_bins": ["rgb|None|1", "rgb|None|2"], "scout_model": "scout_rgb"}
    pool = np.sort(np.random.default_rng(1).uniform(0.0, 0.3, 2000))
    cal = {"scout_rgb": {b: {"negatives": pool.tolist()} for b in sc["scout_bins"]}}
    thr = {b: {"sizes": [100, 200, 400, 800, 1600], "threshold": [0.2, 0.15, 0.1, 0.08, 0.06]} for b in sc["scout_bins"]}
    blind = dict(m); del blind["present"]                                                # no labels at all
    fixed = shift.drift_refusals(blind, sc, cal)
    flight = shift.drift_refusals_flight(blind, sc, cal, thr)
    assert set(fixed) == set(flight) == set(sc["scout_bins"])
    assert all(v["stat"] is not None for v in flight.values())
    # the labelled version (empty cells only) differs from the unflagged version by at most the people's share
    for bi, b in enumerate(sc["scout_bins"]):
        cells = shift.drift_cells(m, bi)
        labelled = shift.drift_check_flight(m["s"][cells & ~m["present"]], pool, thr[b])
        k = int((cells & m["present"]).sum())
        assert abs(labelled["stat"] - flight[b]["stat"]) <= k / cells.sum() + 1e-9
