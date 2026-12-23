"""Gate G0 for the certificate: CRC on a synthetic case with a known miss rate, LTT, weighted CRC and the drift check."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import certify  # noqa: E402
import config  # noqa: E402


def _synthetic_r(n_missions: int, people: int, seed: int) -> list:
    """r values of present people uniform on [0, 1]: at level lambda the true miss rate is exactly lambda."""
    rng = np.random.default_rng(seed)
    return [rng.uniform(0, 1, people).tolist() for _ in range(n_missions)]


def test_loss_matrix_monotone():
    L = certify.loss_matrix(_synthetic_r(50, 5, 1))
    assert L.shape == (50, len(config.LAMBDA_GRID))
    assert np.all(np.diff(L, axis=1) >= 0) and L.min() >= 0 and L.max() <= 1


def test_crc_holds_on_fresh_missions():
    """The CRC guarantee is marginal over the calibration draw: averaged over repeated calibration sets the fresh-mission
    risk at lambda_hat is at most alpha (one draw can land above alpha by sampling noise)."""
    for alpha in (0.02, 0.05, 0.10):
        risks = []
        for rep in range(40):
            res = certify.crc(certify.loss_matrix(_synthetic_r(400, 3, 100 + rep)), alpha)
            assert res["lambda"] is not None and abs(res["lambda"] - alpha) <= 0.03
            risks.append(certify.missed_fraction(_synthetic_r(1500, 3, 900 + rep), res["lambda"])["mean"])
        assert np.mean(risks) <= alpha + 0.003


def test_crc_refuses_with_too_few_missions():
    cal = certify.loss_matrix(_synthetic_r(5, 3, 4))
    assert certify.crc(cal, 0.05)["lambda"] is None                         # 1/(n+1) = 1/6 > 0.05: no feasible lambda
    assert certify.crc(certify.loss_matrix([]), 0.05)["lambda"] is None


def test_ltt_is_more_conservative_than_crc():
    cal = certify.loss_matrix(_synthetic_r(1000, 3, 5))
    c, l = certify.crc(cal, 0.05), certify.ltt(cal, 0.05, 0.05)
    assert l["lambda"] is not None and l["lambda"] <= c["lambda"]


def test_weighted_crc_matches_plain_with_unit_weights():
    cal = certify.loss_matrix(_synthetic_r(400, 3, 6))
    plain = certify.crc(cal, 0.05)
    w = certify.weighted_crc(cal, np.ones(cal.shape[0]), 0.05)
    assert w["lambda"] == plain["lambda"]
    # up-weighting the worst missions lowers lambda
    worst = np.where(cal[:, 50] > 0, 3.0, 1.0)
    assert certify.weighted_crc(cal, worst, 0.05)["lambda"] <= plain["lambda"]


def test_drift_check():
    rng = np.random.default_rng(7)
    pool = rng.beta(1, 8, 2000)
    same = certify.drift_check(rng.beta(1, 8, 300), pool)
    shifted = certify.drift_check(rng.beta(3, 3, 300), pool)
    assert same["refused"] is False and shifted["refused"] is True
    assert certify.drift_check(rng.beta(1, 8, 5), pool)["p"] is None
