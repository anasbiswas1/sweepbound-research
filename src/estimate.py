"""Per-bin miss model from the score pools (plan v1, Sections 4.3, 4.4 and 4.6; amendment 2.3, 2.5 and 2.10).

Everything here is prior-free. For a bin b the clearance statistic of a scout look with score s is

    m_b(s) = P(S <= s | a person is present, b),                                     (amendment 2.3)

the empirical distribution of the matched scores of annotated people in that bin. After a second look by a verifier
of bin b' the statistic is the joint version on the paired pool,

    m_{b,b'}(s, v) = P(S <= s and V <= v | a person is present, b, b'),

the share of paired looks at the same person whose scout and verifier scores both sit at or below the observed pair.
The independence ablation replaces it by m_b(s) * m_b'(v). Candidate thresholds tau come from the negative pools at a
fixed false-alarm rate. The expected gain of a second look (plan v1, Eq. 8) is the chance that the cell is resolved
by the look: the person is found, or the joint statistic falls to or below the development level lambda_0."""
from __future__ import annotations

import bisect
from collections import defaultdict

import numpy as np

import config


def _sorted(xs):
    return np.sort(np.asarray(list(xs), dtype=float))


def ecdf(sorted_xs: np.ndarray, s) -> float:
    if sorted_xs.size == 0:
        return 1.0
    return float(np.searchsorted(sorted_xs, s, side="right") / sorted_xs.size)


def quantile_threshold(sorted_xs: np.ndarray, rate: float) -> float:
    """Smallest score such that at most `rate` of the pool lies strictly above it."""
    if sorted_xs.size == 0:
        return 1.0
    k = int(np.ceil((1.0 - rate) * sorted_xs.size)) - 1
    return float(sorted_xs[min(max(k, 0), sorted_xs.size - 1)])


class MissModel:
    """Built from one split of the pools (the development split for the policy's statistics and gains). Keyed by bin
    key strings. The paired pools of every split are kept apart in `pairs_by_split` for the simulator's truth draws
    (amendment 7): a calibration or test mission draws its verifier scores from its own split's pairs, never from the
    development pairs that fit the joint statistic."""

    def __init__(self, pools: dict, pairs: list, split: str = "development", model_scout: str = "scout_rgb",
                 fa_rate: float | None = None):
        fa_rate = config.FA_TARGET if fa_rate is None else fa_rate
        self.split = split
        self.pos, self.neg, self.tau = {}, {}, {}
        self.models = {}
        for model, by_split in pools.items():
            for b, cell in by_split.get(split, {}).items():
                key = (model, b)
                self.models[b] = model if b not in self.models else self.models[b]
                self.pos[key] = _sorted(cell["positives"])
                self.neg[key] = _sorted(cell["negatives"])
                self.tau[key] = quantile_threshold(self.neg[key], fa_rate)
        # paired pool by (kind, scout bin, verifier bin): arrays of (s, v); and by scout score band for conditioning
        self.pairs = defaultdict(list)
        by_split = defaultdict(lambda: defaultdict(list))
        for p in pairs:
            key = (p["kind"], p["scout_bin"], p["verifier_bin"])
            sv = (float(p["s_scout"]), float(p["s_verifier"]))
            by_split[p["split"]][key].append(sv)
            if p["split"] == split:
                self.pairs[key].append(sv)
        self.pairs = {k: np.asarray(v, dtype=float) for k, v in self.pairs.items()}
        self.pairs_by_split = {sp: {k: np.asarray(v, dtype=float) for k, v in d.items()} for sp, d in by_split.items()}
        self.model_scout = model_scout

    # ------------------------------------------------------------------------------------------------ single look
    def has_bin(self, model: str, b: str) -> bool:
        return (model, b) in self.pos and self.pos[(model, b)].size > 0

    def n_positives(self, model: str, b: str) -> int:
        return int(self.pos.get((model, b), np.zeros(0)).size)

    def m(self, model: str, b: str, s) -> float:
        """Scout or verifier statistic m_b(s); 1.0 (never clearable) when the bin has no positives."""
        return ecdf(self.pos.get((model, b), np.zeros(0)), s)

    def m_array(self, model: str, b: str, s: np.ndarray) -> np.ndarray:
        xs = self.pos.get((model, b), np.zeros(0))
        if xs.size == 0:
            return np.ones_like(np.asarray(s, dtype=float))
        return np.searchsorted(xs, np.asarray(s, dtype=float), side="right") / xs.size

    def candidate_threshold(self, model: str, b: str) -> float:
        return self.tau.get((model, b), 1.0)

    # --------------------------------------------------------------------------------------------- paired looks
    def pair_key(self, kind: str, scout_bin: str, verifier_bin: str):
        return (kind, scout_bin, verifier_bin)

    def n_pairs(self, kind: str, scout_bin: str, verifier_bin: str, score_band: int | None = None) -> int:
        arr = self.pairs.get((kind, scout_bin, verifier_bin))
        if arr is None:
            return 0
        if score_band is None:
            return int(arr.shape[0])
        lo, hi = config.SCOUT_SCORE_BANDS[score_band]
        return int(((arr[:, 0] >= lo) & (arr[:, 0] < hi)).sum())

    def joint(self, kind: str, scout_bin: str, verifier_bin: str, s, v) -> float:
        """m_{b,b'}(s, v) on the paired pool; 1.0 when no pairs exist."""
        arr = self.pairs.get((kind, scout_bin, verifier_bin))
        if arr is None or arr.shape[0] == 0:
            return 1.0
        return float(((arr[:, 0] <= s) & (arr[:, 1] <= v)).mean())

    def joint_array(self, kind: str, scout_bin: str, verifier_bin: str, s: np.ndarray, v: np.ndarray) -> np.ndarray:
        arr = self.pairs.get((kind, scout_bin, verifier_bin))
        s, v = np.asarray(s, dtype=float), np.asarray(v, dtype=float)
        if arr is None or arr.shape[0] == 0:
            return np.ones_like(s)
        return ((arr[None, :, 0] <= s[:, None]) & (arr[None, :, 1] <= v[:, None])).mean(axis=1)

    def independent(self, kind: str, scout_bin: str, verifier_bin: str, s, v, verifier_model: str) -> float:
        """Independence ablation: the product of the two marginals, each from its own pool."""
        return self.m(self.model_scout, scout_bin, s) * self.m(verifier_model, verifier_bin, v)

    def sample_verifier_given_scout(self, kind: str, scout_bin: str, verifier_bin: str, s: float, rng: np.random.Generator,
                                    n: int = 1):
        """Verifier scores for a present person drawn from the paired pool conditioned on the scout score band
        (amendment 2.10); None when the conditioning cell is too thin."""
        arr = self.pairs.get((kind, scout_bin, verifier_bin))
        if arr is None:
            return None
        band = score_band(s)
        lo, hi = config.SCOUT_SCORE_BANDS[band]
        sel = arr[(arr[:, 0] >= lo) & (arr[:, 0] < hi), 1]
        if sel.size < config.N_MIN_PAIRS_PER_CELL:
            return None
        return rng.choice(sel, size=n, replace=True)

    def truth_verifier_score(self, kind: str, scout_bin: str, verifier_bin: str, s: float, split: str,
                             rng: np.random.Generator, k: int | None = None):
        """Simulator truth (amendment 7): one verifier score for a present person whose scout score is s, drawn from
        the k paired looks of `split` whose scout score is nearest to s. None when that split holds fewer than k pairs
        for the bin pair (the caller falls back to the split's positive pool)."""
        k = config.TRUTH_NEIGHBOURS if k is None else k
        arr = self.pairs_by_split.get(split, {}).get((kind, scout_bin, verifier_bin))
        if arr is None or arr.shape[0] < k:
            return None
        idx = np.argpartition(np.abs(arr[:, 0] - s), k - 1)[:k]
        return float(rng.choice(arr[idx, 1]))

    # ----------------------------------------------------------------------------------- correlation diagnostics
    def miss_correlation(self, kind: str, scout_bin: str, verifier_bin: str, q: float = 0.2) -> dict:
        """Joint miss against the product of marginals at the q-quantile thresholds of the paired pool, and the rank
        correlation of the two scores. Gate G1: joint - product >= 0.05 somewhere means misses are correlated."""
        arr = self.pairs.get((kind, scout_bin, verifier_bin))
        if arr is None or arr.shape[0] < config.N_MIN_PAIRS_PER_CELL:
            return {"n": 0 if arr is None else int(arr.shape[0]), "joint": None, "product": None, "excess": None, "spearman": None}
        from scipy.stats import spearmanr
        ts, tv = np.quantile(arr[:, 0], q), np.quantile(arr[:, 1], q)
        ms, mv = (arr[:, 0] <= ts).mean(), (arr[:, 1] <= tv).mean()
        joint = ((arr[:, 0] <= ts) & (arr[:, 1] <= tv)).mean()
        rho = spearmanr(arr[:, 0], arr[:, 1]).correlation if arr.shape[0] > 2 else None
        return {"n": int(arr.shape[0]), "q": q, "joint": float(joint), "product": float(ms * mv), "excess": float(joint - ms * mv),
                "spearman": None if rho is None or np.isnan(rho) else float(rho)}

    # -------------------------------------------------------------------------------------------- presence weight
    def presence_weight(self, scout_bin: str, s: float, prior: float) -> float:
        """Posterior presence weight from the prior and the scout score band likelihoods (ordering only)."""
        key = (self.model_scout, scout_bin)
        pos, neg = self.pos.get(key, np.zeros(0)), self.neg.get(key, np.zeros(0))
        if pos.size == 0 or neg.size == 0:
            return prior
        lo, hi = config.SCOUT_SCORE_BANDS[score_band(s)]
        fp = ((pos >= lo) & (pos < hi)).mean() + 1e-3
        fn = ((neg >= lo) & (neg < hi)).mean() + 1e-3
        return float(prior * fp / (prior * fp + (1 - prior) * fn))

    # ------------------------------------------------------------------------------------------------------- gain
    def gain(self, kind: str, scout_bin: str, verifier_bin: str, verifier_model: str, s: float, prior: float,
             lam0: float | None = None, k_frames: int = 1, n_draw: int = 200, rng: np.random.Generator | None = None) -> dict:
        """Expected gain of one second look at a non-candidate cell with scout score s (plan v1, Eq. 8; amendment 2.4,
        2.5, 2.10). A present person is resolved when the verifier finds them (score at or above tau_V) or when the
        joint statistic falls to or below lambda_0; an empty cell is resolved when the maximum of k negative verifier
        draws leaves the joint statistic at or below lambda_0. Returns the gain and its two parts; gain 0 with
        reason 'thin' when the conditioning cell has too few pairs."""
        lam0 = config.LAMBDA_0 if lam0 is None else lam0
        rng = np.random.default_rng(config.NS_DEV) if rng is None else rng
        tau_v = self.candidate_threshold(verifier_model, verifier_bin)
        vs = self.sample_verifier_given_scout(kind, scout_bin, verifier_bin, s, rng, n_draw)
        if vs is None:
            return {"gain": 0.0, "present_part": 0.0, "empty_part": 0.0, "reason": "thin", "weight": prior}
        w = self.presence_weight(scout_bin, s, prior)
        joint_present = self.joint_array(kind, scout_bin, verifier_bin, np.full(vs.size, s), vs)
        resolved_present = float(((vs >= tau_v) | (joint_present <= lam0)).mean())
        neg = self.neg.get((verifier_model, verifier_bin), np.zeros(0))
        if neg.size:
            draws = rng.choice(neg, size=(n_draw, max(1, k_frames)), replace=True).max(axis=1)
            joint_empty = self.joint_array(kind, scout_bin, verifier_bin, np.full(draws.size, s), draws)
            resolved_empty = float((joint_empty <= lam0).mean())
        else:
            resolved_empty = 0.0
        return {"gain": w * resolved_present + (1 - w) * resolved_empty, "present_part": resolved_present,
                "empty_part": resolved_empty, "reason": "ok", "weight": w}


def score_band(s: float) -> int:
    for i, (lo, hi) in enumerate(config.SCOUT_SCORE_BANDS):
        if lo <= s < hi:
            return i
    return len(config.SCOUT_SCORE_BANDS) - 1


def frames_per_cell(scout_alt_band: int | None, verifier_alt_band: int | None) -> int:
    """k = ceil(scout footprint area / verifier footprint area) from the band mid-altitudes (amendment 2.4);
    1 when either altitude is unrecorded."""
    if scout_alt_band is None or verifier_alt_band is None:
        return 1
    hs = sum(config.ALT_BANDS_M[scout_alt_band]) / 2.0
    hv = sum(config.ALT_BANDS_M[verifier_alt_band]) / 2.0
    return int(np.ceil((hs / hv) ** 2)) if hv > 0 else 1
