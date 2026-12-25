"""Per-bin evidence model from the score pools (plan v1, Sections 4.3, 4.4 and 4.6; amendments 2.3, 2.5, 2.10 and 9).

For a bin b the clearance statistic of a scout look with score s is the evidence ratio

    R_b(s) = f_b(s | a person is present) / f_b(s | the cell is empty),                   (amendment 9)

the ratio of the score's frequency among annotated people to its frequency among empty frames, estimated on a fixed
partition of the score range (the exact zero, "no detection at all", is its own part). Cells are cleared in the
order of this ratio, which for a given budget of missed people clears the most area (the ordering of the
Neyman-Pearson lemma); conformal risk control sets the cut per bin. The miss curve of amendment 2.3,

    m_b(s) = P(S <= s | a person is present, b),

is kept for diagnostics and for the logistic baseline B4. After a second look by a verifier of bin b' the statistic
multiplies the scout's evidence by the verifier's likelihood ratio conditioned on the scout's score band, from the
paired pool of looks at the same person,

    R_{b,b'}(s, v) = R_b(s) * P(V in band(v) | present, band(s)) / P(V in band(v) | empty),

so a second look that tends to miss the same people the scout missed (correlated misses) adds little evidence, and
the budget is not spent on it. The independence ablation uses the unconditional verifier ratio. Candidate thresholds
tau come from the negative pools at a fixed false-alarm rate. The expected gain of a second look (plan v1, Eq. 8,
amendment 9) counts a found person as resolving the cells one person accounts for, and an empty cell as resolved when
its evidence falls to or below the development level lambda_0."""
from __future__ import annotations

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


# ---------------------------------------------------------------------------------------------- evidence tables
def evidence_edges(neg: np.ndarray, n_bins: int | None = None) -> np.ndarray:
    """Inner edges of the score partition on (0, 1]: quantiles of the non-zero empty-frame scores, so that each part
    holds about the same share of empty cells; the exact zero is its own part."""
    n_bins = config.EVIDENCE_BINS if n_bins is None else n_bins
    nz = neg[neg > 0]
    if nz.size < 2 * n_bins:
        nz = np.linspace(0.0, 1.0, 2 * n_bins + 1)[1:]
    qs = np.quantile(nz, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(np.round(qs, 6))


def part_index(s, edges: np.ndarray) -> np.ndarray:
    """0 for the exact zero, then 1 + the band of the inner edges."""
    s = np.asarray(s, dtype=float)
    idx = 1 + np.searchsorted(edges, s, side="right")
    return np.where(s <= 0.0, 0, idx).astype(int)


def lr_table(pos: np.ndarray, neg: np.ndarray, edges: np.ndarray, smooth: float | None = None) -> np.ndarray:
    """Evidence ratio per part: (share of people in the part) / (share of empty frames in the part), each share
    smoothed by `smooth` pseudo-counts so that no part is ever exactly zero or infinite."""
    smooth = config.EVIDENCE_SMOOTH if smooth is None else smooth
    k = len(edges) + 2
    cp = np.bincount(part_index(pos, edges), minlength=k).astype(float) if pos.size else np.zeros(k)
    cn = np.bincount(part_index(neg, edges), minlength=k).astype(float) if neg.size else np.zeros(k)
    fp = (cp + smooth) / (cp.sum() + smooth * k)
    fn = (cn + smooth) / (cn.sum() + smooth * k)
    return fp / fn


def isotonic_nondecreasing(y, w=None) -> np.ndarray:
    """Weighted pool-adjacent-violators fit: the non-decreasing sequence closest (weighted least squares) to y."""
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    blocks = []                                           # [sum of w*y, sum of w, count]
    for yi, wi in zip(y, w):
        blocks.append([yi * wi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b = blocks.pop(); blocks[-1][0] += b[0]; blocks[-1][1] += b[1]; blocks[-1][2] += b[2]
    out = []
    for s, ws, n in blocks:
        out.extend([s / ws] * n)
    return np.asarray(out, dtype=float)


def lr_table_monotone(pos: np.ndarray, neg: np.ndarray, edges: np.ndarray, smooth: float | None = None,
                      include_zero: bool = False) -> np.ndarray:
    """The evidence ratio of lr_table made non-decreasing in the score over the detection parts (amendment 13): a
    higher detection confidence is never weaker evidence of a person than a lower one, which the raw per-part ratio
    violates where a part holds few people. By default the exact zero (no detection at all) keeps its own ratio,
    since silence is not a point on the score scale; with include_zero the zero is the lowest part of the ordering,
    so silence is never stronger evidence of a person than a detection. Parts are weighted by their total count."""
    raw = lr_table(pos, neg, edges, smooth)
    k = raw.size
    cp = np.bincount(part_index(pos, edges), minlength=k).astype(float) if pos.size else np.zeros(k)
    cn = np.bincount(part_index(neg, edges), minlength=k).astype(float) if neg.size else np.zeros(k)
    out = raw.copy()
    lo = 0 if include_zero else 1
    if k - lo > 1:
        out[lo:] = isotonic_nondecreasing(raw[lo:], cp[lo:] + cn[lo:] + 1.0)
    return out


def score_band(s: float) -> int:
    for i, (lo, hi) in enumerate(config.SCOUT_SCORE_BANDS):
        if lo <= s < hi:
            return i
    return len(config.SCOUT_SCORE_BANDS) - 1


def verifier_part(v) -> np.ndarray:
    """Verifier score parts: the exact zero, then the fixed verifier bands."""
    v = np.asarray(v, dtype=float)
    edges = np.asarray([hi for (lo, hi) in config.VERIFIER_SCORE_BANDS[:-1]], dtype=float)
    idx = 1 + np.searchsorted(edges, v, side="right")
    return np.where(v <= 0.0, 0, idx).astype(int)


N_VERIFIER_PARTS = len(config.VERIFIER_SCORE_BANDS) + 1


class MissModel:
    """Built from one split of the pools (the development split for the policy's statistics and gains). Keyed by bin
    key strings. The paired pools of every split are kept apart in `pairs_by_split` for the simulator's truth draws
    (amendment 7): a calibration or test mission draws its verifier scores from its own split's pairs, never from the
    development pairs that fit the statistic."""

    def __init__(self, pools: dict, pairs: list, split: str = "development", model_scout: str = "scout_rgb",
                 fa_rate: float | None = None, statistic: str = "evidence"):
        """statistic: 'evidence' (the per-part ratio of amendment 9), 'monotone' (amendment 13: the same ratio made
        non-decreasing in the score over the detection parts; the exact zero keeps its own value) or 'monotone_all'
        (the exact zero included as the lowest part of the ordering)."""
        fa_rate = config.FA_TARGET if fa_rate is None else fa_rate
        assert statistic in ("evidence", "monotone", "monotone_all"), statistic
        self.split = split
        self.statistic = statistic
        self.pos, self.neg, self.tau = {}, {}, {}
        self.edges, self.lr, self.lr_raw = {}, {}, {}
        self.models = {}
        for model, by_split in pools.items():
            for b, cell in by_split.get(split, {}).items():
                key = (model, b)
                self.models[b] = model if b not in self.models else self.models[b]
                self.pos[key] = _sorted(cell["positives"])
                self.neg[key] = _sorted(cell["negatives"])
                self.tau[key] = quantile_threshold(self.neg[key], fa_rate)
                self.edges[key] = evidence_edges(self.neg[key])
                self.lr_raw[key] = lr_table(self.pos[key], self.neg[key], self.edges[key])
                self.lr[key] = (lr_table_monotone(self.pos[key], self.neg[key], self.edges[key], include_zero=(statistic == "monotone_all"))
                                if statistic != "evidence" else self.lr_raw[key])
        # paired pool by (kind, scout bin, verifier bin): arrays of (s, v), per split; pairs flagged empty=True (the
        # same-camera looks of amendment 13 at an empty scene) are kept apart in pairs_empty
        self.pairs, self.pairs_empty = defaultdict(list), defaultdict(list)
        by_split, by_split_empty = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
        for p in pairs:
            key = (p["kind"], p["scout_bin"], p["verifier_bin"])
            sv = (float(p["s_scout"]), float(p["s_verifier"]))
            if p.get("empty"):
                by_split_empty[p["split"]][key].append(sv)
                if p["split"] == split:
                    self.pairs_empty[key].append(sv)
                continue
            by_split[p["split"]][key].append(sv)
            if p["split"] == split:
                self.pairs[key].append(sv)
        self.pairs = {k: np.asarray(v, dtype=float) for k, v in self.pairs.items()}
        self.pairs_empty = {k: np.asarray(v, dtype=float) for k, v in self.pairs_empty.items()}
        self.pairs_by_split = {sp: {k: np.asarray(v, dtype=float) for k, v in d.items()} for sp, d in by_split.items()}
        self.pairs_empty_by_split = {sp: {k: np.asarray(v, dtype=float) for k, v in d.items()} for sp, d in by_split_empty.items()}
        self.model_scout = model_scout
        self._cond_cache = {}

    # ------------------------------------------------------------------------------------------------ single look
    def has_bin(self, model: str, b: str) -> bool:
        return (model, b) in self.pos and self.pos[(model, b)].size > 0

    def n_positives(self, model: str, b: str) -> int:
        return int(self.pos.get((model, b), np.zeros(0)).size)

    def m(self, model: str, b: str, s) -> float:
        """Miss curve m_b(s) (amendment 2.3), kept for diagnostics and B4; 1.0 when the bin has no positives."""
        return ecdf(self.pos.get((model, b), np.zeros(0)), s)

    def m_array(self, model: str, b: str, s: np.ndarray) -> np.ndarray:
        xs = self.pos.get((model, b), np.zeros(0))
        if xs.size == 0:
            return np.ones_like(np.asarray(s, dtype=float))
        return np.searchsorted(xs, np.asarray(s, dtype=float), side="right") / xs.size

    def evidence_array(self, model: str, b: str, s) -> np.ndarray:
        """Evidence ratio R_b(s) per cell (amendment 9); infinity (never clearable) when the bin is unknown."""
        key = (model, b)
        s = np.asarray(s, dtype=float)
        if key not in self.lr:
            return np.full(s.shape, np.inf)
        return self.lr[key][part_index(s, self.edges[key])]

    def evidence(self, model: str, b: str, s) -> float:
        return float(self.evidence_array(model, b, np.asarray([s]))[0])

    def candidate_threshold(self, model: str, b: str) -> float:
        return self.tau.get((model, b), 1.0)

    def evidence_table(self, model: str, b: str) -> dict:
        """The partition and the ratio per part, for reports and figures."""
        key = (model, b)
        if key not in self.lr:
            return {}
        return {"edges": self.edges[key].tolist(), "ratio": self.lr[key].tolist(), "ratio_raw": self.lr_raw[key].tolist(), "statistic": self.statistic,
                "share_present": np.bincount(part_index(self.pos[key], self.edges[key]), minlength=len(self.lr[key])).tolist(),
                "share_empty": np.bincount(part_index(self.neg[key], self.edges[key]), minlength=len(self.lr[key])).tolist()}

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

    def verifier_part_shares(self, verifier_model: str, verifier_bin: str) -> tuple:
        """(share of people, share of empty frames) per verifier part, smoothed; from the verifier's own pools."""
        key = (verifier_model, verifier_bin)
        pos, neg = self.pos.get(key, np.zeros(0)), self.neg.get(key, np.zeros(0))
        sm = config.EVIDENCE_SMOOTH
        cp = np.bincount(verifier_part(pos), minlength=N_VERIFIER_PARTS).astype(float) if pos.size else np.zeros(N_VERIFIER_PARTS)
        cn = np.bincount(verifier_part(neg), minlength=N_VERIFIER_PARTS).astype(float) if neg.size else np.zeros(N_VERIFIER_PARTS)
        return (cp + sm) / (cp.sum() + sm * N_VERIFIER_PARTS), (cn + sm) / (cn.sum() + sm * N_VERIFIER_PARTS)

    def conditional_verifier_shares(self, kind: str, scout_bin: str, verifier_bin: str, band: int) -> np.ndarray | None:
        """P(V in part | present, scout score band) from the paired pool of the same person (amendment 9); None when
        the band holds too few pairs (then the unconditional share of people is used, i.e. independence)."""
        ck = (kind, scout_bin, verifier_bin, band)
        if ck in self._cond_cache:
            return self._cond_cache[ck]
        arr = self.pairs.get((kind, scout_bin, verifier_bin))
        out = None
        if arr is not None:
            lo, hi = config.SCOUT_SCORE_BANDS[band]
            sel = arr[(arr[:, 0] >= lo) & (arr[:, 0] < hi), 1]
            if sel.size >= config.N_MIN_PAIRS_PER_CELL:
                sm = config.EVIDENCE_SMOOTH
                c = np.bincount(verifier_part(sel), minlength=N_VERIFIER_PARTS).astype(float)
                out = (c + sm) / (c.sum() + sm * N_VERIFIER_PARTS)
        self._cond_cache[ck] = out
        return out

    def conditional_empty_shares(self, kind: str, scout_bin: str, verifier_bin: str, band: int) -> np.ndarray | None:
        """P(V in part | empty, scout score band) from the empty pairs of the same frame pair (amendment 13); None
        when no empty pairs exist for the bin pair (every scenario before amendment 13) or the band holds too few."""
        ck = ("empty", kind, scout_bin, verifier_bin, band)
        if ck in self._cond_cache:
            return self._cond_cache[ck]
        arr = self.pairs_empty.get((kind, scout_bin, verifier_bin))
        out = None
        if arr is not None:
            lo, hi = config.SCOUT_SCORE_BANDS[band]
            sel = arr[(arr[:, 0] >= lo) & (arr[:, 0] < hi), 1]
            if sel.size >= config.N_MIN_PAIRS_PER_CELL:
                sm = config.EVIDENCE_SMOOTH
                c = np.bincount(verifier_part(sel), minlength=N_VERIFIER_PARTS).astype(float)
                out = (c + sm) / (c.sum() + sm * N_VERIFIER_PARTS)
        self._cond_cache[ck] = out
        return out

    def verifier_lr(self, kind: str | None, scout_bin: str | None, verifier_bin: str, verifier_model: str, v, s=None,
                    conditional: bool = True) -> np.ndarray:
        """Likelihood ratio of the verifier score parts: conditioned on the scout score band of each cell when
        `conditional` (the paired statistic), unconditional otherwise (the independence ablation and the
        verifier-only statistic). The empty side is conditioned too where empty pairs exist (amendment 13)."""
        v = np.asarray(v, dtype=float)
        fp, fn = self.verifier_part_shares(verifier_model, verifier_bin)
        parts = verifier_part(v)
        if not conditional or s is None or kind is None:
            return fp[parts] / fn[parts]
        s = np.asarray(s, dtype=float)
        out = np.empty(v.shape, dtype=float)
        bands = np.asarray([score_band(float(x)) for x in np.atleast_1d(s)]).reshape(v.shape)
        for band in np.unique(bands):
            cond = self.conditional_verifier_shares(kind, scout_bin, verifier_bin, int(band))
            cond_e = self.conditional_empty_shares(kind, scout_bin, verifier_bin, int(band))
            share = fp if cond is None else cond
            share_e = fn if cond_e is None else cond_e
            sel = bands == band
            out[sel] = share[parts[sel]] / share_e[parts[sel]]
        return out

    def evidence_pair_array(self, kind: str, scout_bin: str, verifier_bin: str, verifier_model: str, s, v,
                            conditional: bool = True) -> np.ndarray:
        """R_{b,b'}(s, v): the scout's evidence times the verifier's conditional likelihood ratio (amendment 9)."""
        s = np.asarray(s, dtype=float); v = np.asarray(v, dtype=float)
        return self.evidence_array(self.model_scout, scout_bin, s) * self.verifier_lr(kind, scout_bin, verifier_bin, verifier_model, v, s, conditional)

    def evidence_pair(self, kind: str, scout_bin: str, verifier_bin: str, verifier_model: str, s: float, v: float,
                      conditional: bool = True) -> float:
        return float(self.evidence_pair_array(kind, scout_bin, verifier_bin, verifier_model, np.asarray([s]), np.asarray([v]), conditional)[0])

    def evidence_verifier_only(self, verifier_model: str, verifier_bin: str, v) -> np.ndarray:
        """The single-UAV statistic: the verifier's own unconditional likelihood ratio, the scout's look ignored."""
        return self.verifier_lr(None, None, verifier_bin, verifier_model, v, None, conditional=False)

    def joint(self, kind: str, scout_bin: str, verifier_bin: str, s, v) -> float:
        """Joint miss share m_{b,b'}(s, v) on the paired pool (diagnostics; 1.0 when no pairs exist)."""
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
                             rng: np.random.Generator, k: int | None = None, empty: bool = False):
        """Simulator truth (amendment 7): one verifier score for a present person whose scout score is s, drawn from
        the k paired looks of `split` whose scout score is nearest to s. None when that split holds fewer than k pairs
        for the bin pair (the caller falls back to the split's positive pool). With empty=True the draw is from the
        split's empty pairs (amendment 13: the second look at an empty cell by the same camera); None when the split
        holds none, so every scenario before amendment 13 keeps its independent empty draw."""
        k = config.TRUTH_NEIGHBOURS if k is None else k
        source = self.pairs_empty_by_split if empty else self.pairs_by_split
        arr = source.get(split, {}).get((kind, scout_bin, verifier_bin))
        if arr is None or arr.shape[0] < k:
            return None
        idx = np.argpartition(np.abs(arr[:, 0] - s), k - 1)[:k]
        return float(rng.choice(arr[idx, 1]))

    def sample_empty_given_scout(self, kind: str, scout_bin: str, verifier_bin: str, s: float, rng: np.random.Generator,
                                 n: int = 1):
        """Second-look scores at an empty cell from the empty pairs conditioned on the scout score band (amendment 13);
        None when no empty pairs exist for the bin pair or the band is thin."""
        arr = self.pairs_empty.get((kind, scout_bin, verifier_bin))
        if arr is None:
            return None
        band = score_band(s)
        lo, hi = config.SCOUT_SCORE_BANDS[band]
        sel = arr[(arr[:, 0] >= lo) & (arr[:, 0] < hi), 1]
        if sel.size < config.N_MIN_PAIRS_PER_CELL:
            return None
        return rng.choice(sel, size=n, replace=True)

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

    def silence_table(self, kind: str, scout_bin: str, verifier_bin: str, verifier_model: str) -> dict:
        """What a silent second look is worth (amendment 9): the verifier's likelihood ratio for its lowest part,
        conditioned on each scout band, against the unconditional ratio."""
        fp, fn = self.verifier_part_shares(verifier_model, verifier_bin)
        rows = {}
        for band in range(len(config.SCOUT_SCORE_BANDS)):
            cond = self.conditional_verifier_shares(kind, scout_bin, verifier_bin, band)
            rows[str(band)] = {"n_pairs": self.n_pairs(kind, scout_bin, verifier_bin, band),
                               "lr_silent_conditional": None if cond is None else float(cond[0] / fn[0]),
                               "lr_low_conditional": None if cond is None else float(cond[1] / fn[1])}
        return {"lr_silent_unconditional": float(fp[0] / fn[0]), "lr_low_unconditional": float(fp[1] / fn[1]), "by_scout_band": rows}

    # -------------------------------------------------------------------------------------------- presence weight
    def presence_weight(self, scout_bin: str, s: float, prior: float) -> float:
        """Posterior presence weight from the prior and the scout's evidence ratio (amendment 9)."""
        ratio = self.evidence(self.model_scout, scout_bin, float(s))
        if not np.isfinite(ratio):
            return 1.0
        return float(prior * ratio / (prior * ratio + (1.0 - prior)))

    # ------------------------------------------------------------------------------------------------------- gain
    def gain(self, kind: str, scout_bin: str, verifier_bin: str, verifier_model: str, s: float, prior: float,
             lam0: float, k_frames: int = 1, n_draw: int = 200, rng: np.random.Generator | None = None,
             find_value: float | None = None) -> dict:
        """Expected gain of one second look at a non-candidate cell with scout score s (plan v1, Eq. 8; amendments
        2.4, 2.5, 2.10 and 9). A present person is resolved when the verifier finds them (score at or above tau_V);
        an empty cell is resolved when the evidence after the maximum of k negative verifier draws falls to or below
        lambda_0. gain = w * find_value * P(found | present) + (1 - w) * P(cleared | empty), where find_value is the
        number of cells one person accounts for (1 / prior by default). Reason 'thin' when the scout band holds too
        few pairs for a conditional estimate."""
        rng = np.random.default_rng(config.NS_DEV) if rng is None else rng
        tau_v = self.candidate_threshold(verifier_model, verifier_bin)
        vs = self.sample_verifier_given_scout(kind, scout_bin, verifier_bin, s, rng, n_draw)
        if vs is None:
            return {"gain": 0.0, "present_part": 0.0, "empty_part": 0.0, "reason": "thin", "weight": prior}
        w = self.presence_weight(scout_bin, s, prior)
        fv = (1.0 / max(prior, 1e-9)) if find_value is None else find_value
        found = float((vs >= tau_v).mean())
        neg = self.neg.get((verifier_model, verifier_bin), np.zeros(0))
        paired_empty = self.sample_empty_given_scout(kind, scout_bin, verifier_bin, s, rng, n_draw)   # amendment 13
        if paired_empty is not None:
            ev = self.evidence_pair_array(kind, scout_bin, verifier_bin, verifier_model, np.full(paired_empty.size, s), paired_empty)
            cleared = float((ev <= lam0).mean())
        elif neg.size:
            draws = rng.choice(neg, size=(n_draw, max(1, k_frames)), replace=True).max(axis=1)
            ev = self.evidence_pair_array(kind, scout_bin, verifier_bin, verifier_model, np.full(draws.size, s), draws)
            cleared = float((ev <= lam0).mean())
        else:
            cleared = 0.0
        return {"gain": w * fv * found + (1 - w) * cleared, "present_part": found, "empty_part": cleared, "reason": "ok", "weight": w}


def frames_per_cell(scout_alt_band: int | None, verifier_alt_band: int | None) -> int:
    """k = ceil(scout footprint area / verifier footprint area) from the band mid-altitudes (amendment 2.4);
    1 when either altitude is unrecorded."""
    if scout_alt_band is None or verifier_alt_band is None:
        return 1
    hs = sum(config.ALT_BANDS_M[scout_alt_band]) / 2.0
    hv = sum(config.ALT_BANDS_M[verifier_alt_band]) / 2.0
    return int(np.ceil((hs / hv) ** 2)) if hv > 0 else 1
