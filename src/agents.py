"""Verifier agents, the sequential single-item auction and the mission loop (plan v1, Sections 4.6 to 4.8; amendment
2.4 and 2.5).

After the scout pass (simulator.make_mission) every cell holds a scout score s and the statistic r = m_b(s). A fleet of
verifiers then takes second looks. Candidate cells (s at or above tau_S) are visited first: a present person is found
when the verifier score reaches tau_V, a false alarm is dismissed; either way the cell is resolved and never cleared.
Clearance looks go to open cells (not candidate, not refused, not clearable at the development level lambda_0, with a
positive expected gain). The auction: the coordinator announces the open cells; each verifier bids the marginal cost of
adding a cell to the end of its route (travel plus dwell); the cell with the best gain per cost that fits its bidder's
budget is awarded; the winner extends its route; rounds repeat until no bid fits. Messages: one bid per verifier per
round plus one award; a broadcast scheme would send one bid per verifier per open cell per round. Executing a look at
a present person draws the verifier score from the paired pool conditioned on the scout score band (the truth is always
paired); at an empty cell it is the maximum of k negative draws. The statistic after the look depends on the policy:
the paired joint m_{b,b'}(s, v) for SweepBound, the product of marginals for the independence ablation, the verifier
marginal alone for the single-UAV baseline. The exact reference allocator solves the assignment (plan v1, Eq. 9) with
fixed costs from the verifiers' start positions by mixed-integer programming."""
from __future__ import annotations

import math

import numpy as np

import config
import estimate


# ------------------------------------------------------------------------------------------------- flight geometry
def cell_size_m(scout_alt_band) -> float:
    """Cell side = scout footprint width 2 h tan(theta / 2) at the band's mid altitude (plan v1, Eq. 1); 60 m when the
    altitude is unrecorded (a typical survey footprint for an 84 degree lens at 35 m)."""
    if scout_alt_band is None:
        return 60.0
    h = sum(config.ALT_BANDS_M[scout_alt_band]) / 2.0
    return 2.0 * h * math.tan(math.radians(config.CAMERA_HFOV_DEG) / 2.0)


def scout_pass_seconds(grid, cell_m: float, n_scouts: int | None = None) -> float:
    n_scouts = config.N_SCOUTS if n_scouts is None else n_scouts
    return grid[0] * grid[1] * cell_m / config.SCOUT_SPEED_MPS / max(1, n_scouts)


def cell_xy(idx: np.ndarray, grid) -> np.ndarray:
    return np.stack([idx // grid[1], idx % grid[1]], axis=1).astype(float)


# ------------------------------------------------------------------------------------------------------------ fleet
class Verifier:
    def __init__(self, vid: int, pos, budget: float, speed: float, dwell: float):
        self.id, self.pos, self.budget, self.speed, self.dwell = vid, np.asarray(pos, dtype=float), float(budget), speed, dwell
        self.used, self.route, self.alive = 0.0, [], True

    def cost_to(self, cells_xy: np.ndarray, cell_m: float) -> np.ndarray:
        d = np.sqrt(((cells_xy - self.pos[None, :]) ** 2).sum(axis=1)) * cell_m
        return d / self.speed + self.dwell


def verifier_budget_s(grid, cell_m: float) -> float:
    """Flight seconds per verifier (amendment 8): a fixed multiple of the scout pass time of the same grid."""
    return config.VERIFIER_BUDGET_RATIO * scout_pass_seconds(grid, cell_m)


def make_fleet(scenario: dict, grid, n: int | None = None, budget: float | None = None, cell_m: float | None = None) -> list:
    """Verifiers start at the grid corners; dwell is k frames times the per-frame dwell (amendment 2.4); the budget is
    the scout pass time of the grid unless given (amendment 8)."""
    n = (config.N_VERIFIERS.get(scenario["verifier_model"] or "", 2) if n is None else n)
    cell_m = cell_size_m(scenario["scout_alt"]) if cell_m is None else cell_m
    budget = verifier_budget_s(grid, cell_m) if budget is None else budget
    corners = [(0.0, 0.0), (grid[0] - 1.0, grid[1] - 1.0), (0.0, grid[1] - 1.0), (grid[0] - 1.0, 0.0)]
    dwell = config.VERIFIER_DWELL_S * max(1, scenario.get("k_frames", 1))
    return [Verifier(i, corners[i % 4], budget, config.VERIFIER_SPEED_MPS, dwell) for i in range(n)]


# ---------------------------------------------------------------------------------------------------------- gains
def gain_table(model: estimate.MissModel, scenario: dict, lam0: float | None, rng: np.random.Generator, n_draw: int = 2000) -> dict:
    """present_part (the chance the verifier finds a present person) and empty_part (the chance an empty cell's
    evidence falls to or below lambda_0) per (scout bin, scout score part), computed once per scenario on the
    development model (amendment 9). The per-cell gain is w * find_value * present_part + (1 - w) * empty_part with
    w the cell's presence weight and find_value the cells one person accounts for."""
    lam0 = scenario.get("lambda0") if lam0 is None else lam0
    assert lam0 is not None, "the scenario has no development level lambda_0 (notebook 03 writes reports/03_levels.json)"
    table = {}
    for sb, vb in scenario["verifier_bin_of"].items():
        edges = model.edges.get((scenario["scout_model"], sb), np.zeros(0))
        reps = [0.0] + [float(x) for x in (np.concatenate([[1e-6], edges]) + np.concatenate([edges, [1.0]])) / 2.0]   # one representative score per part
        for part, s_rep in enumerate(reps):
            g = model.gain(scenario["kind"], sb, vb, scenario["verifier_model"], min(0.999, s_rep), prior=0.01, lam0=lam0,
                           k_frames=scenario.get("k_frames", 1), n_draw=n_draw, rng=rng)
            table[(sb, part)] = (g["present_part"], g["empty_part"], g["reason"])
    return table


def cell_gains(mission: dict, scenario: dict, model: estimate.MissModel, table: dict) -> np.ndarray:
    g = np.zeros(mission["s"].size, dtype=float)
    k_expected = float(max(mission["pi"].sum(), 1e-9))
    find_value = mission["s"].size / k_expected                       # cells one person accounts for (amendment 9)
    for bi, sb in enumerate(scenario["scout_bins"]):
        if sb not in scenario["verifier_bin_of"]:
            continue
        mask = mission["bins"] == bi
        if not mask.any():
            continue
        key = (scenario["scout_model"], sb)
        parts = estimate.part_index(mission["s"], model.edges.get(key, np.zeros(0)))
        for part in np.unique(parts[mask]):
            sel = mask & (parts == part)
            pp, ep, reason = table.get((sb, int(part)), (0.0, 0.0, "thin"))
            if reason != "ok":
                continue
            w = np.array([model.presence_weight(sb, float(s), float(p)) for s, p in zip(mission["s"][sel], mission["pi"][sel])])
            g[sel] = w * find_value * pp + (1 - w) * ep
    return g


# -------------------------------------------------------------------------------------------------------- auction
def auction(open_idx: np.ndarray, value: np.ndarray, fleet: list, grid, cell_m: float, rule: str = "gain_per_cost") -> dict:
    """Sequential single-item auction. value: the coordinator's value of each open cell (gain, or a priority).
    rule 'gain_per_cost' awards the best value per marginal cost; 'value_only' awards the highest value to the cheapest
    bidder that can afford it (greedy revisit by lowest score, B6). Returns awards {verifier id: [cell indices]} and
    message counts."""
    open_idx = np.asarray(open_idx, dtype=int)
    value = np.asarray(value, dtype=float)
    remaining = np.ones(open_idx.size, dtype=bool)
    awards = {v.id: [] for v in fleet}
    messages, broadcast, rounds = 0, 0, 0
    xy = cell_xy(open_idx, grid)
    while True:
        best = None
        n_open = int(remaining.sum())
        if n_open == 0:
            break
        for v in fleet:
            if not v.alive:
                continue
            cost = v.cost_to(xy, cell_m)
            fits = remaining & (v.used + cost <= v.budget)
            if not fits.any():
                continue
            messages += 1
            broadcast += n_open
            if rule == "gain_per_cost":
                score = np.where(fits, value / cost, -np.inf)
            else:
                score = np.where(fits, value - 1e-6 * cost, -np.inf)
            j = int(np.argmax(score))
            if best is None or score[j] > best[0]:
                best = (score[j], j, v, float(cost[j]))
        if best is None or not np.isfinite(best[0]) or best[0] <= 0:
            break
        _, j, v, c = best
        v.route.append(int(open_idx[j])); v.used += c; v.pos = xy[j]
        remaining[j] = False
        awards[v.id].append(int(open_idx[j]))
        messages += 1
        rounds += 1
    return {"awards": awards, "messages": messages, "broadcast_messages": broadcast, "rounds": rounds}


def exact_allocation(open_idx: np.ndarray, value: np.ndarray, fleet: list, grid, cell_m: float, time_limit: float = 60.0) -> dict:
    """Reference allocator for plan v1 Eq. (9) with the real route costs: a team orienteering programme. Each verifier
    follows an open route from its position; a visited cell costs the travel into it plus the dwell; routes must fit
    the remaining budgets; a cell is visited by at most one verifier; the objective is the summed value of visited
    cells. Mixed-integer programme with Miller-Tucker-Zemlin ordering variables, solved by HiGHS through SciPy."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    open_idx = np.asarray(open_idx, dtype=int)
    m, k = open_idx.size, len(fleet)
    awards = {v.id: [] for v in fleet}
    if m == 0 or k == 0:
        return {"awards": awards, "status": "empty", "objective": 0.0}
    xy = cell_xy(open_idx, grid)
    travel = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2)) * cell_m          # m x m seconds / speed below
    # variable layout per verifier i: y[i, c] (m), start[i, c] (m), edge[i, c, c'] (m * m, diagonal unused); then u[c] (m)
    per = m + m + m * m
    n_var = k * per + m
    def iy(i, c): return i * per + c
    def ist(i, c): return i * per + m + c
    def ie(i, c, d): return i * per + 2 * m + c * m + d
    def iu(c): return k * per + c
    cost = np.zeros(n_var)
    for i in range(k):
        cost[iy(i, 0):iy(i, 0) + m] = -np.asarray(value, dtype=float)
    rows, lo, hi = [], [], []
    A = lil_matrix((0, n_var))
    cons = []
    def add(coefs: dict, l, h):
        cons.append((coefs, l, h))
    for i, v in enumerate(fleet):
        sp = v.speed
        add({ist(i, c): 1.0 for c in range(m)}, -np.inf, 1.0)                                   # at most one route start
        for c in range(m):
            inflow = {ist(i, c): 1.0}
            for d in range(m):
                if d != c:
                    inflow[ie(i, d, c)] = 1.0
            inflow[iy(i, c)] = -1.0
            add(inflow, 0.0, 0.0)                                                                # inflow equals visit
            outflow = {ie(i, c, d): 1.0 for d in range(m) if d != c}
            outflow[iy(i, c)] = -1.0
            add(outflow, -np.inf, 0.0)                                                           # outflow at most visit
        budget = {}
        for c in range(m):
            budget[ist(i, c)] = float(np.sqrt(((xy[c] - v.pos) ** 2).sum()) * cell_m / sp)
            budget[iy(i, c)] = float(v.dwell)
            for d in range(m):
                if d != c:
                    budget[ie(i, c, d)] = float(travel[c, d] / sp)
        add(budget, -np.inf, float(v.budget - v.used))
        for c in range(m):
            for d in range(m):
                if d != c:
                    add({iu(c): 1.0, iu(d): -1.0, ie(i, c, d): float(m)}, -np.inf, float(m - 1))  # MTZ: no subtours
    for c in range(m):
        add({iy(i, c): 1.0 for i in range(k)}, -np.inf, 1.0)                                    # one verifier per cell
    A = lil_matrix((len(cons), n_var))
    lo, hi = np.zeros(len(cons)), np.zeros(len(cons))
    for r, (coefs, l, h) in enumerate(cons):
        for j, val in coefs.items():
            A[r, j] = val
        lo[r], hi[r] = l, h
    integrality = np.ones(n_var); integrality[k * per:] = 0
    lb, ub = np.zeros(n_var), np.ones(n_var)
    lb[k * per:], ub[k * per:] = 1.0, float(m)
    res = milp(cost, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": time_limit})
    if res.x is None:
        return {"awards": awards, "status": res.message, "objective": None}
    x = res.x
    for i, v in enumerate(fleet):
        starts = [c for c in range(m) if x[ist(i, c)] > 0.5]
        route = []
        if starts:
            c = starts[0]; route.append(c); seen = {c}
            while True:
                nxt = [d for d in range(m) if d != c and x[ie(i, c, d)] > 0.5 and d not in seen]
                if not nxt:
                    break
                c = nxt[0]; route.append(c); seen.add(c)
        v.route = [int(open_idx[c]) for c in route]
        awards[v.id] = list(v.route)
        spent = 0.0; pos = v.pos
        for c in route:
            spent += float(np.sqrt(((xy[c] - pos) ** 2).sum()) * cell_m / v.speed) + v.dwell; pos = xy[c]
        v.used += spent; v.pos = pos
    return {"awards": awards, "status": "optimal" if res.success else res.message, "objective": float(-res.fun) if res.fun is not None else None,
            "time_limit_hit": bool(res.status == 1)}


# --------------------------------------------------------------------------------------------------- second looks
def execute_look(cell: int, mission: dict, scenario: dict, model: estimate.MissModel, pools_split: dict, rng, statistic: str):
    """Returns (verifier score, new statistic r, found). The truth for a present person is the paired pool of the
    mission's own split (amendment 7); the statistic r is the development model's."""
    bi = int(mission["bins"][cell]); sb = scenario["scout_bins"][bi]; vb = scenario["verifier_bin_of"].get(sb)
    s = float(mission["s"][cell])
    vmodel = scenario["verifier_model"]
    tau_v = model.candidate_threshold(vmodel, vb)
    if mission["present"][cell]:
        draw = model.truth_verifier_score(scenario["kind"], sb, vb, s, mission["split"], rng)
        if draw is None:                                     # too few pairs in this split: fall back to the bin's positive pool
            pos = pools_split.get(vmodel, {}).get(vb, {}).get("positives") or [0.0]
            v = float(rng.choice(np.asarray(pos, dtype=float)))
        else:
            v = draw
    else:
        draw = model.truth_verifier_score(scenario["kind"], sb, vb, s, mission["split"], rng, empty=True)   # amendment 13: same frame pair
        if draw is None:                                     # no empty pairs for this scenario: independent draw from the bin's empty pool
            neg = pools_split.get(vmodel, {}).get(vb, {}).get("negatives") or [0.0]
            v = float(rng.choice(np.asarray(neg, dtype=float), size=max(1, scenario.get("k_frames", 1))).max())
        else:
            v = draw
    if statistic == "paired":                                 # amendment 9: scout evidence times the conditional verifier ratio
        r = model.evidence_pair(scenario["kind"], sb, vb, vmodel, s, v, conditional=True)
    elif statistic == "independent":                          # ablation: the unconditional verifier ratio
        r = model.evidence_pair(scenario["kind"], sb, vb, vmodel, s, v, conditional=False)
    else:                                                     # 'verifier_only': the last look decides (single-UAV baseline)
        r = float(model.evidence_verifier_only(vmodel, vb, np.asarray([v]))[0])
    return v, float(r), bool(v >= tau_v)


# ----------------------------------------------------------------------------------------------------- mission loop
def run_mission(mission: dict, scenario: dict, model: estimate.MissModel, pools_split: dict, policy: str, lam0: float | None,
                table: dict | None, rng: np.random.Generator, drop_agent: bool = False, n_verifiers: int | None = None,
                budget: float | None = None, cell_scale: float = 1.0) -> dict:
    """policy: 'scout_only' | 'sweepbound' (auction by gain per cost, paired statistic) | 'independent' (same auction,
    product-of-marginals statistic) | 'greedy_lowest' (B6: lowest scout score first) | 'exact' (B7 reference allocator)
    | 'single_uav' (B5: one verifier-altitude UAV, lowest scores first, verifier-marginal statistic) | 'second_pass'
    (the C2 comparator of amendment 2.8: the same fleet and budgets, lowest scores first, the second look's own marginal
    statistic, no paired model and no gain-based auction) | 'fixed_threshold' (B3: revisit cells with scout score above
    a fixed threshold, clear at a fixed verifier confidence).
    Returns per-cell arrays (r_final, relooked, found, candidate) and mission accounting."""
    grid = tuple(mission["grid"])
    n = mission["s"].size
    lam0 = scenario.get("lambda0") if lam0 is None else lam0
    if lam0 is None and policy != "scout_only" and scenario.get("kind"):
        raise ValueError("no development level lambda_0 for the scenario (notebook 03 writes reports/03_levels.json)")
    cell_m = cell_size_m(scenario["scout_alt"]) * cell_scale        # cell_scale: the cell-size ablation (half or double footprint)
    r_final = mission["r"].astype(float).copy()
    v_score = np.full(n, np.nan, dtype=float)
    relooked = np.zeros(n, dtype=bool); found = np.zeros(n, dtype=bool); candidate = mission["candidate"].copy()
    acc = {"policy": policy, "scout_seconds": scout_pass_seconds(grid, cell_m), "verifier_seconds": 0.0, "looks": 0, "empty_looks": 0,
           "candidate_looks": 0, "messages": 0, "broadcast_messages": 0, "rounds": 0, "dropped": None, "returned_cells": 0}
    if policy == "scout_only" or not scenario.get("kind"):
        return {"r_final": r_final, "v": v_score, "relooked": relooked, "found": found, "candidate": candidate, "accounting": acc}
    fleet = make_fleet(scenario, grid, n=(1 if policy == "single_uav" else n_verifiers), budget=budget, cell_m=cell_m)
    statistic = {"sweepbound": "paired", "exact": "paired", "greedy_lowest": "paired", "independent": "independent",
                 "single_uav": "verifier_only", "second_pass": "verifier_only", "fixed_threshold": "verifier_only"}[policy]
    # 1. candidate confirmation first (amendment 2.5): priority auction by cost alone
    cand_idx = np.flatnonzero(candidate & ~mission["refused"])
    if cand_idx.size:
        a = auction(cand_idx, np.ones(cand_idx.size), fleet, grid, cell_m, rule="gain_per_cost")
        acc["messages"] += a["messages"]; acc["broadcast_messages"] += a["broadcast_messages"]; acc["rounds"] += a["rounds"]
        for v in fleet:
            for c in v.route:
                _, _, hit = execute_look(c, mission, scenario, model, pools_split, rng, statistic)
                found[c] = hit; acc["candidate_looks"] += 1; acc["looks"] += 1
                if not mission["present"][c]:
                    acc["empty_looks"] += 1
            v.route = []
    # 2. clearance looks
    base_open = ~candidate & ~mission["refused"]
    if policy == "fixed_threshold":
        open_mask = base_open & (mission["s"] >= config.B3_REVISIT_SCORE)
        value = mission["s"][open_mask]
        rule = "value_only"
    elif policy in ("single_uav", "greedy_lowest", "second_pass"):
        open_mask = base_open & (mission["r"] > lam0)
        value = 1.0 - mission["s"][open_mask]                 # lowest scout score first
        rule = "value_only"
    else:
        g = cell_gains(mission, scenario, model, table) if table is not None else np.zeros(n)
        open_mask = base_open & (mission["r"] > lam0) & (g > 0)
        value = g[open_mask]
        rule = "gain_per_cost"
    open_idx = np.flatnonzero(open_mask)
    if open_idx.size:
        if policy == "exact":
            a = exact_allocation(open_idx, value, fleet, grid, cell_m)
            acc["exact_status"] = a.get("status")
        else:
            a = auction(open_idx, value, fleet, grid, cell_m, rule=rule)
            acc["messages"] += a["messages"]; acc["broadcast_messages"] += a["broadcast_messages"]; acc["rounds"] += a["rounds"]
        # execution, with an optional agent loss half-way through its budget
        returned = []
        for v in fleet:
            half = len(v.route) // 2
            for k_i, c in enumerate(v.route):
                if drop_agent and v.id == 0 and len(v.route) >= 2 and k_i == half:   # agent loss half-way through its route
                    v.alive = False; acc["dropped"] = v.id; returned = v.route[k_i:]; v.route = v.route[:k_i]
                    break
                vscore, r_new, hit = execute_look(c, mission, scenario, model, pools_split, rng, statistic)
                r_final[c] = r_new; v_score[c] = vscore; relooked[c] = True; found[c] = hit
                if hit:
                    candidate[c] = True                        # a verifier detection: reported, never cleared
                acc["looks"] += 1
                if not mission["present"][c]:
                    acc["empty_looks"] += 1
        if returned:
            acc["returned_cells"] = len(returned)
            rest = [v for v in fleet if v.alive]
            if rest:
                ret = np.asarray(returned, dtype=int)
                a2 = auction(ret, value[np.searchsorted(open_idx, ret)] if rule != "value_only" else (1.0 - mission["s"][ret]),
                             rest, grid, cell_m, rule=rule)
                acc["messages"] += a2["messages"]; acc["broadcast_messages"] += a2["broadcast_messages"]; acc["rounds"] += a2["rounds"]
                for v in rest:
                    for c in a2["awards"][v.id]:
                        vscore, r_new, hit = execute_look(c, mission, scenario, model, pools_split, rng, statistic)
                        r_final[c] = r_new; v_score[c] = vscore; relooked[c] = True; found[c] = hit
                        if hit:
                            candidate[c] = True
                        acc["looks"] += 1
                        if not mission["present"][c]:
                            acc["empty_looks"] += 1
    acc["verifier_seconds"] = float(sum(v.used for v in fleet))
    acc["budget_total"] = float(sum(v.budget for v in fleet))
    return {"r_final": r_final, "v": v_score, "relooked": relooked, "found": found, "candidate": candidate, "accounting": acc}


def people_r_by_bin(mission: dict, scenario: dict, result: dict) -> dict:
    """Per-person statistics after the policy ran: candidates (including verifier finds) and refused cells never clear."""
    rv = result["r_final"].astype(float).copy()
    rv[result["candidate"] | mission["refused"]] = np.inf
    out = {}
    for bi, b in enumerate(scenario["scout_bins"]):
        mask = (mission["bins"] == bi) & mission["present"]
        if mask.any():
            out[b] = rv[mask].tolist()
    return out


def summarise(mission: dict, scenario: dict, result: dict, lam_by_bin: dict) -> dict:
    """Clearance at the certified levels plus the accounting."""
    rv = result["r_final"].astype(float)
    cleared = np.zeros(rv.size, dtype=bool)
    blocked = result["candidate"] | mission["refused"]
    for bi, b in enumerate(scenario["scout_bins"]):
        lam = lam_by_bin.get(b)
        mask = (mission["bins"] == bi) & ~blocked
        if lam is not None:
            cleared[mask] = rv[mask] <= lam
    k = int(mission["present"].sum())
    missed = int((cleared & mission["present"]).sum())
    acc = result["accounting"]
    return {"cleared_frac": float(cleared.mean()), "missed_frac": missed / max(k, 1), "missed": missed, "people": k,
            "found": int((result["found"] & mission["present"]).sum()), "candidates": int(result["candidate"].sum()),
            "refused_frac": float(mission["refused"].mean()), "uncleared_frac": float((~cleared & ~result["candidate"]).mean()),
            "relooked_frac": float(result["relooked"].mean()),
            "flight_seconds": acc["scout_seconds"] + acc["verifier_seconds"], "verifier_seconds": acc["verifier_seconds"],
            "looks": acc["looks"], "empty_looks": acc["empty_looks"], "candidate_looks": acc["candidate_looks"],
            "messages": acc["messages"], "broadcast_messages": acc["broadcast_messages"], "dropped": acc["dropped"],
            "returned_cells": acc["returned_cells"]}


# ------------------------------------------------------------------------------------------------ certificate map
CODES = {"uncleared": 0, "cleared": 1, "candidate": 2, "refused": 3}


def certificate_map(mission: dict, scenario: dict, result: dict, lam_by_bin: dict) -> dict:
    """The three-colour map (plan v1, Section 4.10) with the reasons for every uncleared cell: risk above lambda_hat,
    no calibration for the bin (refused), budget exhausted (open cell that got no second look). Candidates (scout or
    verifier detections) are reported, not cleared."""
    rv = result["r_final"].astype(float)
    n = rv.size
    code = np.zeros(n, dtype=np.int8)
    reason = np.full(n, "", dtype=object)
    for bi, b in enumerate(scenario["scout_bins"]):
        lam = (lam_by_bin.get(b) or {}).get("lambda") if isinstance(lam_by_bin.get(b), dict) else lam_by_bin.get(b)
        mask = mission["bins"] == bi
        if lam is None:
            code[mask] = CODES["refused"]; reason[mask] = "no calibration for this bin"
            continue
        clear = mask & (rv <= lam) & ~result["candidate"] & ~mission["refused"]
        code[clear] = CODES["cleared"]
        above = mask & (rv > lam) & ~result["candidate"] & ~mission["refused"]
        reason[above & result["relooked"]] = "risk above lambda after a second look"
        reason[above & ~result["relooked"]] = "risk above lambda, no second look (budget)"
    code[result["candidate"]] = CODES["candidate"]; reason[result["candidate"]] = "detection reported to the operator"
    code[mission["refused"]] = CODES["refused"]; reason[mission["refused"]] = "no calibration for this bin"
    from collections import Counter
    return {"code": code.reshape(mission["grid"]), "reasons": dict(Counter(r for r in reason if r)),
            "cleared_frac": float((code == 1).mean()), "lambda": {b: ((lam_by_bin.get(b) or {}).get("lambda") if isinstance(lam_by_bin.get(b), dict) else lam_by_bin.get(b)) for b in scenario["scout_bins"]}}
