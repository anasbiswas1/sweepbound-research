"""Paper result figures from the committed reports (reports/05_test_results.json, 06_*.json), paper names, 600 dpi,
no pink. Usage: python make_result_figures.py <repo_dir> <out_dir>"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
DPI = 600
SCEN = {"scout_alt_None": "Land (WiSARD): visual scout, thermal verifiers", "scout_alt_1": "Sea (MOBDrone): visual scout"}
NAMES = {"sweepbound": "SweepBound", "scout_only": "Scout-only certificate", "independent": "Independence model",
         "sweepbound_drop": "SweepBound, one verifier lost", "second_pass": "Second pass by score", "greedy_lowest": "B6 greedy revisit",
         "single_uav": "B5 single-UAV certified", "low_lawnmower": "B2 low lawnmower", "b0_visited": "B0 visited means cleared",
         "b1_assumed_pod": "B1 assumed POD 0.8", "b1_pod_table": "B1 POD table", "b3_fixed": "B3 fixed threshold",
         "b4_platt": "B4 Platt-calibrated POD"}
ORDER = ["sweepbound", "sweepbound_drop", "independent", "scout_only", "single_uav", "second_pass", "greedy_lowest",
         "b4_platt", "b3_fixed", "b1_pod_table", "b1_assumed_pod", "b0_visited", "low_lawnmower"]
CERTIFIED = {"sweepbound", "sweepbound_drop", "independent", "scout_only", "single_uav"}
GREEN, ORANGE, BLUE, GREY, RED = "#2f855a", "#dd6b20", "#2b6cb0", "#718096", "#c53030"

T = json.load(open(REPO / "reports" / "05_test_results.json"))
alphas = [float(a) for a in T["alphas"]]
scen_keys = [k for k in ("scout_alt_None", "scout_alt_1") if k in T["per_scenario"]]


def fig_validity(alpha=0.05):
    """Column-width validity figure: land and sea panels stacked, sharing the x axis."""
    a = str(alpha)
    skip = {"b1_pod_table", "second_pass"}          # duplicates of B1 assumed POD and B6 in Table III
    panels = [(sk, [p for p in ORDER if p in T["per_scenario"][sk] and p not in skip]) for sk in scen_keys]
    fig, axes = plt.subplots(len(panels), 1, figsize=(3.45, 3.5), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [len(pols) for _, pols in panels]})
    XMAX = 14.0
    for ax, (sk, pols) in zip(axes[:, 0], panels):
        res = T["per_scenario"][sk]
        ys = np.arange(len(pols))[::-1]
        for y, p in zip(ys, pols):
            r = res[p][a]
            m, lo, hi = 100 * r["missed"], 100 * r["missed_lo"], 100 * r["missed_hi"]
            col = GREEN if m <= 100 * alpha else ORANGE
            ax.barh(y, min(m, XMAX), color=col, height=0.66, alpha=0.95 if p in CERTIFIED else 0.75)
            if m <= XMAX:
                ax.errorbar(m, y, xerr=[[max(0, m - lo)], [max(0, hi - m)]], fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
                ax.text(min(hi, XMAX - 1.5) + 0.2, y, f"{m:.1f}", va="center", fontsize=6)
            else:
                ax.text(XMAX - 0.2, y, f"{m:.0f} (off scale)", va="center", ha="right", fontsize=6, color="white", fontweight="bold")
        ax.axvline(100 * alpha, color=RED, ls="--", lw=0.9)
        ax.set_yticks(ys); ax.set_yticklabels([NAMES[p] for p in pols], fontsize=6.3)
        ax.set_xlim(0, XMAX); ax.set_ylim(-0.6, len(pols) - 0.4)
        ax.set_title({"scout_alt_None": "Land (WiSARD): visual scout, two thermal verifiers", "scout_alt_1": "Sea (MOBDrone): visual scout"}[sk], fontsize=6.8, loc="left"); ax.grid(axis="x", lw=0.3, alpha=0.5); ax.tick_params(axis="x", labelsize=6.5)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[-1, 0].set_xlabel("Missed share of present people in cleared cells (in 100)\ndashed line: the target, 5 in 100", fontsize=6.5)
    fig.tight_layout(h_pad=0.6); fig.savefig(OUT / "fig4_validity.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)


N_VERIFIERS = 2          # verifiers in the land scenario (config.N_VERIFIERS)
SINGLE = {"single_uav", "low_lawnmower", "scout_only", "b0_visited", "b1_assumed_pod", "b1_pod_table", "b4_platt", "b3_fixed"}


def mission_minutes(p, r):
    """Mission duration: the scout pass plus the longest verifier route. Verifiers fly in parallel, so with equal
    budgets the verifier time divides by their number; single-aircraft policies fly everything in sequence."""
    scout = r["flight"] - r["verifier"]
    if p == "b3_fixed":                       # B3's low verification is flown by the same two verifiers
        return (scout + r["verifier"] / N_VERIFIERS) / 60.0
    if p in SINGLE:
        return r["flight"] / 60.0
    return (scout + r["verifier"] / N_VERIFIERS) / 60.0


def fig_area_time(alpha=0.05):
    """Land scenario: cells cleared and mission duration per policy, same order in both panels."""
    sk = "scout_alt_None"
    if sk not in T["per_scenario"]:
        return
    res = T["per_scenario"][sk]; a = str(alpha)
    pols = [p for p in ORDER if p in res]
    pols.sort(key=lambda p: -res[p][a]["cleared"])
    ys = np.arange(len(pols))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    for y, p in zip(ys, pols):
        r = res[p][a]; m = 100 * r["missed"]; valid = m <= 100 * alpha + 1.0
        col = (GREEN if p in CERTIFIED else BLUE) if valid else ORANGE
        axes[0].barh(y, 100 * r["cleared"], color=col, height=0.62)
        axes[0].text(100 * r["cleared"] + 0.6, y, f"{100*r['cleared']:.1f}  (missed {m:.1f})", va="center", fontsize=6.3)
        mins = mission_minutes(p, r)
        axes[1].barh(y, mins, color=col, height=0.62)
        axes[1].text(mins + 2, y, f"{mins:.0f} min", va="center", fontsize=6.3)
    axes[0].set_yticks(ys); axes[0].set_yticklabels([NAMES[p] for p in pols])
    axes[1].set_yticks(ys); axes[1].set_yticklabels([])
    axes[0].set_xlim(0, 135); axes[0].set_xlabel("Cells cleared (in 100), with the missed share")
    axes[1].set_xlim(0, max(mission_minutes(p, res[p][a]) for p in pols) * 1.35); axes[1].set_xlabel("Scout pass plus the longest verifier route (minutes)")
    axes[0].set_title("(a) Cleared area, land scenario, alpha = 0.05", loc="left"); axes[1].set_title("(b) Mission duration", loc="left")
    for ax in axes:
        ax.grid(axis="x", lw=0.3, alpha=0.5)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    h = [plt.Line2D([], [], marker="s", color=GREEN, ls="", label="certified, holds the target"),
         plt.Line2D([], [], marker="s", color=BLUE, ls="", label="not certified, within the target on these flights"),
         plt.Line2D([], [], marker="s", color=ORANGE, ls="", label="breaks the target")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "fig5_area_vs_flight_time.png", dpi=DPI); plt.close(fig)


def fig_alpha_sweep():
    """Column-width alpha sweep: miss rate and cleared area of the certified policies against the target."""
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.8))
    for sk in scen_keys:
        res = T["per_scenario"][sk]
        for p, ls in (("sweepbound", "-"), ("scout_only", "--")):
            if p not in res:
                continue
            ms = [100 * res[p][str(a)]["missed"] for a in alphas]; cs = [100 * res[p][str(a)]["cleared"] for a in alphas]
            lab = f"{'SweepBound' if p == 'sweepbound' else 'Scout only'}, {'land' if sk == 'scout_alt_None' else 'sea'}"
            col = GREEN if sk == "scout_alt_None" else BLUE
            axes[0].plot([100 * a for a in alphas], ms, ls=ls, marker="o", ms=2.5, lw=1.0, color=col, label=lab)
            axes[1].plot([100 * a for a in alphas], cs, ls=ls, marker="o", ms=2.5, lw=1.0, color=col, label=lab)
    axes[0].plot([0, 11], [0, 11], color=RED, lw=0.8, ls="-.", label="target line")
    axes[0].set_xlabel("Target miss rate (in 100)", fontsize=6.5); axes[0].set_ylabel("Missed share (in 100)", fontsize=6.5); axes[0].set_title("(a) Validity at every level", fontsize=7)
    axes[1].set_xlabel("Target miss rate (in 100)", fontsize=6.5); axes[1].set_ylabel("Cells cleared (in 100)", fontsize=6.5); axes[1].set_title("(b) Area cleared", fontsize=7)
    axes[0].legend(frameon=False, fontsize=5.2, loc="upper left", handlelength=1.6)
    for ax in axes:
        ax.grid(lw=0.3, alpha=0.5); ax.tick_params(labelsize=6)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(w_pad=0.8); fig.savefig(OUT / "fig6_alpha_sweep.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)


fig_validity(); fig_area_time(); fig_alpha_sweep()
print("wrote", sorted(p.name for p in OUT.glob("*.png")))


def fig_maps():
    """Example certificate maps redrawn at column width from reports/05_example_mission.json (two panels)."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    ex = json.load(open(REPO / "reports" / "05_example_mission.json"))
    h, w = ex["grid"]
    cmap = ListedColormap(["#f4a261", "#2a9d8f", "#264653", "#bdbdbd", "#a7c957"])
    keys = [k for k in ex["maps"] if k.startswith("SweepBound")] + [k for k in ex["maps"] if k.startswith("Scout-only")]
    titles = {keys[0]: "(a) SweepBound", keys[1]: "(b) Scout only"}
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.15))
    py, px = np.divmod(np.asarray(ex["present"]), w)
    for ax, k in zip(axes, keys):
        code = np.asarray(ex["maps"][k]["code"]).reshape(h, w)
        ax.imshow(code, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        ax.scatter(px, py, marker="*", s=28, color="white", edgecolor="black", linewidth=0.4)
        ax.set_title(f"{titles[k]}: {100*ex['maps'][k]['cleared_frac']:.0f} in 100 cleared", fontsize=6.8)
        ax.set_xticks([]); ax.set_yticks([])
    handles = [Patch(color="#2a9d8f", label="cleared by the scout"), Patch(color="#a7c957", label="cleared after a second look"),
               Patch(color="#f4a261", label="not cleared"), Patch(color="#264653", label="detection reported"),
               plt.Line2D([], [], marker="*", color="white", markeredgecolor="black", ls="", label="person present (truth)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=5.6, bbox_to_anchor=(0.5, -0.02), handlelength=1.2)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=0.6); fig.savefig(OUT / "fig7_example_maps.png", dpi=DPI); plt.close(fig)


fig_maps()
