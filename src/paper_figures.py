"""Framework figures drawn from scratch (plan v1, Section 6): the banded pipeline (Figure 1), the two-looks mechanism
(Figure 2), the auction (Figure 3) and the example mission with its certificate card (Figure 4). Pure matplotlib,
600 dpi, paper names in every label, no pink; the Inter typeface when available."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle  # noqa: E402
from pathlib import Path  # noqa: E402

import config  # noqa: E402

BAND = ["#e8f1fa", "#e6f4ea", "#fdf3e1", "#f3e8f5", "#fbe9e7"]
EDGE = ["#2b6cb0", "#2f855a", "#b7791f", "#6b46c1", "#c53030"]
INK = "#1a202c"


def _box(ax, x, y, w, h, text, fc="#ffffff", ec=INK, fs=7.5, lw=1.0, bold=False, z=5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw, zorder=z))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", wrap=True, zorder=z + 1)


def _arrow(ax, x0, y0, x1, y1, color=INK, lw=1.2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10, color=color, lw=lw, linestyle=ls))


def _drone(ax, x, y, size=0.22, color="#2b6cb0", label=None):
    """A small quadrotor icon."""
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        ax.plot([x, x + dx * size], [y, y + dy * size * 0.6], color=color, lw=1.4, solid_capstyle="round")
        ax.add_patch(Circle((x + dx * size, y + dy * size * 0.6), size * 0.32, fc="#ffffff", ec=color, lw=1.2))
    ax.add_patch(Circle((x, y), size * 0.3, fc=color, ec=color))
    if label:
        ax.text(x, y - size * 1.25, label, ha="center", va="top", fontsize=7.5, color=color)


def _grid(ax, x, y, w, h, n, codes, cmap):
    """n x n cells drawn in a w x h box, coloured by codes (row-major)."""
    cw, ch = w / n, h / n
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x + j * cw, y + (n - 1 - i) * ch), cw, ch, fc=cmap[int(codes[i * n + j])], ec="#ffffff", lw=0.4))


def figure_pipeline(path, example: dict | None = None):
    """Figure 1: five bands, scout pass to certificate map, with the agents drawn and the certificate text."""
    rng = np.random.default_rng(3)
    n = 8
    fig, ax = plt.subplots(figsize=(13.5, 4.9))
    ax.set_xlim(0, 13.5); ax.set_ylim(0, 4.9); ax.axis("off")
    titles = ["1  Scout pass", "2  Evidence of absence", "3  Bids and awards", "4  Second looks", "5  Certificate"]
    subs = ["Scouts fly high; every cell gets a\nscout score s and a bin b\n(altitude band, light band)",
            "Evidence ratio of the bin:\nR_b(s) = f_b(s | present) / f_b(s | empty);\nsilence is not the strongest evidence",
            "Open cells (R above lambda_0) are on\nsale; each verifier bids for the cell that\npays it most per second of its own cost",
            "Awarded cells get a verifier look;\nthe evidence becomes the paired\nR_bb'(s, v) from the same-person pool",
            "Cleared where R is at or below the\nper-bin lambda_hat from calibration\nmissions (conformal risk control)"]
    bw = 2.5
    for k in range(5):
        x = 0.2 + k * (bw + 0.15)
        ax.add_patch(FancyBboxPatch((x, 0.25), bw, 4.4, boxstyle="round,pad=0.02,rounding_size=0.12", fc=BAND[k], ec=EDGE[k], lw=1.4))
        ax.text(x + bw / 2, 4.42, titles[k], ha="center", va="center", fontsize=9.5, fontweight="bold", color=EDGE[k])
        ax.text(x + bw / 2, 0.55, subs[k], ha="center", va="center", fontsize=6.4, color=INK)
        if k < 4:
            _arrow(ax, x + bw + 0.01, 2.45, x + bw + 0.14, 2.45, color=INK, lw=1.6)
    # band 1: scouts over a grid of scores
    x = 0.2
    scores = rng.beta(1.2, 7, n * n); scores[[12, 29, 45]] = [0.92, 0.61, 0.35]
    grey = [plt.cm.Blues(0.15 + 0.8 * v) for v in np.linspace(0, 1, 10)]
    _grid(ax, x + 0.35, 1.35, 1.8, 1.8, n, np.minimum(9, (scores * 10).astype(int)), grey)
    _drone(ax, x + 0.8, 3.65, 0.18, EDGE[0], "scout")
    _drone(ax, x + 1.7, 3.65, 0.18, EDGE[0], "scout")
    ax.text(x + 1.25, 1.2, "scout score per cell (dark = high)", ha="center", va="top", fontsize=6.2, color=INK)
    # band 2: miss map and the curve
    x = 0.2 + (bw + 0.15)
    r = np.clip(scores * 1.6, 0, 1)
    reds = [plt.cm.Oranges(0.1 + 0.85 * v) for v in np.linspace(0, 1, 10)]
    _grid(ax, x + 0.35, 1.35, 1.8, 1.8, n, np.minimum(9, (r * 10).astype(int)), reds)
    ax.text(x + 1.25, 1.2, "evidence R per cell (dark = a person is likely)", ha="center", va="top", fontsize=6.2, color=INK)
    heights = [0.42, 0.12, 0.2, 0.3, 0.5, 0.72, 0.9]                   # evidence ratio per score part: silence sits above the tiny parts
    for k_bar, h in enumerate(heights):
        ax.add_patch(Rectangle((x + 0.55 + 0.2 * k_bar, 3.35), 0.16, 0.9 * h, fc=(EDGE[1] if k_bar else "#c53030"), ec="none", alpha=0.85))
    ax.plot([x + 0.5, x + 2.0], [3.35, 3.35], color=INK, lw=0.6); ax.plot([x + 0.5, x + 0.5], [3.35, 4.3], color=INK, lw=0.6)
    ax.plot([x + 0.5, x + 2.0], [3.35 + 0.9 * 0.26] * 2, color=INK, lw=0.6, ls=":"); ax.text(x + 2.02, 3.35 + 0.9 * 0.26, "lambda", fontsize=5.5, va="center")
    ax.text(x + 1.25, 3.2, "scout score part (silent first)", fontsize=6.0, ha="center"); ax.text(x + 0.38, 3.85, "R_b(s)", fontsize=6.5, ha="right", rotation=90)
    # band 3: open cells, bids, awards
    x = 0.2 + 2 * (bw + 0.15)
    codes = np.zeros(n * n, dtype=int); open_cells = np.argsort(-r)[:9]; codes[open_cells] = 1; codes[[12]] = 2
    cmap3 = ["#f0f0f0", "#fbd38d", "#264653"]
    _grid(ax, x + 0.35, 1.35, 1.8, 1.8, n, codes, cmap3)
    ax.text(x + 1.25, 1.2, "open cells in amber, a candidate in dark", ha="center", va="top", fontsize=6.2, color=INK)
    _drone(ax, x + 0.5, 4.0, 0.15, EDGE[2]); _drone(ax, x + 2.0, 4.0, 0.15, EDGE[2])
    ax.text(x + 0.5, 3.72, "verifier 1", fontsize=6, ha="center", color=EDGE[2]); ax.text(x + 2.0, 3.72, "verifier 2", fontsize=6, ha="center", color=EDGE[2])
    _box(ax, x + 0.85, 3.78, 0.8, 0.4, "coordinator", fc="#ffffff", ec=EDGE[2], fs=6.5)
    _arrow(ax, x + 0.7, 3.98, x + 0.86, 3.98, color=EDGE[2], lw=1.0); _arrow(ax, x + 1.8, 3.98, x + 1.64, 3.98, color=EDGE[2], lw=1.0)
    ax.text(x + 0.62, 3.5, "bid: marginal\ncost c_k", fontsize=5.8, ha="center", va="top", color=EDGE[2]); ax.text(x + 1.9, 3.5, "award: best\ngain per cost", fontsize=5.8, ha="center", va="top", color=EDGE[2])
    # band 4: second looks
    x = 0.2 + 3 * (bw + 0.15)
    codes4 = np.zeros(n * n, dtype=int); codes4[open_cells[:6]] = 3; codes4[open_cells[6:]] = 1; codes4[[12]] = 2
    cmap4 = ["#f0f0f0", "#fbd38d", "#264653", "#9f7aea"]
    _grid(ax, x + 0.35, 1.35, 1.8, 1.8, n, codes4, cmap4)
    ax.text(x + 1.25, 1.2, "purple: re-looked;\ntwo had no budget left", ha="center", va="top", fontsize=6.0, color=INK)
    _drone(ax, x + 1.25, 4.0, 0.15, EDGE[3])
    ax.text(x + 1.25, 3.72, "verifier: low altitude or thermal", fontsize=6, ha="center", color=EDGE[3])
    ax.text(x + 1.25, 3.5, "paired evidence R_bb'(s, v) from\nlooks at the same person", fontsize=6.0, ha="center", va="top", color=EDGE[3])
    # band 5: certificate map
    x = 0.2 + 4 * (bw + 0.15)
    codes5 = np.where(r <= 0.3, 1, 0); codes5[open_cells[:6]] = 1; codes5[open_cells[6:]] = 0; codes5[[12]] = 2; codes5[[5, 6]] = 3
    cmap5 = ["#f4a261", "#2a9d8f", "#264653", "#bdbdbd"]
    _grid(ax, x + 0.35, 1.35, 1.8, 1.8, n, codes5, cmap5)
    ax.text(x + 1.25, 1.2, "green cleared, orange not cleared,\ndark reported, grey refused", ha="center", va="top", fontsize=5.8, color=INK)
    _box(ax, x + 0.25, 3.25, 2.0, 1.0, "Certificate\nmissed share at most 5 in 100\nper bin, on average over missions\nbudget: one scout pass per verifier", fc="#ffffff", ec=EDGE[4], fs=6.3)
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight"); plt.close(fig)


def use_inter_font(cache_dir=None) -> str:
    """Registers the Inter typeface with matplotlib (downloaded once from its public release when the machine does
    not have it); falls back to DejaVu Sans. Returns the family in use."""
    import io, os, zipfile, urllib.request
    from matplotlib import font_manager
    if any("Inter" == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]; return "Inter"
    cache_dir = Path(cache_dir or (config.SCRATCH / "fonts" if hasattr(config, "SCRATCH") else "/tmp/sweepbound_fonts"))
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(cache_dir.glob("Inter-*.ttf"))
        if not files:
            data = urllib.request.urlopen("https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip", timeout=120).read()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for name in z.namelist():
                    if name.startswith("extras/ttf/") and name.endswith((".ttf",)) and ("Inter-Regular" in name or "Inter-Bold" in name or "Inter-Medium" in name):
                        (cache_dir / Path(name).name).write_bytes(z.read(name))
            files = sorted(cache_dir.glob("Inter-*.ttf"))
        for f in files:
            font_manager.fontManager.addfont(str(f))
        plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
        return "Inter" if files else "DejaVu Sans"
    except Exception as e:                                                   # no network: the figures still draw
        print("Inter font not available, using DejaVu Sans:", e)
        plt.rcParams["font.family"] = ["DejaVu Sans"]
        return "DejaVu Sans"


def pair_outcomes(model, kind: str, scout_bin: str, verifier_bin: str, scout_model: str = "scout_rgb", verifier_model: str = "verifier_thermal") -> dict | None:
    """The four outcomes of two looks at the same person on the development paired pool: the scout reports the
    person (score at or above its operating threshold) or misses them; the verifier finds the person (score at or
    above its threshold) or misses them. Shares in [0, 1], plus the verifier's miss share conditioned on each scout
    outcome and the independence model's single miss share."""
    arr = model.pairs.get((kind, scout_bin, verifier_bin))
    if arr is None or len(arr) < 20:
        return None
    arr = np.asarray(arr, dtype=float)
    ts = float(model.candidate_threshold(scout_model, scout_bin)); tv = float(model.candidate_threshold(verifier_model, verifier_bin))
    sr, vf = arr[:, 0] >= ts, arr[:, 1] >= tv
    return {"n": int(arr.shape[0]), "report_find": float((sr & vf).mean()), "report_miss": float((sr & ~vf).mean()),
            "miss_find": float((~sr & vf).mean()), "miss_miss": float((~sr & ~vf).mean()),
            "verifier_miss_given_report": float((~vf[sr]).mean()) if sr.any() else 0.0,
            "verifier_miss_given_miss": float((~vf[~sr]).mean()) if (~sr).any() else 0.0,
            "verifier_miss_overall": float((~vf).mean())}


def gains_by_band(gain_rows: dict, scout_bin: str) -> list:
    """Mean gain per scout score band for one scout bin from reports/03_gain_table.json rows; None where every part of
    the band is thin."""
    out = []
    for b in range(len(config.SCOUT_SCORE_BANDS)):
        gs = [r["gain"] for k, r in gain_rows.items() if k.startswith(scout_bin + "|") and r.get("scout_band") == b and r.get("reason") == "ok"]
        out.append(float(np.mean(gs)) if gs else None)
    return out


def figure_joint_miss(path, outcomes: dict | None = None, gains: list | None = None, label: str = "", n_pairs: int | None = None):
    """Figure 2: two looks at the same person. (a) 100 people as a waffle: both looks see the person, the second look
    finds what the first missed, the first reported but the second missed, both missed. (b) The second look's miss
    share among the people the scout reported against among those it missed, beside the independence model's
    single share. (c) The expected gain of a second look per scout score band, in cells."""
    illustrative = outcomes is None
    if illustrative:
        outcomes = {"n": 0, "report_find": 0.875, "report_miss": 0.018, "miss_find": 0.094, "miss_miss": 0.013,
                    "verifier_miss_given_report": 0.02, "verifier_miss_given_miss": 0.117, "verifier_miss_overall": 0.031}
    n_pairs = outcomes.get("n", 0) if n_pairs is None else n_pairs
    C_BOTH, C_SECOND, C_FIRST, C_NONE = "#2a9d8f", "#2b6cb0", "#bdbdbd", "#d62728"
    fig = plt.figure(figsize=(8.6, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.05, 1.2], wspace=0.4, left=0.015, right=0.985, top=0.86, bottom=0.2)
    # (a) waffle of 100 people
    ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(-0.6, 15.0); ax.set_ylim(-3.4, 10.6); ax.set_aspect("equal"); ax.axis("off")
    counts = {k: outcomes[k] * 100 for k in ("report_find", "miss_find", "report_miss", "miss_miss")}
    order = ["report_find", "miss_find", "report_miss", "miss_miss"]
    rounded = {k: int(round(v)) for k, v in counts.items()}
    diff = 100 - sum(rounded.values())
    rounded["report_find"] += diff
    colours = {"report_find": C_BOTH, "miss_find": C_SECOND, "report_miss": C_FIRST, "miss_miss": C_NONE}
    seq = [k for k in order for _ in range(max(0, rounded[k]))][:100]
    for idx, k in enumerate(seq):
        r, c = divmod(idx, 10)
        ax.add_patch(Circle((c + 0.5, 9.5 - r), 0.4, fc=colours[k], ec="#ffffff", lw=0.6))
    _drone(ax, 11.6, 8.6, 0.3, EDGE[0]); ax.text(10.7, 7.9, "first look:\nscout, visual", ha="left", va="top", fontsize=8, color=EDGE[0])
    _drone(ax, 11.6, 4.2, 0.3, EDGE[3]); ax.text(10.7, 3.5, "second look:\nverifier, thermal", ha="left", va="top", fontsize=8, color=EDGE[3])
    leg = [(C_BOTH, f"both looks see the person: {rounded['report_find']}"), (C_SECOND, f"thermal finds what the scout missed: {rounded['miss_find']}"),
           (C_FIRST, f"scout reported, thermal missed: {rounded['report_miss']}"), (C_NONE, f"both looks missed the person: {rounded['miss_miss']}")]
    for i, (col, txt) in enumerate(leg):
        y = -0.6 - 0.75 * i
        ax.add_patch(Circle((0.5, y), 0.3, fc=col, ec="#ffffff", lw=0.5)); ax.text(1.1, y, txt, va="center", fontsize=8.2, color=INK)
    ax.set_title("(a) 100 people, two looks" + (f" ({n_pairs:,} pairs)" if n_pairs else " (illustration)"), fontsize=10.5, loc="left")
    # (b) who the second look misses
    ax = fig.add_subplot(gs[0, 1])
    vals = [100 * outcomes["verifier_miss_given_report"], 100 * outcomes["verifier_miss_given_miss"]]
    bars = ax.bar([0, 1], vals, width=0.72, color=[C_FIRST, C_NONE], edgecolor="none")
    ind = 100 * outcomes["verifier_miss_overall"]
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v / 2 if v >= 1.5 else v + 0.25, f"{v:.0f} in 100", ha="center", va="center" if v >= 1.5 else "bottom", fontsize=8.5, color="#ffffff" if v >= 5 else INK)
    ax.axhline(ind, color=INK, lw=1.0, ls="--"); ax.text(-0.55, max(vals) * 1.33, f"dashed line: the\nindependence model,\n{ind:.0f} in 100 for everyone", ha="left", va="top", fontsize=7.5, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["people the\nscout reported", "people the\nscout missed"], fontsize=7.2)
    ax.set_ylabel("Thermal look misses the person (in 100)", fontsize=8.5); ax.tick_params(axis="y", labelsize=8)
    ax.set_ylim(0, max(vals) * 1.35); ax.set_xlim(-0.7, 1.7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(b) Whom the second look misses", fontsize=10.5, loc="left")
    # (c) the gain of a second look per scout band
    ax = fig.add_subplot(gs[0, 2])
    bands = ["silent", "tiny", "weak", "medium", "strong"]
    g = [0.0, 1.0, 1.0, 1.3, 20.6] if gains is None else [0.0 if x is None else float(x) for x in gains]
    thin = [x is None for x in (gains if gains is not None else [None, 1, 1, 1, 1])]
    cols = ["#e2e8f0" if t else (EDGE[2] if x >= 5 else EDGE[1]) for x, t in zip(g, thin)]
    ypos = np.arange(len(bands))[::-1]
    ax.barh(ypos, g, color=cols, edgecolor="none", height=0.62)
    for y, x, t in zip(ypos, g, thin):
        ax.text(max(x, 0) + 0.35, y, "too few pairs, no look" if t else (f"{x:.1f} cells" if x < 5 else f"{x:.0f} cells: the look is worth a find"), va="center", fontsize=8.2, color=INK)
    ax.set_yticks(ypos); ax.set_yticklabels(bands, fontsize=8.5); ax.set_xlabel("Expected gain of one thermal look (cells)", fontsize=8.5)
    ax.set_xlim(0, max(max(g), 1.0) * 1.75); ax.tick_params(axis="x", labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(max(max(g), 1.0) * 0.5, ypos[2], "about one cell: a thermal look\nalmost surely clears the cell", fontsize=7.8, color=EDGE[1], va="center")
    ax.set_title("(c) What a second look is worth, per scout band", fontsize=10.5, loc="left")
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight"); plt.close(fig)


def figure_example_maps(path, example: dict, alpha: float = 0.05):
    """Figure 4: one test mission as the operator sees it: the scout-only certificate map, the SweepBound map and
    the certificate card with the counts and the promise."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    h, w = example["grid"]
    cmap = ListedColormap(["#f4a261", "#2a9d8f", "#264653", "#bdbdbd", "#a7c957"])
    keys = [k for k in example["maps"] if k.startswith("Scout-only")] + [k for k in example["maps"] if k.startswith("SweepBound")]
    titles = ["(a) Scout only", "(b) SweepBound"]
    fig = plt.figure(figsize=(3.45, 1.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.6], wspace=0.07, left=0.01, right=0.99, top=0.9, bottom=0.26)
    py, px = np.divmod(np.asarray(example["present"]), w)
    for i, k in enumerate(keys):
        ax = fig.add_subplot(gs[0, i])
        code = np.asarray(example["maps"][k]["code"]).reshape(h, w)
        ax.imshow(code, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        ax.scatter(px, py, marker="*", s=22, color="white", edgecolor="black", linewidth=0.35)
        ax.set_title(f"{titles[i]}\n{100 * example['maps'][k]['cleared_frac']:.0f} in 100 cleared", fontsize=6.2, linespacing=1.1)
        ax.set_xticks([]); ax.set_yticks([])
    sb = np.asarray(example["maps"][keys[1]]["code"]).ravel()
    pres = np.asarray(example["present"]); people = len(pres)
    in_cleared = int(np.isin(sb[pres], [1, 4]).sum()); reported = int((sb[pres] == 2).sum())
    ax = fig.add_subplot(gs[0, 2]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((0.04, 0.0), 0.94, 1.0, boxstyle="round,pad=0.02,rounding_size=0.05", fc="#fff8f0", ec=EDGE[4], lw=0.9, clip_on=False))
    lines = [("(c) Certificate of mission (b)", True),
             (f"cleared by the scout: {int((sb == 1).sum()):,} cells", False),
             (f"cleared after a second look: {int((sb == 4).sum())}", False),
             (f"reported to the operator: {int((sb == 2).sum())}", False),
             (f"still open: {int((sb == 0).sum())}; refused: {int((sb == 3).sum())}", False),
             (f"people in the area: {people}; reported: {reported};", False),
             (f"in cleared cells: {in_cleared}", False),
             ("promise: at most " + f"{int(round(100 * alpha))} in 100 of the people", False),
             ("in the area end up in cleared cells", False),
             ("(per bin, on average over missions)", False)]
    y = 0.95
    for txt, bold in lines:
        ax.text(0.08, y, txt, fontsize=4.9, va="top", color=INK, fontweight="bold" if bold else "normal")
        y -= 0.088 if not bold else 0.105
    handles = [Patch(color="#2a9d8f", label="cleared by the scout"), Patch(color="#a7c957", label="cleared after a second look"),
               Patch(color="#f4a261", label="not cleared"), Patch(color="#264653", label="detection reported"),
               plt.Line2D([], [], marker="*", color="white", markeredgecolor="black", ls="", label="person present (truth)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=5.2, bbox_to_anchor=(0.5, -0.01), handlelength=1.2, columnspacing=1.0)
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight"); plt.close(fig)


def figure_auction(path):
    """Figure 3: the sequential single-item auction with routes, bids, awards, and the loss of a verifier."""
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.4))
    titles = ["(a) Round: one bid each, one award", "(b) Routes grow by marginal cost", "(c) A verifier is lost: its cells return"]
    n = 8
    rng = np.random.default_rng(9)
    open_cells = [(1, 2), (2, 6), (4, 1), (5, 5), (6, 3), (3, 4)]
    for k, ax in enumerate(axes):
        ax.set_xlim(-0.6, n + 0.6); ax.set_ylim(-1.9, n + 1.5); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(titles[k], fontsize=9.5)
        for i in range(n):
            for j in range(n):
                ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, fc="#f7fafc", ec="#e2e8f0", lw=0.5))
        for (i, j) in open_cells:
            ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, fc="#fbd38d", ec="#dd6b20", lw=0.8))
        v1, v2 = (0.5, 0.5), (7.5, 7.5)
        _drone(ax, *v1, 0.35, "#2b6cb0", "verifier 1"); _drone(ax, *v2, 0.35, "#2f855a", "verifier 2")
        if k == 0:
            for (i, j) in open_cells[:3]:
                _arrow(ax, v1[0], v1[1], j + 0.5, n - 1 - i + 0.5, color="#2b6cb0", lw=0.8, ls="--")
            for (i, j) in open_cells[3:]:
                _arrow(ax, v2[0], v2[1], j + 0.5, n - 1 - i + 0.5, color="#2f855a", lw=0.8, ls="--")
            _box(ax, -0.4, 8.2, 8.8, 1.0, "each verifier bids for the cell that pays it most\n(gain per second of adding it to its route)", fc="#ffffff", ec=INK, fs=6.6)
            ax.text(4.0, -0.75, "award: the best bid of the round wins the cell", fontsize=7.2, ha="center", va="top", color=INK)
        elif k == 1:
            r1 = [v1, (1.5, n - 1 - 4 + 0.5), (2.5, n - 1 - 1 + 0.5), (4.5, n - 1 - 3 + 0.5)]
            r2 = [v2, (6.5, n - 1 - 2 + 0.5), (5.5, n - 1 - 5 + 0.5), (3.5, n - 1 - 6 + 0.5)]
            for route, c in ((r1, "#2b6cb0"), (r2, "#2f855a")):
                for a, b in zip(route[:-1], route[1:]):
                    _arrow(ax, a[0], a[1], b[0], b[1], color=c, lw=1.4)
            ax.text(4.0, -0.75, "bid $c_k$ = travel from the end of the route plus dwell;\nbudget $B_k$ in flight seconds", fontsize=7.2, va="top", ha="center", color=INK)
        else:
            r1 = [v1, (1.5, n - 1 - 4 + 0.5)]
            for a, b in zip(r1[:-1], r1[1:]):
                _arrow(ax, a[0], a[1], b[0], b[1], color="#2b6cb0", lw=1.4)
            ax.plot([0.2, 0.8], [0.2, 0.8], color="#c53030", lw=2.2); ax.plot([0.2, 0.8], [0.8, 0.2], color="#c53030", lw=2.2)
            for (i, j) in [open_cells[1], open_cells[5]]:
                ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, fc="#fefcbf", ec="#c53030", lw=1.4))
            r2 = [v2, (6.5, n - 1 - 2 + 0.5), (5.5, n - 1 - 5 + 0.5), (4.5, n - 1 - 3 + 0.5), (2.5, n - 1 - 1 + 0.5)]
            for a, b in zip(r2[:-1], r2[1:]):
                _arrow(ax, a[0], a[1], b[0], b[1], color="#2f855a", lw=1.4)
            ax.text(4.0, -0.75, "returned cells (red outline) are re-auctioned among\nthe verifiers still flying; the certificate is unchanged", fontsize=7.2, ha="center", va="top", color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight"); plt.close(fig)
