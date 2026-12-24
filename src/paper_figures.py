"""Framework figures drawn from scratch (plan v1, Section 6): the banded pipeline (Figure 1), the joint-miss mechanism
(Figure 2) and the auction (Figure 3). Pure matplotlib, 600 dpi, paper names in every label, no pink."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle  # noqa: E402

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
        ax.text(x, y - size * 1.25, label, ha="center", va="top", fontsize=6.5, color=color)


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
            "Open cells (R above lambda_0) are\nannounced; verifiers bid the marginal\ncost of adding a cell to their route",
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
    ax.text(x + 0.62, 3.5, "bid: marginal\ncost t_i(c)", fontsize=5.8, ha="center", va="top", color=EDGE[2]); ax.text(x + 1.9, 3.5, "award: best\ngain per cost", fontsize=5.8, ha="center", va="top", color=EDGE[2])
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
    _box(ax, x + 0.25, 3.25, 2.0, 1.0, "Certificate\nmissed share at most 5 in 100\nper bin, on average over missions\nbudgets: one scout pass per verifier; bins 2", fc="#ffffff", ec=EDGE[4], fs=6.3)
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight"); plt.close(fig)


def figure_joint_miss(path, pairs: np.ndarray | None = None, gains: list | None = None, pair_label: str = ""):
    """Figure 2: paired scout and verifier scores of the same person; where misses are correlated the product of
    marginals is wrong and the paired pool is right; the gain of a second look is large where the verifier can see
    what the scout could not."""
    rng = np.random.default_rng(5)
    if pairs is None or len(pairs) < 20:
        s = rng.beta(2.2, 2.5, 500); v = np.clip(0.55 * s + 0.45 * rng.beta(4, 2, 500) * (rng.random(500) < 0.7) + 0.05 * rng.normal(size=500), 0, 1)
        pairs = np.stack([s, v], axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    ax = axes[0]
    ax.scatter(pairs[:, 0], pairs[:, 1], s=7, alpha=0.45, color="#2b6cb0")
    ax.axvline(0.3, color="#c53030", lw=1, ls="--"); ax.axhline(0.3, color="#c53030", lw=1, ls="--")
    ax.text(0.05, 0.05, "both looks miss\n(correlated)", fontsize=7, color="#c53030"); ax.text(0.05, 0.9, "verifier sees what\nthe scout missed", fontsize=7, color="#2f855a")
    ax.set_xlabel("Scout score of the person"); ax.set_ylabel("Verifier score of the same person"); ax.set_title("(a) Paired looks at the same person" + (f", {pair_label}" if pair_label else ""), fontsize=9)
    ax = axes[1]
    qs = np.linspace(0.05, 0.6, 12); joint, prod = [], []
    for q in qs:
        ts, tv = np.quantile(pairs[:, 0], q), np.quantile(pairs[:, 1], q)
        joint.append(((pairs[:, 0] <= ts) & (pairs[:, 1] <= tv)).mean()); prod.append((pairs[:, 0] <= ts).mean() * (pairs[:, 1] <= tv).mean())
    ax.plot(qs, joint, marker="o", color="#c53030", label="paired pool: joint miss"); ax.plot(qs, prod, marker="s", color="#718096", label="independence: product of marginals")
    ax.fill_between(qs, prod, joint, color="#feebc8", alpha=0.8, label="misses the independence model does not see")
    ax.set_xlabel("Quantile of each score used as the miss threshold"); ax.set_ylabel("Share of people missed by both looks"); ax.set_title("(b) Correlated misses", fontsize=9); ax.legend(fontsize=6.5)
    ax = axes[2]
    bands = [("silent" if hi < 0.001 else f"{lo:.2f} to {min(hi, 1):.2f}") for lo, hi in config.SCOUT_SCORE_BANDS]
    illustrative = gains is None
    gains = [0.18, 0.22, 0.48, 0.71, 0.35][:len(bands)] if illustrative else list(gains)
    ax.bar(range(len(gains)), gains, color=["#2c5282", "#2b6cb0", "#2f855a", "#b7791f", "#6b46c1"][:len(gains)])
    ax.set_xticks(range(len(gains))); ax.set_xticklabels(bands[:len(gains)], fontsize=7); ax.set_xlabel("Scout score band of the open cell")
    ax.set_ylabel("Expected gain of a second look" + (" (illustration)" if illustrative else "")); ax.set_title("(c) Where a second look pays" + (f" ({pair_label})" if pair_label else ""), fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight"); plt.close(fig)


def figure_auction(path):
    """Figure 3: the sequential single-item auction with routes, bids, awards, and the loss of a verifier."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    titles = ["(a) Round: announce, bid, award", "(b) Routes grow by marginal cost", "(c) A verifier is lost: its cells return"]
    n = 8
    rng = np.random.default_rng(9)
    open_cells = [(1, 2), (2, 6), (4, 1), (5, 5), (6, 3), (3, 4)]
    for k, ax in enumerate(axes):
        ax.set_xlim(-0.6, n + 0.6); ax.set_ylim(-1.1, n + 0.6); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(titles[k], fontsize=9)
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
            _box(ax, 1.9, 0.08, 4.4, 0.88, "coordinator announces the open cells;\neach verifier sends one bid: its cheapest cell", fc="#ffffff", ec=INK, fs=6.2)
            ax.text(4.0, -0.75, "award: the cell with the best gain per marginal cost", fontsize=6.5, ha="center", color=INK)
        elif k == 1:
            r1 = [v1, (1.5, n - 1 - 4 + 0.5), (2.5, n - 1 - 1 + 0.5), (4.5, n - 1 - 3 + 0.5)]
            r2 = [v2, (6.5, n - 1 - 2 + 0.5), (5.5, n - 1 - 5 + 0.5), (3.5, n - 1 - 6 + 0.5)]
            for route, c in ((r1, "#2b6cb0"), (r2, "#2f855a")):
                for a, b in zip(route[:-1], route[1:]):
                    _arrow(ax, a[0], a[1], b[0], b[1], color=c, lw=1.4)
            ax.text(4.0, -0.75, "t_i(c) = travel from the route's end plus dwell (k frames); budgets B_i in flight seconds", fontsize=6.3, ha="center", color=INK)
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
            ax.text(4.0, -0.75, "returned cells (red outline) are re-auctioned among the verifiers still flying;\nthe certificate is unchanged", fontsize=6.2, ha="center", va="top", color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight"); plt.close(fig)
