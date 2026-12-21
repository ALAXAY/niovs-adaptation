"""Drawing helpers for the NIOVS figures."""
import numpy as np


def cd_diagram(ax, names, ranks, cd, num, highlight=None, ink="#262626", hi="#2F75B5"):
    """Demsar-style critical-difference diagram on axis ax (mean ranks, lower = better)."""
    order = np.argsort(ranks); names = [names[i] for i in order]; ranks = np.asarray(ranks)[order]
    k = len(names); lo, hi_r = 1, k
    ax.set_xlim(lo - 0.3, hi_r + 0.3); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    y0 = 0.70
    ax.plot([lo, hi_r], [y0, y0], color=ink, lw=0.9)
    for r in range(lo, hi_r + 1):
        ax.plot([r, r], [y0, y0 + 0.035], color=ink, lw=0.8)
        ax.text(r, y0 + 0.055, str(r), ha="center", va="bottom", fontsize=8)
    # critical difference bar
    ax.plot([lo, lo + cd], [0.93, 0.93], color=ink, lw=1.2)
    for x in (lo, lo + cd):
        ax.plot([x, x], [0.91, 0.95], color=ink, lw=1.0)
    ax.text(lo + cd + 0.12, 0.93, "Critical difference " + num(cd, 2), ha="left", va="center", fontsize=8)
    half = (k + 1) // 2
    step = min(0.10, 0.55 / max(half, 1))
    for i, (n, r) in enumerate(zip(names, ranks)):
        left = i < half
        j = i if left else k - 1 - i
        yy = y0 - 0.11 - step * j
        xe = lo - 0.25 if left else hi_r + 0.25
        col = hi if n == highlight else ink
        ax.plot([r, r, xe], [y0, yy, yy], color=col, lw=1.1 if n == highlight else 0.8)
        ax.text(xe + (-0.05 if left else 0.05), yy, f"{n} ({num(r, 2)})", ha="right" if left else "left",
                va="center", fontsize=8, color=col, fontweight="bold" if n == highlight else "normal")
    # cliques: maximal groups whose rank span < cd
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and ranks[j + 1] - ranks[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for c, (a, b) in enumerate(cliques):
        yy = y0 - 0.045 - 0.03 * (c % 3)
        ax.plot([ranks[a] - 0.04, ranks[b] + 0.04], [yy, yy], color=ink, lw=2.4, solid_capstyle="round")
    return cliques
