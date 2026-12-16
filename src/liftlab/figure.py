"""Draw results/summary.png from results/sequential.json and results/hte.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[2] / "results"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
INK, MUTED = "#1f1f1f", "#6b6b6b"


def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=INK, labelsize=9.5)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def main() -> None:
    seq = json.loads((RESULTS / "sequential.json").read_text())
    hte = json.loads((RESULTS / "hte.json").read_text())["criteo"]["models"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4))

    labels = ["Daily peeking, fixed z-test", "Always-valid test (mSPRT)"]
    vals = [seq["fpr_peeking"] * 100, seq["fpr_always_valid"] * 100]
    a.barh([1, 0], vals, color=[ORANGE, BLUE], height=0.55, edgecolor="white", linewidth=2)
    a.axvline(seq["alpha"] * 100, color=MUTED, linestyle="--", linewidth=1)
    a.text(seq["alpha"] * 100 + 0.3, 1.45, "5% target", color=MUTED, fontsize=9)
    for y, v in zip([1, 0], vals):
        a.text(v + 0.3, y, f"{v:.1f}%", va="center", fontsize=10, color=INK)
    a.set_yticks([1, 0], labels)
    a.set_xlim(0, 21)
    a.set_ylim(-0.6, 1.8)
    a.set_xlabel(f"False-positive rate, {seq['n_sims']} A/A tests, {seq['n_looks']} looks", color=MUTED, fontsize=9)
    a.set_title("Peeking inflates false positives", fontsize=11, color=INK, loc="left")
    _style(a)

    names = {"t_learner": "T-learner", "x_learner": "X-learner", "causal_forest": "Causal forest"}
    rows = [("Random 20%", 20.0, GRAY)] + [
        (names[k], hte[k]["top20"]["share_of_incremental"] * 100, BLUE) for k in ("t_learner", "x_learner", "causal_forest")
    ]
    ys = list(range(len(rows)))[::-1]
    b.barh(ys, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6, edgecolor="white", linewidth=2)
    for y, r in zip(ys, rows):
        b.text(r[1] + 1, y, f"{r[1]:.0f}%", va="center", fontsize=10, color=INK)
    b.set_yticks(ys, [r[0] for r in rows])
    b.set_xlim(0, 88)
    b.set_xlabel("Share of extra visits from the top 20%", color=MUTED, fontsize=9)
    b.set_title("Targeting by predicted uplift", fontsize=11, color=INK, loc="left")
    _style(b)

    fig.tight_layout(w_pad=4)
    fig.savefig(RESULTS / "summary.png", dpi=150)
    print(RESULTS / "summary.png")




def effects() -> None:
    """Draw results/effects.png: the plain and CUPED estimates with 95% intervals."""
    ab = json.loads((RESULTS / "ab.json").read_text())
    cu = json.loads((RESULTS / "cuped.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.9))
    for ax, metric, title in zip(axes, ["visit", "conversion"], ["Visit rate lift", "Conversion rate lift"]):
        rows = [("Plain difference in means", ab[metric]["abs_lift"], ab[metric]["ci_naive"], BLUE),
                ("CUPED", cu[metric]["ate_cuped"], cu[metric]["ci_cuped"], ORANGE)]
        for y, (name, est, ci, color) in zip([1, 0], rows):
            ax.plot([ci[0] * 100, ci[1] * 100], [y, y], color=color, linewidth=3, solid_capstyle="round")
            ax.plot(est * 100, y, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2)
            ax.text(ci[1] * 100, y + 0.22, f"{est * 100:.3f} pp", ha="right", fontsize=9, color=INK)
        ax.set_yticks([1, 0], [r[0] for r in rows])
        ax.set_ylim(-0.6, 1.7)
        ax.set_xlabel("Percentage points, with 95% interval", color=MUTED, fontsize=9)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        _style(ax)
    fig.suptitle("CUPED narrowed the interval but moved the estimate outside the plain one", fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout(w_pad=4)
    fig.savefig(RESULTS / "effects.png", dpi=150)
    print(RESULTS / "effects.png")


if __name__ == "__main__":
    main()
    effects()
