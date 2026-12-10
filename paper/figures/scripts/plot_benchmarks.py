"""Generate docs/assets/qwen35_4b_benchmarks.png (6-benchmark Qwen3.5-4B comparison)."""

from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "docs" / "assets" / "qwen35_4b_benchmarks.png"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})

LABELS = ["Local\nBase", "Trace2Skill", "SkillOpt", "WikiSkill", "LayerEvo"]
COLORS = ["#94a3b8", "#f59e0b", "#8b5cf6", "#14b8a6", "#1d63ed"]

DATA = [
    {
        "title": "ALFWorld (50 steps · 134 test)",
        "ylabel": "Success Rate (%)",
        "vals": [25.37, 42.80, 45.30, 53.70, 72.39],
        "ylim": (0, 86),
        "badge": "Static + Contrastive",
        "local": False,
    },
    {
        "title": "SpreadsheetBench V400 (280 test)",
        "ylabel": "Exact Match (%)",
        "vals": [17.14, 17.50, 14.00, 21.10, 24.29],
        "ylim": (0, 31),
        "badge": "+7.1 pp · #1 Pure 4B",
        "local": False,
    },
    {
        "title": "OfficeQA (172 test)",
        "ylabel": "Normalized EM (%)",
        "vals": [12.79, 12.21, 13.37, 16.28, 18.02],
        "ylim": (0, 22),
        "badge": "+5.2 pp · #1 Pure 4B",
        "local": True,
    },
    {
        "title": "DocVQA (10% Val · 374 test)",
        "ylabel": "Mean ANLS (%)",
        "vals": [86.95, 87.53, 88.27, 89.45, 90.70],
        "ylim": (82, 93.2),
        "badge": "GRPO best E2 · ANLS",
        "local": True,
    },
    {
        "title": "LiveMathematicianBench (125 test)",
        "ylabel": "Accuracy (%)",
        "vals": [27.20, 31.50, 48.70, 49.70, 38.40],
        "ylim": (0, 62),
        "badge": "+11.2 pp · > Trace2Skill",
        "local": False,
    },
    {
        "title": "SearchQA (1,400 test)",
        "ylabel": "SQuAD EM (%)",
        "vals": [65.86, 64.57, 66.43, 65.79, 67.14],
        "ylim": (60, 70.5),
        "badge": "GRPO E3 · +1.3 pp",
        "local": True,
    },
]


def main():
    snapshot = json.loads((REPO / 'docs/assets/completed_experiments_20261210.json').read_text())
    DATA[0]['vals'][-1] = snapshot['alfworld_contrastive']['Static + Contrastive']['test']['accuracy'] * 100
    DATA[3]['vals'][-1] = snapshot['grpo']['DocVQA']['best']['mean_anls'] * 100
    DATA[5]['vals'][-1] = snapshot['grpo']['SearchQA']['best']['accuracy'] * 100
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8), dpi=220)
    fig.patch.set_facecolor("white")

    for ax, item in zip(axes.flat, DATA):
        x = np.arange(len(LABELS))
        vals = item["vals"]
        bars = ax.bar(x, vals, width=0.58, color=COLORS, edgecolor="none", zorder=3)

        ax.set_ylim(*item["ylim"])
        ax.set_title(item["title"], fontsize=10.5, fontweight="bold", color="#0f172a", pad=8)
        ax.set_ylabel(item["ylabel"], fontsize=8.8, color="#334155")

        xlabels = [
            (lbl + "†" if item["local"] and lbl in ("Trace2Skill", "SkillOpt", "WikiSkill") else lbl)
            for lbl in LABELS
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.0, color="#334155")
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.get_xticklabels()[-1].set_color("#1d4ed8")

        ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#e2e8f0", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=8.0, colors="#475569")

        ymin, ymax = item["ylim"]
        offset = (ymax - ymin) * 0.025
        for idx, (b, v) in enumerate(zip(bars, vals)):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + offset,
                f"{v:.1f}%",
                ha="center", va="bottom",
                fontsize=8.2,
                fontweight="bold" if idx == len(vals) - 1 else "normal",
                color="#1d4ed8" if idx == len(vals) - 1 else "#334155",
            )

        ax.text(
            0.03, 0.93, item["badge"],
            transform=ax.transAxes, ha="left", va="top",
            fontsize=8.0, fontweight="bold", color="#1d4ed8",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#eff6ff", edgecolor="#bfdbfe", linewidth=0.8),
        )

    fig.suptitle(
        "LayerEvo on Qwen3.5-4B — Best Completed Configurations (2026-12-10)",
        fontsize=12.6, fontweight="bold", color="#0f172a", y=0.975,
    )
    fig.text(
        0.5, 0.014,
        "Best completed configurations are summarized; GRPO best checkpoints are exploratory and test-selected. "
        "ALFWorld recall retains the upstream initial prompt and reuses an evolved bank.\n"
        "ALFWorld, SpreadsheetBench & LiveMath baselines: WikiSkill Table 1. "
        "†QA baselines: local reproductions. Values and source hashes: docs/assets/completed_experiments_20261210.json.",
        ha="center", va="bottom", fontsize=7.6, color="#64748b", style="italic",
    )

    plt.tight_layout(rect=[0.01, 0.055, 0.99, 0.935], h_pad=1.6, w_pad=1.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, facecolor="white")
    plt.close(fig)
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
