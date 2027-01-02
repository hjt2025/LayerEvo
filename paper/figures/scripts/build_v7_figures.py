"""Generate publication-ready LayerEvo v7 figures for the English manuscript."""

from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DIR = Path(__file__).resolve().parents[1] / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def save_all(fig, stem):
    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    svg = OUT_DIR / f"{stem}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


# Appendix figures read the manuscript tables so a score edit has a single source.
SIZES = ("2B", "4B", "9B")
METHODS = ("Base model", "SkillOpt", "WikiSkill", "Trace2Skill", "LayerEvo (no RL)", "LayerEvo")
GROUPS = ("ALFWorld", "Spreadsheet", "OfficeQA", "DocVQA", "LiveMath", "SearchQA", "Macro avg.")


def table_rows(label):
    source = (OUT_DIR.parent.parent / "main.tex").read_text(encoding="utf-8")
    body, sep, _ = source.partition(r"\label{tab:" + label + "}")
    if not sep:
        raise ValueError(f"Missing table {label}")
    header, body = body.rsplit(r"\begin{table*}", 1)[1].split(r"\midrule", 1)
    rows = [[c.strip() for c in line.split("&")] for line in body.splitlines() if "&" in line and r"\\" in line]
    if label == "main":
        if len(rows) != len(METHODS) * len(SIZES):
            raise ValueError("Unexpected number of model comparisons")
        for i, row in enumerate(rows):
            if len(row) != 9 or plain(row[1]) != METHODS[i % len(METHODS)]:
                raise ValueError(f"Unexpected method in {row}")
            if i % len(METHODS) == len(METHODS) - 1 and SIZES[i // len(METHODS)] not in row[0]:
                raise ValueError("Unexpected model size order")
        header = header.rsplit("Size & Method &", 1)[1].split(r"\\", 1)[0]
        if tuple(plain(c) for c in header.split("&")) != GROUPS:
            raise ValueError("Unexpected benchmark order in main results")
    elif tuple(plain(row[0]) for row in rows) != GROUPS:
        raise ValueError(f"Unexpected benchmark order in {label}")
    return rows


def plain(cell):
    return re.sub(r"\\textbf\{([^}]+)\}", r"\1", cell.strip())


def score(cell):
    # The first decimal is the test score. Deltas and validation scores follow it.
    match = re.search(r"[-+]?\d+\.\d+", cell)
    if match is None:
        raise ValueError(f"Missing score in {cell}")
    return float(match.group())


def build_fig1_main():
    rows = table_rows("main")
    data = np.array([[score(c) for c in row[2:8]] for row in rows]).reshape(3, 6, 6)
    colors = ["#94A3B8", "#8B5CF6", "#14B8A6", "#F59E0B", "#60A5FA", "#1D4ED8"]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 5.9), dpi=180)
    fig.subplots_adjust(hspace=0.54, wspace=0.18, top=0.82, bottom=0.07, left=0.06, right=0.99)
    x = np.arange(len(SIZES))
    width = 0.133
    for idx, ax in enumerate(axes.flat):
        ymax = np.ceil(data[:, :, idx].max() / 10) * 10
        step = 10 if ymax <= 50 else 20
        for j, color in enumerate(colors):
            ax.bar(x + (j - 2.5) * width, data[:, j, idx], width=width * 0.92,
                   color=color, edgecolor="none", zorder=3)
        for k, v in enumerate(data[:, -1, idx]):
            ax.text(k + 2.5 * width, v + 0.02 * ymax, f"{v:.2f}", ha="center",
                    va="bottom", fontsize=10.5, fontweight="bold", color="#173FA1")
        ax.set_xticks(x, SIZES, fontsize=11, fontweight="bold", color="#334155")
        ax.set_xlim(-0.51, 2.56)
        ax.set_ylim(0, ymax * 1.17)
        ax.set_yticks(np.arange(0, ymax + 1, step))
        ax.set_title("SpreadsheetBench" if idx == 1 else GROUPS[idx], fontsize=12.5,
                     fontweight="bold", color="#0F172A", pad=4)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.8, color="#DCE3EB")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=10, colors="#475569", length=2)
        ax.tick_params(axis="x", length=0)
    fig.text(0.001, 0.45, "Test Avg@8 (%)", rotation=90, va="center", ha="center",
             fontsize=12, color="#334155")
    fig.legend(handles=[Patch(facecolor=c, label=m) for c, m in zip(colors, METHODS)],
               loc="upper center", ncol=6, fontsize=12, frameon=False,
               columnspacing=1.4, handlelength=1.25)
    save_all(fig, "fig3_model_sizes")


def build_fig2_val_curves():
    # Clean Val@8 RL trajectories (RL1 -> RL2 -> RL3), plus Pre-RL for valid non-raw context configurations.
    # Selected checkpoint index follows unrounded Val@8 selection (ties prefer RL > Pre-RL, earlier RL epoch).
    specs = [
        ("ALFWorld", "L1 + L2 + L3",
         [64.58, 63.19, 64.58, 64.58], [69.44, 69.44, 65.97, 65.28], [None, 43.75, 41.67, 41.67], 1, (37, 75.5)),
        ("SpreadsheetBench", "L1 + L2 + L3",
         [10.00, 15.31, 11.56, 15.62], [13.12, 16.88, 17.50, 14.37], [None, 8.44, 12.19, 12.19], 2, (6.0, 20.8)),
        ("OfficeQA", "L2 + L3",
         [19.27, 26.04, 24.48, 27.60], [24.48, 30.21, 27.60, 31.77], [None, 27.08, 33.33, 28.65], 3, (17, 36.8)),
        ("DocVQA", "L1 + L3",
         [93.08, 92.99, 93.97, 93.75], [93.08, 92.99, 93.97, 93.75], [None, 91.06, 93.93, 94.01], 2, (89.5, 95.6)),
        ("LiveMath", "L1 + L2 + L3",
         [51.39, 48.61, 48.61, 48.61], [51.39, 48.61, 51.39, 48.61], [None, 26.39, 36.11, 40.28], 2, (23, 56.5)),
        ("SearchQA", "L2 + L3",
         [60.19, 67.38, 70.12, 70.38], [61.00, 70.94, 73.25, 74.19], [None, 68.25, 71.31, 71.50], 3, (57.5, 77.5)),
    ]
    xticks = [0, 1, 2, 3]
    xlabels = ["Before RL", "Epoch 1", "Epoch 2", "Epoch 3"]

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 3.95), dpi=240)
    fig.subplots_adjust(hspace=0.68, wspace=0.19, top=0.79, bottom=0.10, left=0.048, right=0.992)

    for idx, (ax, (bmk, tag, l13, l123, l3, sel_idx, (ymin, ymax))) in enumerate(zip(axes.flat, specs)):
        # Subtle Stage-2 GRPO shaded region & stage boundary
        ax.axvspan(0.50, 3.38, color="#F8FAFC", zorder=0)
        ax.axvline(0.50, color="#CBD5E1", linestyle="--", linewidth=0.85, zorder=1)

        def plot_series(ys, **kw):
            xs_v = [i for i, v in enumerate(ys) if v is not None]
            ys_v = [v for v in ys if v is not None]
            return xs_v, ys_v, ax.plot(xs_v, ys_v, **kw)[0]

        xs_123, ys_123, h123 = plot_series(
            l123, color="#0F8A5F", linestyle="-", marker="o", markersize=5.6,
            markeredgecolor="white", markeredgewidth=0.75, linewidth=2.45, zorder=5, label="LayerEvo",
        )
        ax.fill_between(xs_123, [ymin] * len(xs_123), ys_123, color="#10B981", alpha=0.075, zorder=1)

        _, _, h13 = plot_series(
            l13, color="#D97706", linestyle="--", marker="^", markersize=5.0,
            linewidth=1.95, zorder=4, label="L1 + L3",
        )
        xs_3, ys_3, h3 = plot_series(
            l3, color="#BE123C", linestyle=":", marker="s", markersize=4.8,
            linewidth=1.95, zorder=4, label="Pure RL (L3)",
        )

        sel_v = l123[sel_idx]
        h_sel = ax.scatter(
            [sel_idx], [sel_v], marker="*", s=165, facecolor="#FACC15",
            edgecolor="#065F46", linewidth=1.1, zorder=7, label="Selected checkpoint",
        )

        ax.set_title(f"{bmk}  ", loc="left", fontsize=11.0, fontweight="bold", color="#0F172A", pad=5)
        ax.text(
            1.0, 1.03, tag, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9.0, fontweight="bold", color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0FDFA", edgecolor="#99F6E4", linewidth=0.75),
        )


        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=9.5, fontweight="normal", color="#334155")
        ax.set_xlim(-0.22, 3.35)
        ax.set_ylim(ymin, ymax)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.65, color="#E2E8F0", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=9.0, colors="#64748B")

    fig.text(0.002, 0.45, "Mean validation score (%)", rotation=90,
             va="center", ha="center", fontsize=11, color="#475569")
    fig.legend(
        [h3, h13, h123, h_sel],
        ["Pure RL (L3)", "L1 + L3", "LayerEvo", "Selected checkpoint"],
        loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=10.5,
    )
    save_all(fig, "fig2_val_reward_curves")


def build_fig3_l2_gating():
    rows = table_rows("l2-ablation")
    groups = GROUPS
    l1_off, st_040, st_top2 = [[score(row[k]) for row in rows] for k in (1, 3, 4)]
    gated = []
    for row in rows:
        chosen = [score(c) for c in row[1:] if r"\textbf{" in c]
        if len(chosen) != 1:
            raise ValueError(f"Expected one selected score for {row[0]}")
        gated.append(chosen[0])
    frozen = table_rows("main")[len(METHODS) + METHODS.index("LayerEvo (no RL)")]
    if gated != [score(cell) for cell in frozen[2:]]:
        raise ValueError("Selected 4B scores differ between Tables 3 and 5")

    fig, ax = plt.subplots(figsize=(12.8, 3.65), dpi=180)
    x = np.arange(len(groups))
    w = 0.205

    # Highlight Macro avg. column
    ax.axvspan(5.52, 6.48, color="#F1F5F9", alpha=0.85, zorder=0)

    series = [
        (l1_off,  "L1 only",                "#94A3B8", -1.5 * w),
        (st_040,  "L1 + L2, static (τ = 0.40)",      "#2563EB", -0.5 * w),
        (st_top2, "L1 + L2, static (τ = 0)",     "#14B8A6",  0.5 * w),
        (gated,   "Selected on validation","#0F8A5F",  1.5 * w),
    ]
    for vals, label, col, off in series:
        bars = ax.bar(x + off, vals, width=w * 0.88, color=col, label=label, zorder=3)
        is_g = (label.startswith("Selected"))
        if not is_g:
            continue
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2, v + 1.3,
                f"{v:.2f}", ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color="#065F46",
            )

    ax.set_ylabel("Test Avg@8 (%)", fontsize=9.8, color="#475569")
    ax.set_ylim(0, 104)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10, fontweight="bold", color="#0F172A")
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#E2E8F0", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9, colors="#64748B")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=11.0, columnspacing=1.3, handlelength=1.5)

    save_all(fig, "fig3_l2_gating_ablation")


def build_fig4_internalization():
    rows = table_rows("internalization")
    # The right-hand panel compares the two policies without guidance at inference.
    for row in rows:
        if len(row) != 9 or round(score(row[4]) - score(row[7]), 2) != score(row[8]):
            raise ValueError(f"Check the no-context margin over Pure RL for {row[0]}")
    fig, ax = plt.subplots(figsize=(12.6, 3.95), dpi=180)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.91, bottom=0.12)
    ys = np.arange(len(rows))[::-1]
    ax.axhspan(-0.48, 0.48, color="#F1F5F9", zorder=0)
    colors = ["#64748B", "#0F805B", "#2457D6"]
    markers = ["o", "s", "D"]
    coords = (118, 153, 192, 229, 260)
    for x, name, color, marker in zip(coords, ["Base model", "LayerEvo", "Without context"],
                                      colors, markers):
        ax.scatter(x, 7.44, s=44, marker=marker, color=color, zorder=3)
        ax.text(x, 6.84, name, va="center", ha="center", fontsize=11, fontweight="bold", color=color)
    for x, name in zip(coords[3:], ["Gain over\nbase (pp)", "Retention"]):
        ax.text(x, 6.84, name, va="center", ha="center", fontsize=11, fontweight="bold", color="#0F172A")
    ax.text(305, 7.08, "Without context\nvs. Pure RL (pp)", va="center", ha="center",
            fontsize=11, fontweight="bold", color="#065F46")
    ax.vlines(279, -0.42, 6.43, color="#94A3B8", linewidth=0.9)
    for y, row in zip(ys, rows):
        vals = [score(row[i]) for i in (1, 2, 4)]
        ax.plot([min(vals), max(vals)], [y, y], color="#CBD5E1", linewidth=3.5, zorder=1)
        for value, color, marker, x, offset in zip(vals, colors, markers, coords, [0.17, 0, -0.17]):
            ax.scatter(value, y + offset, s=46, marker=marker, color=color,
                       edgecolor="white", linewidth=0.75, zorder=3)
            ax.text(x, y, f"{value:.2f}", va="center", ha="center", fontsize=11.4, color=color)
        ax.text(coords[3], y, f"{score(row[5]):+.2f}", va="center", ha="center",
                fontsize=11.4, color="#334155")
        ax.text(coords[-1], y, f"{score(row[6]):.1f}%", va="center", ha="center",
                fontsize=11.4, fontweight="bold", color="#0F172A")
        margin = score(row[8])
        end = 279 + 3.25 * margin
        ax.plot([279, end], [y, y], color="#63BEAE", linewidth=5, solid_capstyle="butt")
        ax.scatter(end, y, s=23, color="#087F68", zorder=4)
        ax.text(end + 2, y, f"{margin:+.2f}", ha="left", va="center",
                fontsize=11.4, fontweight="bold", color="#065F46")
    ax.set_yticks(ys, GROUPS, fontsize=11.2, fontweight="bold", color="#0F172A")
    ax.set_ylim(-0.55, 7.65)
    ax.set_xlim(0, 333)
    ticks = np.arange(0, 101, 20)
    ax.set_xticks(ticks, [f"{v}%" for v in ticks], fontsize=10, color="#475569")
    ax.vlines(ticks, -0.48, 6.50, linestyle="--", linewidth=0.75, color="#CBD5E1", zorder=0.5)
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    save_all(fig, "fig4_internalization")


if __name__ == "__main__":
    build_fig1_main()
    build_fig2_val_curves()
    build_fig3_l2_gating()
    build_fig4_internalization()
    print("Generated fig1, fig2, fig3, fig4 successfully in", OUT_DIR)
