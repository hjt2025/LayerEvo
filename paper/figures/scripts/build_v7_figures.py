"""Generate publication-ready LayerEvo v7 figures aligned to unified No-skill baseline."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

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
    plt.close(fig)


def build_fig1_main():
    panels = [
        ("ALFWorld (50 steps · 134 test)", "Success Rate (%)", 0, 74, [0, 10, 20, 30, 40, 50, 60, 70]),
        ("SpreadsheetBench V400 (280 test)", "Exact Match (%)", 0, 24.5, [0, 5, 10, 15, 20]),
        ("OfficeQA (172 test)", "Normalized EM (%)", 0, 32, [0, 5, 10, 15, 20, 25, 30]),
        ("DocVQA (374 test)", "Mean ANLS (%)", 84, 94.2, [84, 86, 88, 90, 92, 94]),
        ("LiveMathematicianBench (65 test)", "Accuracy (%)", 0, 56, [0, 10, 20, 30, 40, 50]),
        ("SearchQA (1,400 test)", "SQuAD EM (%)", 60, 80.5, [60, 65, 70, 75, 80]),
    ]
    data = {
        "No\nskill":          [36.66, 14.73, 13.37, 86.75, 39.81, 65.85],
        "SkillOpt":       [47.01, 11.96, 21.08, 90.44, 36.35, 65.49],
        "WikiSkill":      [45.34, 12.81, 23.18, 89.27, 40.38, 64.80],
        "Trace2\nSkill":  [45.80, 12.10, 22.97, 90.00, 41.73, 65.50],
        "LayerEvo\n(w/o L3)": [59.89, 16.88, 22.02, 90.59, 43.08, 65.86],
        "LayerEvo":         [60.63, 18.88, 26.02, 91.43, 44.04, 77.04],
    }
    labels = list(data.keys())
    colors = ["#94A3B8", "#8B5CF6", "#14B8A6", "#F59E0B", "#60A5FA", "#1D4ED8"]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8), dpi=180)
    fig.subplots_adjust(hspace=0.40, wspace=0.22, top=0.84, bottom=0.10, left=0.055, right=0.985)

    fig.text(
        0.5, 0.945,
        "LayerEvo on Qwen3.5-4B — Main Benchmark Comparison (S₀ = ∅, Test Avg@8)",
        ha="center", va="center", fontsize=14.5, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.5, 0.903,
        "6-Benchmark Macro Avg:  No skill 42.9%  ·  SkillOpt 45.4%  ·  WikiSkill 46.0%  ·  Trace2Skill 46.4%  ·  LayerEvo (w/o L3) 49.7%  ·  LayerEvo 53.0% (+10.2 pp)",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )

    x = np.arange(len(labels))
    for idx, (ax, (title, ylabel, ymin, ymax, ticks)) in enumerate(zip(axes.flat, panels)):
        vals = [data[k][idx] for k in labels]
        bars = ax.bar(x, vals, width=0.60, color=colors, edgecolor="none", zorder=3)
        ax.set_ylim(ymin, ymax)
        ax.set_yticks(ticks)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=8)
        ax.set_ylabel(ylabel, fontsize=9, color="#475569")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.6, color="#334155")
        for ti, lbl in enumerate(ax.get_xticklabels()):
            if ti == 4:
                lbl.set_color("#2563EB")
                lbl.set_fontweight("bold")
            elif ti == 5:
                lbl.set_color("#1D4ED8")
                lbl.set_fontweight("bold")
        ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#E2E8F0", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=8.5, colors="#64748B")
        ax.tick_params(axis="x", length=0)

        yspan = ymax - ymin
        for bi, (bar, v) in enumerate(zip(bars, vals)):
            tc = "#1D4ED8" if bi == 5 else ("#2563EB" if bi == 4 else "#334155")
            fw = "bold" if bi >= 4 else "medium"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + yspan * 0.018,
                f"{v:.1f}%",
                ha="center", va="bottom", fontsize=8.4, fontweight=fw, color=tc,
            )

        d_no = vals[5] - vals[0]
        is_top = vals[5] >= max(vals) - 1e-6
        badge = f"+{d_no:.1f} pp vs. No skill" if is_top else f"+{d_no:.1f} pp · +{vals[5]-vals[4]:.1f} pp over w/o L3"
        fc = "#EFF6FF" if is_top else "#F1F5F9"
        ec = "#93C5FD" if is_top else "#CBD5E1"
        tc = "#1D4ED8" if is_top else "#334155"
        ax.text(
            0.03, 0.94, badge, transform=ax.transAxes,
            ha="left", va="top", fontsize=8.4, fontweight="bold", color=tc,
            bbox=dict(boxstyle="round,pad=0.30", facecolor=fc, edgecolor=ec, linewidth=0.9),
            zorder=5,
        )

    fig.text(
        0.5, 0.02,
        "LayerEvo adapts from S₀ = ∅ with validation Avg@8 selection and full-test Avg@8 evaluation. All deltas are computed relative to unified No skill (42.86%).",
        ha="center", va="center", fontsize=8.5, style="italic", color="#64748B",
    )
    save_all(fig, "fig1_main_comparison")


def build_fig2_val_curves():
    # Clean Val@8 RL trajectories (RL1 -> RL2 -> RL3), plus Pre-RL for valid non-raw context configurations.
    # Selected checkpoint index follows unrounded Val@8 selection (ties prefer RL > Pre-RL, earlier RL epoch).
    specs = [
        ("ALFWorld", "L1 + L2 + L3",
         [64.58, 63.19, 64.58, 64.58], [69.44, 69.44, 65.97, 65.28], [None, 43.75, 41.67, 41.67], 1, (37, 75.5)),
        ("SpreadsheetBench", "L1 + L2 + L3",
         [10.00, 15.31, 11.56, 15.62], [13.12, 16.88, 17.50, 14.37], [None, 8.44, 12.19, 12.19], 2, (6.0, 20.8)),
        ("OfficeQA", "L2 + L3 selected",
         [19.27, 26.04, 24.48, 27.60], [24.48, 30.21, 27.60, 31.77], [None, 27.08, 33.33, 28.65], 3, (17, 36.8)),
        ("DocVQA", "L1 + L3 selected (overlap)",
         [93.08, 92.99, 93.97, 93.75], [93.08, 92.99, 93.97, 93.75], [None, 91.06, 93.93, 94.01], 2, (89.5, 95.6)),
        ("LiveMath", "L1 + L2 + L3",
         [51.39, 48.61, 48.61, 48.61], [51.39, 48.61, 51.39, 48.61], [None, 26.39, 36.11, 40.28], 2, (23, 56.5)),
        ("SearchQA", "L2 + L3 selected",
         [60.19, 67.38, 70.12, 70.38], [61.00, 70.94, 73.25, 74.19], [None, 68.25, 71.31, 71.50], 3, (57.5, 77.5)),
    ]
    xticks = [0, 1, 2, 3]
    xlabels = ["Pre-RL", "RL1", "RL2", "RL3"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 3.50), dpi=240)
    fig.subplots_adjust(hspace=0.45, wspace=0.18, top=0.80, bottom=0.10, left=0.048, right=0.992)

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
            linewidth=1.95, zorder=4, label="L3 (Pure RL)",
        )

        sel_v = l123[sel_idx]
        h_sel = ax.scatter(
            [sel_idx], [sel_v], marker="*", s=165, facecolor="#FACC15",
            edgecolor="#065F46", linewidth=1.1, zorder=7, label="Selected Checkpoint (Val@8)",
        )

        ax.set_title(f"{bmk}  ", loc="left", fontsize=10.3, fontweight="bold", color="#0F172A", pad=5)
        ax.text(
            1.0, 1.03, tag, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.2, fontweight="bold", color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0FDFA", edgecolor="#99F6E4", linewidth=0.75),
        )
        if idx in (0, 3):
            ax.set_ylabel("Val Avg@8 (%)", fontsize=8.8, fontweight="bold", color="#475569")

        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=8.8, fontweight="medium", color="#334155")
        ax.set_xlim(-0.22, 3.35)
        ax.set_ylim(ymin, ymax)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.65, color="#E2E8F0", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=8.5, colors="#64748B")

        dy = (ymax - ymin) * 0.068
        ax.text(
            sel_idx, sel_v + dy, f"{sel_v:.1f}%",
            va="bottom", ha="center", fontsize=8.6, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=0.65),
            zorder=8,
        )

    fig.legend(
        [h3, h13, h123, h_sel],
        ["L3 (Pure RL)", "L1 + L3", "LayerEvo (Selected Stage-1 Context + L3)", "Selected Checkpoint (Val@8)"],
        loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.3,
    )
    save_all(fig, "fig2_val_reward_curves")


def build_fig3_l2_gating():
    groups = ["ALFWorld", "Spreadsheet", "OfficeQA", "DocVQA", "LiveMath", "SearchQA", "Macro Avg"]
    l1_off  = [57.00, 13.88, 17.01, 90.59, 39.04, 63.61, 46.86]
    st_040  = [60.07, 15.62, 18.90, 90.51, 43.08, 63.21, 48.57]
    st_top2 = [60.63, 16.88, 19.77, 89.75, 38.27, 52.15, 46.24]
    gated   = [59.89, 16.88, 22.02, 90.59, 43.08, 65.86, 49.72]

    fig, ax = plt.subplots(figsize=(13.0, 4.5), dpi=180)
    x = np.arange(len(groups))
    w = 0.205

    # Highlight Macro Avg column
    ax.axvspan(5.52, 6.48, color="#F1F5F9", alpha=0.85, zorder=0)

    series = [
        (l1_off,  "L1 (L2 off)",                "#94A3B8", -1.5 * w),
        (st_040,  "L1+L2 Static (wf_040)",      "#2563EB", -0.5 * w),
        (st_top2, "L1+L2 Static (wf_top2)",     "#14B8A6",  0.5 * w),
        (gated,   "Validation-Selected Context","#0F8A5F",  1.5 * w),
    ]
    for vals, label, col, off in series:
        bars = ax.bar(x + off, vals, width=w * 0.88, color=col, label=label, zorder=3)
        is_g = (label.startswith("Validation"))
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2, v + 1.3,
                f"{v + 1e-9:.1f}", ha="center", va="bottom",
                fontsize=7.6, fontweight=("bold" if is_g else "medium"),
                color=("#065F46" if is_g else "#334155"),
            )

    ax.set_title("Ablation II: Fixed L2 Retrieval Policies vs. Validation-Based Context Selection (Test Avg@8)",
                 fontsize=12.5, fontweight="bold", color="#0F172A", pad=12)
    ax.set_ylabel("Test Avg@8 (%)", fontsize=9.8, color="#475569")
    ax.set_ylim(0, 104)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10, fontweight="bold", color="#0F172A")
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#E2E8F0", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9, colors="#64748B")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.0)

    save_all(fig, "fig3_l2_gating_ablation")


def build_fig4_internalization():
    rows = [
        ("ALFWorld",    36.66, 60.63, 48.04),
        ("Spreadsheet", 14.73, 18.88, 15.54),
        ("OfficeQA",    13.37, 26.02, 26.31),
        ("DocVQA",      86.75, 91.43, 89.61),
        ("LiveMath",    39.81, 44.04, 40.77),
        ("SearchQA",    65.85, 77.04, 75.59),
        ("Macro Avg",   42.86, 53.01, 49.31),
    ]
    fig, ax = plt.subplots(figsize=(11.8, 4.4), dpi=180)
    ys = np.arange(len(rows))[::-1]

    ax.axhspan(-0.45, 0.45, color="#F1F5F9", alpha=0.85, zorder=0)
    for y, (name, ns, ctx, stp) in zip(ys, rows):
        lo, hi = min(ns, ctx, stp), max(ns, ctx, stp)
        ax.plot([lo, hi], [y, y], color="#CBD5E1", linewidth=4.5, solid_capstyle="round", zorder=1)
        ax.scatter([ns],  [y], s=62, color="#94A3B8", edgecolor="white", linewidth=1.2, zorder=3, label="No skill (42.86%)" if y == ys[0] else None)
        ax.scatter([ctx], [y], s=76, color="#0F8A5F", edgecolor="white", linewidth=1.2, zorder=4, label="Full LayerEvo (53.01%)" if y == ys[0] else None)
        ax.scatter([stp], [y], s=62, marker="D", color="#2563EB", edgecolor="white", linewidth=1.1, zorder=5, label="L3 Stripped (No Ctx, 49.31%)" if y == ys[0] else None)
        d_int = stp - ns
        d_ctx = ctx - ns
        col = "#0F8A5F" if d_int >= 0 else "#BE123C"
        ret = 100.0 * d_int / d_ctx
        lbl = f"Weight {d_int:+.2f} pp ({ret:.1f}%)"
        ax.text(101.5, y, lbl, va="center", ha="left", fontsize=9.0, fontweight="bold", color=col)

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, 127)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9, color="#475569")
    ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color="#E2E8F0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Ablation III: Knowledge Internalization (Full LayerEvo vs. Stripped L1/L2)",
                 fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.22), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.0)
    save_all(fig, "fig4_internalization")


if __name__ == "__main__":
    build_fig1_main()
    build_fig2_val_curves()
    build_fig3_l2_gating()
    build_fig4_internalization()
    print("Generated fig1, fig2, fig3, fig4 successfully in", OUT_DIR)
