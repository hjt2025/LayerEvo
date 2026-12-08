"""Generate Figure 2 (English): LayerEvo Architecture (4 symmetric columns + bottom flow summary bar)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from style import PALETTE, apply_acl_style


def draw_box(ax, x, y, w, h, *, fc="#ffffff", ec="#cbd5e1", lw=1.2, ls="-", r=0.012, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(ax, p1, p2, *, color="#475569", lw=1.55, ls="-", rad=0.0, zorder=5, ms=12.5):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=0.55,head_width=0.32",
        mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_header_bar(ax, x, y, w, h, text, *, fc, text_color="white", fs=9.2, align="left", r=0.009, zorder=4):
    draw_box(ax, x, y, w, h, fc=fc, ec="none", lw=0, r=r, zorder=zorder)
    tx = (x + w / 2) if align == "center" else (x + 0.010)
    ax.text(
        tx, y + h / 2, text,
        ha=align, va="center", fontsize=fs, fontweight="bold",
        color=text_color, zorder=zorder + 1
    )


def main():
    apply_acl_style()
    fig, ax = plt.subplots(figsize=(14.0, 7.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ── Top Compact Title Banner ────────────────────────────────────────────────
    draw_box(ax, 0.010, 0.932, 0.980, 0.054, fc="#f8fafc", ec="#cbd5e1", lw=1.1, r=0.011, zorder=1)
    ax.text(
        0.500, 0.959,
        r"LayerEvo Architecture: Experience-Bank-Centered Hierarchical Self-Evolution of  $A = (S,\; M,\; \theta)$",
        ha="center", va="center", fontsize=13.2, fontweight="bold", color=PALETTE["ink"], zorder=3
    )

    COL_Y, COL_H = 0.090, 0.826

    # ── Col 1: Cold-Start & Online Rollouts ─────────────────────────────────────
    z1_x, z1_w = 0.010, 0.168
    draw_box(ax, z1_x, COL_Y, z1_w, COL_H, fc=PALETTE["sub_bg"], ec=PALETTE["sub_border"], lw=1.2, r=0.013, zorder=1)
    draw_header_bar(ax, z1_x + 0.007, 0.866, z1_w - 0.014, 0.041, "0. Cold-Start",
                    fc=PALETTE["sub_main"], fs=9.4, align="center")

    draw_box(ax, z1_x + 0.010, 0.706, z1_w - 0.020, 0.140, fc="white", ec="#94a3b8", lw=1.1, r=0.010, zorder=3)
    ax.text(z1_x + z1_w / 2, 0.816, r"Initial Agent $A_0$", ha="center", va="center", fontsize=9.7, fontweight="bold", color=PALETTE["ink"], zorder=4)
    ax.text(z1_x + z1_w / 2, 0.778, r"$S_0 = \emptyset,\;\; M_0 = \emptyset$", ha="center", va="center", fontsize=9.4, color=PALETTE["l1_main"], fontweight="bold", zorder=4)
    ax.text(z1_x + z1_w / 2, 0.735, r"Base Weights $\theta_0$" + "\n(Qwen3.5-4B)", ha="center", va="center", fontsize=8.2, color=PALETTE["muted"], linespacing=1.28, zorder=4)

    draw_box(ax, z1_x + 0.010, 0.448, z1_w - 0.020, 0.214, fc="white", ec="#94a3b8", lw=1.1, r=0.010, zorder=3)
    ax.text(z1_x + z1_w / 2, 0.634, "Dataset Split", ha="center", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["ink"], zorder=4)
    ax.text(z1_x + z1_w / 2, 0.596, "Evo / Test (No Val Split)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["l1_main"], zorder=4)
    ax.text(
        z1_x + z1_w / 2, 0.518,
        r"Host Env $\mathcal{E}$ (Plug-and-Play):" + "\nsnapshot · run · apply\nactivate / restore\n(Runtime × Model)",
        ha="center", va="center", fontsize=7.75, color=PALETTE["muted"], linespacing=1.38, zorder=4
    )

    draw_box(ax, z1_x + 0.010, 0.114, z1_w - 0.020, 0.284, fc="white", ec="#64748b", lw=1.2, r=0.010, zorder=3)
    ax.text(z1_x + z1_w / 2, 0.368, r"Online Rollouts ($\mathcal{D}_{\mathrm{evo}}$)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=PALETTE["ink"], zorder=4)
    ax.text(z1_x + z1_w / 2, 0.326, "N = 8 rollouts / task", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["l1_main"], zorder=4)

    draw_box(ax, z1_x + 0.018, 0.222, z1_w - 0.036, 0.062, fc="#ecfdf5", ec="#6ee7b7", lw=1.0, r=0.008, zorder=4)
    ax.text(z1_x + z1_w / 2, 0.253, "Pass Traces (r = 1)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#047857", zorder=5)
    draw_box(ax, z1_x + 0.018, 0.140, z1_w - 0.036, 0.062, fc="#fef2f2", ec="#fca5a5", lw=1.0, r=0.008, zorder=4)
    ax.text(z1_x + z1_w / 2, 0.171, "Fail Traces (r = 0)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#b91c1c", zorder=5)

    draw_arrow(ax, (z1_x + z1_w / 2, 0.706), (z1_x + z1_w / 2, 0.664), color=PALETTE["sub_main"], lw=1.5)
    draw_arrow(ax, (z1_x + z1_w / 2, 0.448), (z1_x + z1_w / 2, 0.400), color=PALETTE["sub_main"], lw=1.5)

    # ── Col 2: Shared Experience / Case Bank D_mem ──────────────────────────────
    cb_x, cb_w = 0.198, 0.178
    draw_box(ax, cb_x, COL_Y, cb_w, COL_H, fc="#f0f9ff", ec="#0284c7", lw=1.5, r=0.014, zorder=1)
    draw_header_bar(ax, cb_x + 0.007, 0.866, cb_w - 0.014, 0.041, "1. Shared Case Bank",
                    fc="#0369a1", fs=9.1, align="center")

    ax.text(cb_x + cb_w / 2, 0.836, r"Experience Store $\mathcal{D}_{\mathrm{mem}}$",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0369a1", zorder=4)

    draw_box(ax, cb_x + 0.010, 0.514, cb_w - 0.020, 0.294, fc="white", ec="#7dd3fc", lw=1.1, r=0.010, zorder=3)
    ax.text(cb_x + cb_w / 2, 0.780, "3-Way Reflection", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0369a1", zorder=4)

    branches = [
        ("Pass-Only", "extract reusable procedure", "#ecfdf5", "#6ee7b7", "#047857"),
        ("Fail-Only", "log explicit errors & causes", "#fef2f2", "#fca5a5", "#b91c1c"),
        ("Pass + Fail", "contrastive attribution", "#eff6ff", "#93c5fd", "#1d4ed8"),
    ]
    for idx, (btitle, bdesc, bfc, bec, bcol) in enumerate(branches):
        by = 0.706 - idx * 0.080
        draw_box(ax, cb_x + 0.017, by - 0.028, cb_w - 0.034, 0.064, fc=bfc, ec=bec, lw=0.9, r=0.007, zorder=4)
        ax.text(cb_x + cb_w / 2, by + 0.014, btitle, ha="center", va="center", fontsize=8.1, fontweight="bold", color=bcol, zorder=5)
        ax.text(cb_x + cb_w / 2, by - 0.012, bdesc, ha="center", va="center", fontsize=7.35, color=PALETTE["ink"], zorder=5)

    draw_box(ax, cb_x + 0.010, 0.114, cb_w - 0.020, 0.354, fc="white", ec="#0284c7", lw=1.2, r=0.010, zorder=3)
    ax.text(cb_x + cb_w / 2, 0.440, "KB Maintenance", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#0369a1", zorder=4)

    draw_box(ax, cb_x + 0.017, 0.208, cb_w - 0.034, 0.208, fc="#f8fafc", ec="#94a3b8", lw=0.9, r=0.007, zorder=4)
    ax.text(cb_x + 0.023, 0.398, r"Case Schema ($\mathcal{D}_{\mathrm{evo}}$ only)", ha="left", va="center", fontsize=7.3, fontweight="bold", color="#334155", zorder=5)
    schema_rows = [
        ("task_id", "key (upsert)"),
        ("applicability", "task scope"),
        ("procedure", "verified steps"),
        ("pitfalls", "errors & causes"),
        ("comparisons", "pass vs. fail"),
    ]
    for idx, (skey, sval) in enumerate(schema_rows):
        sy = 0.366 - idx * 0.035
        ax.text(cb_x + 0.023, sy, skey, ha="left", va="center", fontsize=7.1, fontweight="bold", color="#0369a1", zorder=5)
        ax.text(cb_x + cb_w - 0.022, sy, sval, ha="right", va="center", fontsize=6.95, color=PALETTE["ink"], zorder=5)

    draw_box(ax, cb_x + 0.017, 0.128, cb_w - 0.034, 0.066, fc="#e0f2fe", ec="#38bdf8", lw=0.9, r=0.007, zorder=4)
    ax.text(cb_x + cb_w / 2, 0.161, "Index Build (for Retrieval)\nDense + BM25 (excl. self)",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#0369a1", linespacing=1.34, zorder=5)

    draw_arrow(ax, (cb_x + cb_w / 2, 0.514), (cb_x + cb_w / 2, 0.470), color="#0369a1", lw=1.55)
    draw_arrow(ax, (z1_x + z1_w - 0.008, 0.253), (cb_x + 0.008, 0.660), color="#0369a1", lw=1.6, rad=-0.10)

    # ── Col 3: Three Orthogonal Evolution Layers ────────────────────────────────
    c_x, c_w = 0.422, 0.378

    # --- L1 Card ---
    l1_y, l1_h = 0.668, 0.248
    draw_box(ax, c_x, l1_y, c_w, l1_h, fc=PALETTE["l1_bg"], ec=PALETTE["l1_border"], lw=1.4, r=0.014, zorder=1)
    draw_header_bar(
        ax, c_x + 0.007, l1_y + l1_h - 0.046, c_w - 0.014, 0.038,
        r"L1 · Static Semantic Skill ($S$)  —  Distilled from $\mathcal{D}_{\mathrm{mem}}$",
        fc=PALETTE["l1_main"], fs=8.8
    )

    draw_box(ax, c_x + 0.012, l1_y + 0.022, 0.224, 0.162, fc="white", ec=PALETTE["l1_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.124, l1_y + 0.158, "Summarization & Skill Distillation", ha="center", va="center", fontsize=8.6, fontweight="bold", color=PALETTE["l1_main"], zorder=4)
    ax.text(
        c_x + 0.124, l1_y + 0.082,
        "• Aggregate $\\mathcal{D}_{\\mathrm{mem}}$ into high-level summary\n• Distill cross-task general skill $S$\n• Long context triggers summarization\n• New online rollouts write back to $\\mathcal{D}_{\\mathrm{mem}}$",
        ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.40, zorder=4
    )

    draw_box(ax, c_x + 0.256, l1_y + 0.044, 0.108, 0.118, fc="#dbeafe", ec=PALETTE["l1_main"], lw=1.4, r=0.012, zorder=3)
    ax.text(c_x + 0.310, l1_y + 0.124, "Static Skill", ha="center", va="center", fontsize=8.9, fontweight="bold", color=PALETTE["l1_main"], zorder=4)
    ax.text(c_x + 0.310, l1_y + 0.080, r"$S^*$", ha="center", va="center", fontsize=14.0, fontweight="bold", color=PALETTE["l1_main"], zorder=4)

    draw_arrow(ax, (c_x + 0.237, l1_y + 0.103), (c_x + 0.254, l1_y + 0.103), color=PALETTE["l1_main"], lw=1.55)

    # --- L2 Card ---
    l2_y, l2_h = 0.376, 0.266
    draw_box(ax, c_x, l2_y, c_w, l2_h, fc=PALETTE["l2_bg"], ec=PALETTE["l2_border"], lw=1.4, r=0.014, zorder=1)
    draw_header_bar(
        ax, c_x + 0.007, l2_y + l2_h - 0.046, c_w - 0.014, 0.038,
        r"L2 · Dynamic Memory ($M$)  —  From $\mathcal{D}_{\mathrm{mem}}$",
        fc=PALETTE["l2_main"], fs=8.9
    )

    draw_box(ax, c_x + 0.012, l2_y + 0.022, 0.224, 0.180, fc="white", ec=PALETTE["l2_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.124, l2_y + 0.175, "Case Memory Retrieval",
            ha="center", va="center", fontsize=8.9, fontweight="bold", color=PALETTE["l2_main"], zorder=4)
    ax.text(
        c_x + 0.124, l2_y + 0.090,
        "• Hybrid Retrieval: Embedding + BM25 RRF,\n"
        "  injecting 1 pass + 1 fail case\n\n"
        "• Dynamic Injection: per-turn re-retrieval\n"
        "  with relevance gating ($\\cos \\geq \\tau$)",
        ha="center", va="center", fontsize=7.4, color=PALETTE["ink"], linespacing=1.38, zorder=4
    )

    draw_box(ax, c_x + 0.256, l2_y + 0.053, 0.108, 0.118, fc="#ccfbf1", ec=PALETTE["l2_main"], lw=1.4, r=0.012, zorder=3)
    ax.text(c_x + 0.310, l2_y + 0.133, "Dynamic Mem.", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["l2_main"], zorder=4)
    ax.text(c_x + 0.310, l2_y + 0.089, r"$M^*$", ha="center", va="center", fontsize=14.0, fontweight="bold", color=PALETTE["l2_main"], zorder=4)

    draw_arrow(ax, (c_x + 0.237, l2_y + 0.112), (c_x + 0.254, l2_y + 0.112), color=PALETTE["l2_main"], lw=1.55)

    # --- L3 Card ---
    l3_y, l3_h = 0.090, 0.258
    draw_box(ax, c_x, l3_y, c_w, l3_h, fc=PALETTE["l3_bg"], ec=PALETTE["l3_border"], lw=1.4, r=0.014, zorder=1)
    draw_header_bar(
        ax, c_x + 0.007, l3_y + l3_h - 0.046, c_w - 0.014, 0.038,
        r"L3 · Parametric Consolidation ($\theta \to \theta^*$)",
        fc=PALETTE["l3_main"], fs=8.9
    )

    draw_box(ax, c_x + 0.012, l3_y + 0.022, 0.224, 0.170, fc="white", ec=PALETTE["l3_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.124, l3_y + 0.165, r"Freeze $(S^*, M^*)$ → Multi-Round RL", ha="center", va="center", fontsize=8.7, fontweight="bold", color=PALETTE["l3_main"], zorder=4)
    ax.text(
        c_x + 0.124, l3_y + 0.086,
        "• Exact train–eval parity under $(S^*, M^*)$\n• Multi-round GRPO training on $\\mathcal{D}_{\\mathrm{evo}}$\n• Higher L1/L2 pass rate yields denser rewards\n• Internalize high-value habits into 4B weights",
        ha="center", va="center", fontsize=7.45, color=PALETTE["ink"], linespacing=1.40, zorder=4
    )

    draw_box(ax, c_x + 0.256, l3_y + 0.048, 0.108, 0.118, fc="#ede9fe", ec=PALETTE["l3_main"], lw=1.4, r=0.012, zorder=3)
    ax.text(c_x + 0.310, l3_y + 0.128, "Weights", ha="center", va="center", fontsize=8.9, fontweight="bold", color=PALETTE["l3_main"], zorder=4)
    ax.text(c_x + 0.310, l3_y + 0.084, r"$\theta^*$", ha="center", va="center", fontsize=14.0, fontweight="bold", color=PALETTE["l3_main"], zorder=4)

    draw_arrow(ax, (c_x + 0.237, l3_y + 0.107), (c_x + 0.254, l3_y + 0.107), color=PALETTE["l3_main"], lw=1.55)

    # ── Connectors from Case Bank D_mem -> L1 & L2 ──────────────────────────────
    mid_x = (cb_x + cb_w + c_x) / 2
    draw_arrow(ax, (cb_x + cb_w - 0.001, 0.764), (c_x + 0.006, 0.764), color=PALETTE["l1_main"], lw=1.7)
    ax.text(mid_x, 0.782, "distill", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["l1_main"], zorder=6)

    draw_arrow(ax, (c_x + 0.006, 0.722), (cb_x + cb_w - 0.001, 0.722), color="#0369a1", lw=1.25, ls="--", ms=10.5)
    ax.text(mid_x, 0.708, "traces", ha="center", va="top", fontsize=7.0, style="italic", color="#0369a1", zorder=6)

    draw_arrow(ax, (cb_x + cb_w - 0.001, 0.436), (c_x + 0.006, 0.488), color=PALETTE["l2_main"], lw=1.7)
    ax.text(mid_x, 0.486, "retrieve", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["l2_main"], zorder=6)

    # Freeze (S*, M*) -> L3 handoff
    draw_arrow(ax, (c_x + 0.310, l1_y + 0.042), (c_x + 0.310, l2_y + 0.173),
               color=PALETTE["l1_main"], lw=1.3, ls=":", ms=10.5)
    draw_arrow(ax, (c_x + 0.310, l2_y + 0.051), (c_x + 0.310, l3_y + 0.168),
               color=PALETTE["l3_main"], lw=1.55, ls="-", ms=12)
    ax.text(c_x + 0.301, 0.362, r"freeze $(S^*, M^*)$", ha="right", va="center", fontsize=7.9,
            fontweight="bold", color=PALETTE["l3_main"], zorder=6)

    # ── Strict Zero-Leakage Firewall ────────────────────────────────────────────
    fw_x = 0.816
    ax.plot([fw_x, fw_x], [COL_Y, COL_Y + COL_H], color="#dc2626", lw=1.55, ls=(0, (5, 3)), zorder=5)
    ax.text(
        fw_x, 0.175,
        "D_test ISOLATED",
        ha="center", va="center", rotation=90, fontsize=7.7, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.85),
        zorder=6
    )

    # ── Col 4: Frozen Agent A* & Held-Out Test ──────────────────────────────────
    z3_x, z3_w = 0.834, 0.156
    draw_box(ax, z3_x, COL_Y, z3_w, COL_H, fc=PALETTE["eval_bg"], ec=PALETTE["eval_border"], lw=1.3, r=0.014, zorder=1)
    draw_header_bar(ax, z3_x + 0.008, 0.866, z3_w - 0.016, 0.041, "Test Evaluation",
                    fc=PALETTE["eval_main"], fs=9.3, align="center")

    draw_box(ax, z3_x + 0.010, 0.594, z3_w - 0.020, 0.252, fc="white", ec=PALETTE["eval_main"], lw=1.4, r=0.010, zorder=3)
    ax.text(z3_x + z3_w / 2, 0.818, "Frozen Agent", ha="center", va="center", fontsize=9.7, fontweight="bold", color=PALETTE["eval_main"], zorder=4)
    ax.text(z3_x + z3_w / 2, 0.778, r"$A^* = (S^*, M^*, \theta^*)$", ha="center", va="center", fontsize=9.4, fontweight="bold", color=PALETTE["ink"], zorder=4)

    comps = [
        (r"$S^*$ Static Skill", PALETTE["l1_bg"], PALETTE["l1_main"]),
        (r"$M^*$ Dynamic Mem.", PALETTE["l2_bg"], PALETTE["l2_main"]),
        (r"$\theta^*$ GRPO Wts.", PALETTE["l3_bg"], PALETTE["l3_main"]),
    ]
    for idx, (ctext, cbg, ccol) in enumerate(comps):
        cy = 0.724 - idx * 0.047
        draw_box(ax, z3_x + 0.017, cy - 0.016, z3_w - 0.034, 0.035, fc=cbg, ec=ccol, lw=0.9, r=0.006, zorder=4)
        ax.text(z3_x + z3_w / 2, cy + 0.001, ctext, ha="center", va="center", fontsize=8.0, fontweight="bold", color=ccol, zorder=5)

    draw_box(ax, z3_x + 0.010, 0.114, z3_w - 0.020, 0.436, fc="white", ec=PALETTE["eval_border"], lw=1.2, r=0.010, zorder=3)
    ax.text(z3_x + z3_w / 2, 0.522, r"Test Split $\mathcal{D}_{\mathrm{test}}$", ha="center", va="center", fontsize=9.6, fontweight="bold", color=PALETTE["ink"], zorder=4)
    ax.text(z3_x + z3_w / 2, 0.486, "6 Heterogeneous Benchmarks", ha="center", va="center", fontsize=7.6, color=PALETTE["muted"], zorder=4)

    bmks = [
        "ALFWorld (134)",
        "Spreadsheet (280)",
        "OfficeQA (172)",
        "DocVQA (374)",
        "LiveMath (125)",
        "SearchQA (1,400)",
    ]
    for idx, bname in enumerate(bmks):
        by = 0.426 - idx * 0.044
        draw_box(ax, z3_x + 0.017, by - 0.015, z3_w - 0.034, 0.033, fc="#f8fafc", ec="#cbd5e1", lw=0.8, r=0.005, zorder=4)
        ax.text(z3_x + z3_w / 2, by + 0.001, bname, ha="center", va="center", fontsize=7.9, color=PALETTE["ink"], zorder=5)

    ax.text(
        z3_x + z3_w / 2, 0.146,
        "One-shot final eval\n(zero feedback loop)",
        ha="center", va="center", fontsize=7.45, style="italic", color=PALETTE["eval_main"], linespacing=1.25, zorder=4
    )

    draw_arrow(ax, (z3_x + z3_w / 2, 0.594), (z3_x + z3_w / 2, 0.552), color=PALETTE["eval_main"], lw=1.6)

    draw_arrow(ax, (c_x + 0.366, l1_y + 0.103), (z3_x + 0.008, 0.748), color=PALETTE["l1_main"], lw=1.45, rad=-0.03)
    draw_arrow(ax, (c_x + 0.366, l2_y + 0.112), (z3_x + 0.008, 0.692), color=PALETTE["l2_main"], lw=1.45, rad=0.04)
    draw_arrow(ax, (c_x + 0.366, l3_y + 0.107), (z3_x + 0.008, 0.634), color=PALETTE["l3_main"], lw=1.55, rad=0.08)

    # ── Bottom Full-Width Flow Summary Bar ──────────────────────────────────────
    draw_box(ax, 0.010, 0.016, 0.980, 0.056, fc="#f1f5f9", ec="#94a3b8", lw=1.1, r=0.011, zorder=2)
    ax.text(
        0.500, 0.044,
        r"End-to-End Flow: Shared Case Bank $\mathcal{D}_{\mathrm{mem}}$ feeds L1 Static Skill ($S$) & L2 Dynamic Memory ($M$), then freezes $(S^*, M^*)$ for L3 GRPO ($\theta$)  (Qwen3.5-4B, zero external teacher).",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["sub_main"], zorder=3
    )

    out_dir = Path("/home/tsinghua/LayerEvo/paper/figures/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        out_path = out_dir / f"fig2_architecture.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print("Saved:", out_path)


if __name__ == "__main__":
    main()
