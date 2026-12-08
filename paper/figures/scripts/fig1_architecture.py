"""Generate Figure 1: LayerEvo Hierarchical Self-Evolution Architecture (ACL / arXiv double-column)."""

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


def draw_arrow(ax, p1, p2, *, color="#475569", lw=1.6, ls="-", rad=0.0, zorder=5, ms=12.5):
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


def draw_header_bar(ax, x, y, w, h, text, *, fc, text_color="white", fs=9.6, align="left", r=0.009, zorder=4):
    draw_box(ax, x, y, w, h, fc=fc, ec="none", lw=0, r=r, zorder=zorder)
    tx = (x + w / 2) if align == "center" else (x + 0.011)
    ax.text(
        tx, y + h / 2, text,
        ha=align, va="center", fontsize=fs, fontweight="bold",
        color=text_color, zorder=zorder + 1
    )


def main():
    apply_acl_style()
    fig, ax = plt.subplots(figsize=(13.6, 7.1), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ── Top subtle banner ───────────────────────────────────────────────────────
    draw_box(ax, 0.012, 0.914, 0.976, 0.072, fc="#f8fafc", ec="#cbd5e1", lw=1.1, r=0.012, zorder=1)
    ax.text(
        0.025, 0.960,
        r"LayerEvo: Plug-and-Play Hierarchical Self-Evolution of  $A = (S,\; M,\; \theta)$",
        ha="left", va="center", fontsize=13.8, fontweight="bold", color=PALETTE["ink"], zorder=3
    )
    ax.text(
        0.025, 0.931,
        r"Pure Qwen3.5-4B (Zero External Teacher)  ·  Cold-Start $A_0 = (\emptyset, \emptyset, \theta_0)$  ·  Orthogonal Static Skill, Dynamic Memory & RL Consolidation",
        ha="left", va="center", fontsize=9.1, color=PALETTE["muted"], zorder=3
    )

    # ── Zone 1 (Left): Cold-Start Agent & Evolution Substrate ───────────────────
    z1_x, z1_w = 0.012, 0.174
    draw_box(ax, z1_x, 0.128, z1_w, 0.768, fc=PALETTE["sub_bg"], ec=PALETTE["sub_border"], lw=1.2, r=0.014, zorder=1)
    draw_header_bar(ax, z1_x + 0.008, 0.844, z1_w - 0.016, 0.042, "0. Cold-Start",
                    fc=PALETTE["sub_main"], fs=9.4, align="center")

    # Initial agent box
    draw_box(ax, z1_x + 0.011, 0.692, z1_w - 0.022, 0.132, fc="white", ec="#94a3b8", lw=1.1, r=0.010, zorder=3)
    ax.text(z1_x + z1_w / 2, 0.796, r"Initial Agent $A_0$", ha="center", va="center", fontsize=10.0, fontweight="bold", color=PALETTE["ink"], zorder=4)
    ax.text(z1_x + z1_w / 2, 0.760, r"$S_0 = \emptyset,\;\; M_0 = \emptyset$", ha="center", va="center", fontsize=9.5, color=PALETTE["l1_main"], fontweight="bold", zorder=4)
    ax.text(z1_x + z1_w / 2, 0.720, r"Base Weights $\theta_0$" + "\n(Qwen3.5-4B Instruct)", ha="center", va="center", fontsize=8.3, color=PALETTE["muted"], linespacing=1.25, zorder=4)

    # Host protocol & D_evo box
    draw_box(ax, z1_x + 0.011, 0.456, z1_w - 0.022, 0.192, fc="white", ec="#94a3b8", lw=1.1, r=0.010, zorder=3)
    ax.text(z1_x + z1_w / 2, 0.620, r"Evolution Split $\mathcal{D}_{\mathrm{evo}}$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=PALETTE["ink"], zorder=4)
    ax.text(z1_x + z1_w / 2, 0.582, r"& Host Env $\mathcal{E}$", ha="center", va="center", fontsize=9.1, fontweight="bold", color=PALETTE["sub_main"], zorder=4)
    ax.text(
        z1_x + z1_w / 2, 0.514,
        "Minimal Host Protocol:\nsnapshot · run · apply\nactivate / restore\n(Runtime × ModelConfig)",
        ha="center", va="center", fontsize=8.0, color=PALETTE["muted"], linespacing=1.34, zorder=4
    )

    # Verified trajectories box
    draw_box(ax, z1_x + 0.011, 0.154, z1_w - 0.022, 0.252, fc="#ffffff", ec="#64748b", lw=1.2, r=0.010, zorder=3)
    ax.text(z1_x + z1_w / 2, 0.378, "On-Policy Rollouts", ha="center", va="center", fontsize=9.8, fontweight="bold", color=PALETTE["ink"], zorder=4)
    ax.text(z1_x + z1_w / 2, 0.338, "Env-Verified Traces", ha="center", va="center", fontsize=8.6, color=PALETTE["muted"], zorder=4)

    draw_box(ax, z1_x + 0.020, 0.252, z1_w - 0.040, 0.056, fc="#ecfdf5", ec="#6ee7b7", lw=1.0, r=0.008, zorder=4)
    ax.text(z1_x + z1_w / 2, 0.280, "Pass Traces (r = 1)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#047857", zorder=5)
    draw_box(ax, z1_x + 0.020, 0.178, z1_w - 0.040, 0.056, fc="#fef2f2", ec="#fca5a5", lw=1.0, r=0.008, zorder=4)
    ax.text(z1_x + z1_w / 2, 0.206, "Fail Traces (r = 0)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#b91c1c", zorder=5)

    draw_arrow(ax, (z1_x + z1_w / 2, 0.692), (z1_x + z1_w / 2, 0.650), color=PALETTE["sub_main"], lw=1.5)
    draw_arrow(ax, (z1_x + z1_w / 2, 0.456), (z1_x + z1_w / 2, 0.408), color=PALETTE["sub_main"], lw=1.5)

    # ── Zone 2 (Center): Three Orthogonal Evolution Layers ──────────────────────
    c_x, c_w = 0.210, 0.590

    # --- L1 Card (Top) ---
    l1_y, l1_h = 0.666, 0.230
    draw_box(ax, c_x, l1_y, c_w, l1_h, fc=PALETTE["l1_bg"], ec=PALETTE["l1_border"], lw=1.4, r=0.014, zorder=1)
    draw_header_bar(
        ax, c_x + 0.008, l1_y + l1_h - 0.046, c_w - 0.016, 0.038,
        r"L1 · Static Semantic Knowledge ($S$)  —  Long-lived plain-text skill (protocol fixed)",
        fc=PALETTE["l1_main"], fs=9.2
    )

    draw_box(ax, c_x + 0.013, l1_y + 0.020, 0.184, 0.148, fc="white", ec=PALETTE["l1_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.105, l1_y + 0.143, "Isolated Reflection", ha="center", va="center", fontsize=9.4, fontweight="bold", color=PALETTE["l1_main"], zorder=4)
    ax.text(
        c_x + 0.105, l1_y + 0.074,
        "• Success branch:\n   reusable procedures\n• Failure branch:\n   observed pitfalls only",
        ha="center", va="center", fontsize=8.0, color=PALETTE["ink"], linespacing=1.32, zorder=4
    )

    draw_box(ax, c_x + 0.220, l1_y + 0.020, 0.214, 0.148, fc="white", ec=PALETTE["l1_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.327, l1_y + 0.143, "Contract & Bounded Edits", ha="center", va="center", fontsize=9.4, fontweight="bold", color=PALETTE["l1_main"], zorder=4)
    ax.text(
        c_x + 0.327, l1_y + 0.074,
        "• Env contract constraints\n• Compact length cap\n• Multi-epoch iterative\n   updates (4B proposer)",
        ha="center", va="center", fontsize=8.0, color=PALETTE["ink"], linespacing=1.32, zorder=4
    )

    draw_box(ax, c_x + 0.458, l1_y + 0.038, 0.118, 0.112, fc="#dbeafe", ec=PALETTE["l1_main"], lw=1.4, r=0.012, zorder=3)
    ax.text(c_x + 0.517, l1_y + 0.114, "Optimal Skill", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["l1_main"], zorder=4)
    ax.text(c_x + 0.517, l1_y + 0.072, r"$S^*$", ha="center", va="center", fontsize=13.8, fontweight="bold", color=PALETTE["l1_main"], zorder=4)

    draw_arrow(ax, (c_x + 0.198, l1_y + 0.094), (c_x + 0.218, l1_y + 0.094), color=PALETTE["l1_main"], lw=1.5)
    draw_arrow(ax, (c_x + 0.435, l1_y + 0.094), (c_x + 0.456, l1_y + 0.094), color=PALETTE["l1_main"], lw=1.5)

    # --- L2 Card (Middle) ---
    l2_y, l2_h = 0.378, 0.266
    draw_box(ax, c_x, l2_y, c_w, l2_h, fc=PALETTE["l2_bg"], ec=PALETTE["l2_border"], lw=1.4, r=0.014, zorder=1)
    draw_header_bar(
        ax, c_x + 0.008, l2_y + l2_h - 0.046, c_w - 0.016, 0.038,
        r"L2 · Dynamic Memory ($M = (\mathcal{D}_{\mathrm{mem}}, \mathcal{R}, \mathcal{G}_{\mathrm{mem}})$)  —  Episodic retrieval",
        fc=PALETTE["l2_main"], fs=9.1
    )

    draw_box(ax, c_x + 0.013, l2_y + 0.020, 0.184, 0.184, fc="white", ec=PALETTE["l2_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.105, l2_y + 0.180, r"Case Bank $\mathcal{D}_{\mathrm{mem}}$", ha="center", va="center", fontsize=9.3, fontweight="bold", color=PALETTE["l2_main"], zorder=4)
    ax.text(
        c_x + 0.105, l2_y + 0.100,
        "• Indexed from $\\mathcal{D}_{\\mathrm{evo}}$ only\n  (same-task excluded)\n• Dense (Qwen3-Emb-0.6B)\n  + BM25  →  RRF ($k{=}60$)\n• Top-$K$ unique task slots",
        ha="center", va="center", fontsize=7.8, color=PALETTE["ink"], linespacing=1.32, zorder=4
    )

    draw_box(ax, c_x + 0.220, l2_y + 0.020, 0.214, 0.184, fc="white", ec=PALETTE["l2_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.327, l2_y + 0.180, r"Policy & Gating $\mathcal{G}_{\mathrm{mem}}$", ha="center", va="center", fontsize=9.3, fontweight="bold", color=PALETTE["l2_main"], zorder=4)

    policies = [
        ("L2-Hybrid:", "task-level top-K"),
        ("L2-Dynamic:", "per-turn refresh"),
        ("L2-Contrastive:", r"$\cos \geq \tau$, pitfall-only"),
        ("Bypass (Off):", "fact-heavy QA"),
    ]
    for idx, (pname, pdesc) in enumerate(policies):
        py = l2_y + 0.140 - idx * 0.0365
        draw_box(ax, c_x + 0.228, py - 0.013, 0.198, 0.029, fc="#f0fdfa" if idx < 3 else "#fffbeb",
                 ec="#99f6e4" if idx < 3 else "#fcd34d", lw=0.8, r=0.005, zorder=4)
        ax.text(c_x + 0.234, py + 0.001, f"{pname} {pdesc}", ha="left", va="center",
                fontsize=7.45, fontweight="bold" if idx == 2 else "normal",
                color=PALETTE["l2_main"] if idx < 3 else PALETTE["warn_main"], zorder=5)

    draw_box(ax, c_x + 0.458, l2_y + 0.056, 0.118, 0.112, fc="#ccfbf1", ec=PALETTE["l2_main"], lw=1.4, r=0.012, zorder=3)
    ax.text(c_x + 0.517, l2_y + 0.132, "Gated Memory", ha="center", va="center", fontsize=9.0, fontweight="bold", color=PALETTE["l2_main"], zorder=4)
    ax.text(c_x + 0.517, l2_y + 0.090, r"$M^*$", ha="center", va="center", fontsize=13.8, fontweight="bold", color=PALETTE["l2_main"], zorder=4)

    draw_arrow(ax, (c_x + 0.198, l2_y + 0.112), (c_x + 0.218, l2_y + 0.112), color=PALETTE["l2_main"], lw=1.5)
    draw_arrow(ax, (c_x + 0.435, l2_y + 0.112), (c_x + 0.456, l2_y + 0.112), color=PALETTE["l2_main"], lw=1.5)

    # --- L3 Card (Bottom) ---
    l3_y, l3_h = 0.128, 0.228
    draw_box(ax, c_x, l3_y, c_w, l3_h, fc=PALETTE["l3_bg"], ec=PALETTE["l3_border"], lw=1.4, r=0.014, zorder=1)
    draw_header_bar(
        ax, c_x + 0.008, l3_y + l3_h - 0.046, c_w - 0.016, 0.038,
        r"L3 · Parametric Consolidation ($\theta \to \theta^*$)  —  Outcome-verified GRPO",
        fc=PALETTE["l3_main"], fs=9.2
    )

    draw_box(ax, c_x + 0.013, l3_y + 0.020, 0.184, 0.146, fc="white", ec=PALETTE["l3_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.105, l3_y + 0.141, r"Freeze $(S^*, M^*)$", ha="center", va="center", fontsize=9.4, fontweight="bold", color=PALETTE["l3_main"], zorder=4)
    ax.text(
        c_x + 0.105, l3_y + 0.072,
        "• Exact train–eval parity\n• Higher pass rate lifts\n  positive reward density\n  for 4B cold-start RL",
        ha="center", va="center", fontsize=7.9, color=PALETTE["ink"], linespacing=1.32, zorder=4
    )

    draw_box(ax, c_x + 0.220, l3_y + 0.020, 0.214, 0.146, fc="white", ec=PALETTE["l3_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.327, l3_y + 0.141, "Multi-Round GRPO", ha="center", va="center", fontsize=9.4, fontweight="bold", color=PALETTE["l3_main"], zorder=4)
    ax.text(
        c_x + 0.327, l3_y + 0.072,
        "• Group rollouts on $\\mathcal{D}_{\\mathrm{evo}}$\n• Verifiable env rewards\n• Internalize L1/L2 habits\n  into Qwen3.5-4B weights",
        ha="center", va="center", fontsize=7.9, color=PALETTE["ink"], linespacing=1.32, zorder=4
    )

    draw_box(ax, c_x + 0.458, l3_y + 0.036, 0.118, 0.112, fc="#ede9fe", ec=PALETTE["l3_main"], lw=1.4, r=0.012, zorder=3)
    ax.text(c_x + 0.517, l3_y + 0.112, "Consolidated", ha="center", va="center", fontsize=9.0, fontweight="bold", color=PALETTE["l3_main"], zorder=4)
    ax.text(c_x + 0.517, l3_y + 0.070, r"$\theta^*$", ha="center", va="center", fontsize=13.8, fontweight="bold", color=PALETTE["l3_main"], zorder=4)

    draw_arrow(ax, (c_x + 0.198, l3_y + 0.093), (c_x + 0.218, l3_y + 0.093), color=PALETTE["l3_main"], lw=1.5)
    draw_arrow(ax, (c_x + 0.435, l3_y + 0.093), (c_x + 0.456, l3_y + 0.093), color=PALETTE["l3_main"], lw=1.5)

    # ── Inter-Zone & Inter-Layer Connectors ─────────────────────────────────────
    # Rollouts -> L1 and L2 (clean orthogonal gutter at x=0.198)
    ax.plot([z1_x + z1_w - 0.011, 0.198], [0.280, 0.280], color=PALETTE["sub_main"], lw=1.5, zorder=4)
    ax.plot([0.198, 0.198], [0.280, 0.760], color=PALETTE["sub_main"], lw=1.5, zorder=4)
    draw_arrow(ax, (0.198, 0.760), (c_x + 0.011, 0.760), color=PALETTE["l1_main"], lw=1.5)
    draw_arrow(ax, (0.198, 0.490), (c_x + 0.011, 0.490), color=PALETTE["l2_main"], lw=1.5)

    # L1 verified trajectories -> L2 Case Bank
    draw_arrow(ax, (c_x + 0.105, l1_y + 0.018), (c_x + 0.105, l2_y + l2_h - 0.002),
               color=PALETTE["l2_main"], lw=1.3, ls="--", ms=11)
    ax.text(c_x + 0.114, 0.654, "verified traces", ha="left", va="center", fontsize=7.6,
            style="italic", color=PALETTE["l2_main"], zorder=6)

    # S* -> M* -> L3 handoff (labels placed cleanly to the LEFT so zero clipping!)
    draw_arrow(ax, (c_x + 0.517, l1_y + 0.036), (c_x + 0.517, l2_y + 0.170),
               color=PALETTE["l1_main"], lw=1.3, ls=":", ms=11)
    draw_arrow(ax, (c_x + 0.517, l2_y + 0.054), (c_x + 0.517, l3_y + 0.150),
               color=PALETTE["l3_main"], lw=1.5, ls="-", ms=12)
    ax.text(c_x + 0.508, 0.366, r"freeze $(S^*, M^*)$", ha="right", va="center", fontsize=7.8,
            fontweight="bold", color=PALETTE["l3_main"], zorder=6)

    # ── Bottom Governance Strip (Under Zone 1 & Zone 2) ─────────────────────────
    draw_box(ax, 0.012, 0.022, 0.788, 0.084, fc="#f8fafc", ec="#94a3b8", lw=1.1, ls="--", r=0.010, zorder=2)
    ax.text(
        0.026, 0.079,
        "Shared Self-Evolution Governance & Attribution Controls",
        ha="left", va="center", fontsize=9.3, fontweight="bold", color=PALETTE["sub_main"], zorder=3
    )
    ax.text(
        0.026, 0.045,
        "• Budget Ledger (tokens, tool calls, GPU-s)   • Paired Runs & Val Gating   • Version Archive   • Pure Qwen3.5-4B Only",
        ha="left", va="center", fontsize=8.1, color=PALETTE["muted"], zorder=3
    )

    # ── Strict Zero-Leakage Firewall (Vertical dashed line) ─────────────────────
    fw_x = 0.816
    ax.plot([fw_x, fw_x], [0.022, 0.896], color="#dc2626", lw=1.5, ls=(0, (5, 3)), zorder=5)
    # Place badge cleanly below y=0.21 where ZERO arrows cross!
    ax.text(
        fw_x, 0.115,
        "D_test ISOLATED",
        ha="center", va="center", rotation=90, fontsize=7.6, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.85),
        zorder=6
    )

    # ── Zone 3 (Right): Frozen Evolved Agent & Held-Out Test Suite ──────────────
    z3_x, z3_w = 0.834, 0.154
    draw_box(ax, z3_x, 0.022, z3_w, 0.874, fc=PALETTE["eval_bg"], ec=PALETTE["eval_border"], lw=1.3, r=0.014, zorder=1)
    draw_header_bar(ax, z3_x + 0.008, 0.844, z3_w - 0.016, 0.042, "Held-Out Test",
                    fc=PALETTE["eval_main"], fs=9.6, align="center")

    # Frozen Agent A* card
    draw_box(ax, z3_x + 0.010, 0.562, z3_w - 0.020, 0.258, fc="white", ec=PALETTE["eval_main"], lw=1.4, r=0.010, zorder=3)
    ax.text(z3_x + z3_w / 2, 0.792, "Frozen Agent", ha="center", va="center", fontsize=9.8, fontweight="bold", color=PALETTE["eval_main"], zorder=4)
    ax.text(z3_x + z3_w / 2, 0.750, r"$A^* = (S^*, M^*, \theta^*)$", ha="center", va="center", fontsize=9.6, fontweight="bold", color=PALETTE["ink"], zorder=4)

    comps = [
        (r"$S^*$ Static Skill", PALETTE["l1_bg"], PALETTE["l1_main"]),
        (r"$M^*$ Gated Mem.", PALETTE["l2_bg"], PALETTE["l2_main"]),
        (r"$\theta^*$ GRPO Wts.", PALETTE["l3_bg"], PALETTE["l3_main"]),
    ]
    for idx, (ctext, cbg, ccol) in enumerate(comps):
        cy = 0.696 - idx * 0.049
        draw_box(ax, z3_x + 0.017, cy - 0.017, z3_w - 0.034, 0.036, fc=cbg, ec=ccol, lw=0.9, r=0.006, zorder=4)
        ax.text(z3_x + z3_w / 2, cy + 0.001, ctext, ha="center", va="center", fontsize=8.1, fontweight="bold", color=ccol, zorder=5)

    # Held-out 6-benchmark evaluation box
    draw_box(ax, z3_x + 0.010, 0.042, z3_w - 0.020, 0.462, fc="white", ec=PALETTE["eval_border"], lw=1.2, r=0.010, zorder=3)
    ax.text(z3_x + z3_w / 2, 0.474, r"Held-Out $\mathcal{D}_{\mathrm{test}}$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=PALETTE["ink"], zorder=4)
    ax.text(z3_x + z3_w / 2, 0.436, "6 Heterogeneous\nBenchmarks", ha="center", va="center", fontsize=8.2, color=PALETTE["muted"], linespacing=1.25, zorder=4)

    bmks = [
        "ALFWorld (134)",
        "Spreadsheet (280)",
        "OfficeQA (172)",
        "DocVQA (374)",
        "LiveMath (125)",
        "SearchQA (1,400)",
    ]
    for idx, bname in enumerate(bmks):
        by = 0.372 - idx * 0.046
        draw_box(ax, z3_x + 0.017, by - 0.016, z3_w - 0.034, 0.034, fc="#f8fafc", ec="#cbd5e1", lw=0.8, r=0.005, zorder=4)
        ax.text(z3_x + z3_w / 2, by + 0.001, bname, ha="center", va="center", fontsize=7.9, color=PALETTE["ink"], zorder=5)

    ax.text(
        z3_x + z3_w / 2, 0.076,
        "One-shot final eval\n(zero feedback loop)",
        ha="center", va="center", fontsize=7.5, style="italic", color=PALETTE["eval_main"], linespacing=1.25, zorder=4
    )

    draw_arrow(ax, (z3_x + z3_w / 2, 0.562), (z3_x + z3_w / 2, 0.506), color=PALETTE["eval_main"], lw=1.6)

    # Arrows from L1 S*, L2 M*, L3 theta* across firewall cleanly to A*
    draw_arrow(ax, (c_x + 0.578, l1_y + 0.094), (z3_x + 0.008, 0.720), color=PALETTE["l1_main"], lw=1.45, rad=-0.04)
    draw_arrow(ax, (c_x + 0.578, l2_y + 0.112), (z3_x + 0.008, 0.665), color=PALETTE["l2_main"], lw=1.45, rad=0.04)
    draw_arrow(ax, (c_x + 0.578, l3_y + 0.093), (z3_x + 0.008, 0.605), color=PALETTE["l3_main"], lw=1.55, rad=0.08)

    out_dir = Path("/home/tsinghua/LayerEvo/paper/figures/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        out_path = out_dir / f"fig1_architecture.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print("Saved:", out_path)


if __name__ == "__main__":
    main()
