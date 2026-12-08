"""Top-Venue Style Variant 2 (SEARL / EVOTOOL ACL 2026 style):
Top Shared Experience Pipeline + Horizontal Bus + Modular Tri-Column Lanes (L1 / L2 / L3) + Bottom Isolated Eval Strip.

Strictly programmatic vector layout + individual transparent AI icons + micro-diagrams.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from fig_primitives import (
    C, setup_fonts, card, pill, badge_header, arrow,
    place_icon, draw_rollout_fan, draw_case_stack, draw_rrf_mini, draw_grpo_bars, save_fig,
)


def render(lang: str = "en") -> None:
    setup_fonts(lang)
    zh = (lang == "zh")

    fig, ax = plt.subplots(figsize=(14.0, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ── TOP BAND (Stage 1): Shared Experience Construction Pipeline ────────────
    ty, th = 0.675, 0.290
    card(ax, 0.012, ty, 0.976, th, fc="#f8fafc", ec="#cbd5e1", lw=1.35, r=0.018, zorder=1)
    badge_header(
        ax, 0.024, ty + th - 0.036, "Stage 1",
        "共享情景经验构建（演化集 · Qwen3.5-4B）" if zh else "Shared Experience Construction (Evo Split · Qwen3.5-4B)",
        badge_fc=C["cb_ac"], badge_w=0.062, fs_title=10.3,
    )

    cy = ty + 0.120
    bh = 0.188

    # Node 1: Cold-Start A0
    n1x, n1w = 0.026, 0.178
    card(ax, n1x, cy - bh / 2, n1w, bh, fc="white", ec="#cbd5e1", lw=1.15, r=0.014, shadow=True, zorder=3)
    place_icon(ax, "robot.png", n1x + 0.044, cy, zoom=0.122, zorder=6)
    ax.text(n1x + 0.126, cy + 0.042, r"$\mathbf{A_0}\;(\emptyset,\emptyset,\theta_0)$",
            ha="center", va="center", fontsize=9.4, color=C["ink"], zorder=6)
    pill(ax, n1x + 0.080, cy - 0.048, 0.090, 0.044, "演化 / 测试集" if zh else r"$\mathcal{D}_{\mathrm{evo}}\,/\,\mathcal{D}_{\mathrm{test}}$",
         fc=C["l1_pill"], ec=C["l1_bd"], tc=C["l1_ac"], fs=7.7 if zh else 8.4)

    arrow(ax, (n1x + n1w + 0.003, cy), (0.225, cy), color=C["muted"], lw=2.0, ms=13)

    # Node 2: N=8 Online Rollout Fan
    n2x, n2w = 0.228, 0.212
    card(ax, n2x, cy - bh / 2, n2w, bh, fc="white", ec="#cbd5e1", lw=1.15, r=0.014, shadow=True, zorder=3)
    ax.text(n2x + 0.055, cy + 0.056, "在线采样" if zh else "Rollouts",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=C["ink"], zorder=6)
    pill(ax, n2x + 0.017, cy - 0.008, 0.076, 0.038, "N = 8", fc=C["l1_bg"], ec=C["l1_bd"], tc=C["l1_ac"], fs=8.0)
    ax.text(n2x + 0.055, cy - 0.056, "✓ 成功 / × 失败" if zh else "✓ Pass / × Fail", ha="center", va="center", fontsize=7.5, color=C["muted"], zorder=6)
    draw_rollout_fan(ax, n2x + 0.110, cy, n2x + n2w - 0.018, 0.132, n_pass=4, n_fail=4, zorder=6)

    arrow(ax, (n2x + n2w + 0.003, cy), (0.465, cy), color=C["cb_ac"], lw=2.0, ms=13)

    # Node 3: 3-Way Reflection
    n3x, n3w = 0.468, 0.244
    card(ax, n3x, cy - bh / 2, n3w, bh, fc="white", ec=C["amber_bd"], lw=1.15, r=0.014, shadow=True, zorder=3)
    place_icon(ax, "reflection.png", n3x + 0.036, cy, zoom=0.076, zorder=6)
    ax.text(n3x + 0.150, cy + 0.062, "三路轨迹反思" if zh else "3-Way Reflection",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color=C["ink"], zorder=6)
    for ri, (rt, rfc, rec, rtc) in enumerate([
        ("✓ 成功→流程" if zh else "✓ Pass→Proc", C["pass_bg"], C["pass_bd"], C["pass_ac"]),
        ("× 失败→避坑" if zh else "× Fail→Pitfall", C["fail_bg"], C["fail_bd"], C["fail_ac"]),
        ("⇄ 正负对比归因" if zh else "⇄ Pass vs. Fail Contrast", C["con_bg"], C["con_bd"], C["con_ac"]),
    ]):
        if ri < 2:
            pill(ax, n3x + 0.072 + ri * 0.083, cy + 0.002, 0.078, 0.046, rt, fc=rfc, ec=rec, tc=rtc, fs=7.3, r=0.008)
        else:
            pill(ax, n3x + 0.088, cy - 0.060, 0.132, 0.046, rt, fc=rfc, ec=rec, tc=rtc, fs=7.4, r=0.008)

    arrow(ax, (n3x + n3w + 0.003, cy), (0.735, cy), color=C["cb_ac"], lw=2.0, ms=13)

    # Node 4: Shared Case Bank D_mem
    n4x, n4w = 0.738, 0.236
    card(ax, n4x, cy - bh / 2, n4w, bh, fc=C["cb_bg"], ec=C["cb_ac"], lw=1.6, r=0.014, shadow=True, zorder=3)
    place_icon(ax, "database.png", n4x + 0.040, cy + 0.004, zoom=0.122, zorder=6)
    draw_case_stack(ax, n4x + 0.080, cy - 0.036, 0.056, 0.084, zorder=5)
    ax.text(n4x + 0.184, cy + 0.044, r"$\mathbf{\mathcal{D}_{\mathrm{mem}}}$",
            ha="center", va="center", fontsize=11.5, color="#0c4a6e", zorder=6)
    pill(ax, n4x + 0.144, cy - 0.048, 0.080, 0.044, "Dense+BM25",
         fc="white", ec=C["cb_bd"], tc=C["cb_ac"], fs=7.2, r=0.008)

    # ── HORIZONTAL SHARED EXPERIENCE BUS ───────────────────────────────────────
    bus_y = 0.618
    ax.plot([0.165, 0.856], [bus_y, bus_y], color=C["cb_ac"], lw=2.6, zorder=4)
    # Drop from D_mem to bus
    ax.plot([n4x + n4w / 2, n4x + n4w / 2], [cy - bh / 2, bus_y], color=C["cb_ac"], lw=2.6, zorder=4)
    pill(ax, 0.545, bus_y - 0.019, 0.245, 0.038,
         r"共享经验总线 $\mathcal{D}_{\mathrm{mem}}$（驱动 L1 & L2）" if zh else r"Shared Experience Bus ($\mathcal{D}_{\mathrm{mem}}$)",
         fc="white", ec=C["cb_ac"], tc="#0c4a6e", fs=8.0, lw=1.2, zorder=6)

    # ── MIDDLE BAND (Stage 2): Three Modular Parallel Lanes (L1 | L2 | L3) ─────
    ly, lh = 0.222, 0.348
    lw_lane = 0.306
    lx_list = [0.012, 0.347, 0.682]

    # Bus down arrows to L1 and L2; and lateral Freeze arrow L1/L2 -> L3
    arrow(ax, (lx_list[0] + lw_lane / 2, bus_y), (lx_list[0] + lw_lane / 2, ly + lh + 0.003), color=C["l1_ac"], lw=2.2, ms=13)
    arrow(ax, (lx_list[1] + lw_lane / 2, bus_y), (lx_list[1] + lw_lane / 2, ly + lh + 0.003), color=C["l2_ac"], lw=2.2, ms=13)

    # --- LANE 1: L1 Static Skill ---
    x = lx_list[0]
    card(ax, x, ly, lw_lane, lh, fc=C["l1_bg"], ec=C["l1_bd"], lw=1.5, r=0.018, shadow=True, zorder=2)
    badge_header(ax, x + 0.014, ly + lh - 0.036, "L1", "静态技能提炼 (S)" if zh else "Static Skill (S)",
                 badge_fc=C["l1_ac"], title_tc="#1e3a8a", badge_w=0.034, fs_title=10.2)
    place_icon(ax, "skill_playbook.png", x + 0.068, ly + 0.195, zoom=0.115, zorder=6)
    pill(ax, x + 0.132, ly + 0.212, 0.156, 0.056, r"从 $\mathcal{D}_{\mathrm{mem}}$ 提炼技能" if zh else "Distill Skills",
         fc="white", ec=C["l1_bd"], tc="#1e40af", fs=8.5, r=0.010)
    pill(ax, x + 0.132, ly + 0.140, 0.156, 0.056, "过长上下文摘要" if zh else "Context Summary",
         fc="white", ec=C["l1_bd"], tc="#1e40af", fs=8.5, r=0.010)
    # Output pill S*
    pill(ax, x + 0.024, ly + 0.032, lw_lane - 0.048, 0.068,
         "输出静态技能  S*" if zh else r"Static Skill Output   $\mathbf{S^*}$",
         fc="white", ec=C["l1_ac"], tc=C["l1_ac"], fs=9.5, lw=1.6, r=0.012)

    # --- LANE 2: L2 Dynamic Memory ---
    x = lx_list[1]
    card(ax, x, ly, lw_lane, lh, fc=C["l2_bg"], ec=C["l2_bd"], lw=1.5, r=0.018, shadow=True, zorder=2)
    badge_header(ax, x + 0.014, ly + lh - 0.036, "L2", "情景记忆动态检索 (M)" if zh else "Dynamic Memory (M)",
                 badge_fc=C["l2_ac"], title_tc="#115e59", badge_w=0.034, fs_title=10.2)
    place_icon(ax, "memory_cards.png", x + 0.062, ly + 0.198, zoom=0.105, zorder=6)
    draw_rrf_mini(ax, x + 0.122, ly + 0.152, 0.168, 0.116, zorder=5)
    ax.text(x + 0.206, ly + 0.126, "逐轮动态重检 + 门控" if zh else "Per-Turn Re-Query + Gate",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f766e", zorder=6)
    pill(ax, x + 0.024, ly + 0.032, lw_lane - 0.048, 0.068,
         "输出动态记忆  M*" if zh else r"Dynamic Memory Output   $\mathbf{M^*}$",
         fc="white", ec=C["l2_ac"], tc=C["l2_ac"], fs=9.5, lw=1.6, r=0.012)

    # --- LANE 3: L3 Multi-Turn RL ---
    x = lx_list[2]
    card(ax, x, ly, lw_lane, lh, fc=C["l3_bg"], ec=C["l3_bd"], lw=1.5, r=0.018, shadow=True, zorder=2)
    badge_header(ax, x + 0.014, ly + lh - 0.036, "L3", r"多轮 RL 巩固 ($\theta^*$)" if zh else r"Multi-Turn RL ($\theta^*$)",
                 badge_fc=C["l3_ac"], title_tc="#4c1d95", badge_w=0.034, fs_title=10.2)
    place_icon(ax, "freeze_padlock.png", x + 0.048, ly + 0.210, zoom=0.078, zorder=6)
    ax.text(x + 0.048, ly + 0.132, "冻结 S*,M*" if zh else "Freeze S*,M*",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#5b21b6", zorder=6)
    draw_grpo_bars(ax, x + 0.094, ly + 0.145, 0.116, 0.122, zorder=5)
    ax.text(x + 0.152, ly + 0.122, "多轮 GRPO" if zh else "GRPO (N=8)",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color="#5b21b6", zorder=6)
    place_icon(ax, "brain_rl.png", x + 0.256, ly + 0.205, zoom=0.082, zorder=6)
    ax.text(x + 0.256, ly + 0.128, "权重内化" if zh else "Weights",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C["l3_ac"], zorder=6)
    pill(ax, x + 0.024, ly + 0.032, lw_lane - 0.048, 0.068,
         "输出巩固权重  θ* (4B)" if zh else r"Consolidated Weights   $\mathbf{\theta^*}$ (4B)",
         fc="white", ec=C["l3_ac"], tc=C["l3_ac"], fs=9.5, lw=1.6, r=0.012)

    # Horizontal handoff arrows between lanes: L1 -> L2 -> L3
    arrow(ax, (lx_list[0] + lw_lane + 0.002, ly + 0.066), (lx_list[1] - 0.002, ly + 0.066), color=C["l1_ac"], lw=2.0, ms=12)
    arrow(ax, (lx_list[1] + lw_lane + 0.002, ly + 0.066), (lx_list[2] - 0.002, ly + 0.066), color=C["l3_ac"], lw=2.0, ms=12)
    ax.text((lx_list[1] + lw_lane + lx_list[2]) / 2, ly + 0.104, "冻结" if zh else "Freeze",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color=C["l3_ac"], zorder=7)

    # ── ISOLATION LINE + BOTTOM BAND (Stage 3): Isolated Test Evaluation ───────
    iso_y = 0.184
    ax.plot([0.02, 0.98], [iso_y, iso_y], color=C["iso_ac"], lw=1.5, ls=(0, (6, 4)), alpha=0.82, zorder=4)
    pill(ax, 0.268, iso_y - 0.016, 0.128, 0.032, "测试集严格隔离" if zh else "Test Isolation",
         fc=C["iso_bg"], ec=C["iso_bd"], tc=C["iso_ac"], fs=7.7, zorder=7)

    # Down arrows from S*, M*, θ* into bottom eval bar
    for lx_i, col in zip(lx_list, [C["l1_ac"], C["l2_ac"], C["l3_ac"]]):
        arrow(ax, (lx_i + lw_lane / 2, ly - 0.002), (lx_i + lw_lane / 2, 0.146), color=col, lw=1.9, ms=11, zorder=6)

    ey, eh = 0.032, 0.112
    card(ax, 0.012, ey, 0.976, eh, fc=C["ev_bg"], ec=C["ev_bd"], lw=1.45, r=0.016, shadow=True, zorder=2)
    place_icon(ax, "eval_board.png", 0.048, ey + eh / 2, zoom=0.078, zorder=6)
    ax.text(0.082, ey + eh / 2 + 0.018, "测试集冻结评测" if zh else r"Frozen Evaluation  $\mathbf{A^*} = (S^*, M^*, \theta^*)$",
            ha="left", va="center", fontsize=9.8 if zh else 9.6, fontweight="bold", color="#065f46", zorder=6)
    ax.text(0.082, ey + eh / 2 - 0.022, r"$\mathbf{A^*} = (S^*, M^*, \theta^*)$" if zh else "Six Heterogeneous Benchmarks (Zero Leakage)",
            ha="left", va="center", fontsize=8.4, color=C["muted"], zorder=6)

    bmks = [
        ("ALFWorld", "#eff6ff", "#bfdbfe", "#1d4ed8"),
        ("Spreadsheet", "#f0fdfa", "#99f6e4", "#0f766e"),
        ("OfficeQA", "#f5f3ff", "#ddd6fe", "#6d28d9"),
        ("DocVQA", "#fffbeb", "#fde68a", "#b45309"),
        ("LiveMath", "#fdf2f8", "#fbcfe8", "#be185d"),
        ("SearchQA", "#f0f9ff", "#bae6fd", "#0369a1"),
    ]
    bx_start = 0.370
    bw_item = 0.094
    for bi, (bn, bfc, bec, btc) in enumerate(bmks):
        pill(ax, bx_start + bi * (bw_item + 0.008), ey + 0.024, bw_item, 0.064, bn,
             fc=bfc, ec=bec, tc=btc, fs=8.3, r=0.010, zorder=5)

    save_fig(fig, "fig2_style_searl_evotool_zh" if zh else "fig2_style_searl_evotool")


if __name__ == "__main__":
    render("en")
    render("zh")
