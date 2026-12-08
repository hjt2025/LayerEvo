"""Top-Venue Style Variant 1 (SAGE / CoEvolve ACL 2026 style):
Closed-Loop Self-Evolution Flywheel (Left) + Staged L1->L2->L3 Evolution & Eval (Right).

Strictly programmatic vector layout + individual transparent AI icons.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge

from fig_primitives import (
    C, setup_fonts, card, pill, badge_header, arrow,
    place_icon, draw_rollout_fan, draw_grpo_curve, save_fig,
)


def render(lang: str = "en") -> None:
    setup_fonts(lang)
    zh = (lang == "zh")

    fig, ax = plt.subplots(figsize=(14.0, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ── LEFT HALF: Closed-Loop Self-Evolution Flywheel (SAGE / CoEvolve vibe) ──
    fx, fy, fw, fh = 0.012, 0.040, 0.435, 0.920
    card(ax, fx, fy, fw, fh, fc="#f8fafc", ec="#cbd5e1", lw=1.35, r=0.022, zorder=1)
    badge_header(
        ax, fx + 0.015, 0.916, "Loop",
        "同底座在线自演化闭环" if zh else "Self-Evolution Flywheel",
        badge_fc=C["cb_ac"], badge_w=0.044, fs_title=10.6,
    )

    # Soft central ring track (aspect-compensated ellipse in data coords: fig is 14 x 5.8 -> x/y ~ 2.41)
    cx, cy = fx + fw * 0.50, 0.475
    rx, ry = 0.125, 0.275
    theta = np.linspace(0, 2 * np.pi, 180)
    ax.plot(cx + rx * np.cos(theta), cy + ry * np.sin(theta),
            color="#bae6fd", lw=9.0, alpha=0.55, zorder=2)
    ax.plot(cx + rx * np.cos(theta), cy + ry * np.sin(theta),
            color=C["cb_ac"], lw=1.5, ls=(0, (6, 5)), alpha=0.65, zorder=2.5)

    # Center hub: Qwen3.5-4B Self-Evo Core
    card(ax, cx - 0.056, cy - 0.088, 0.112, 0.176, fc="white", ec=C["cb_ac"], lw=1.6, r=0.020, shadow=True, zorder=5)
    ax.text(cx, cy + 0.042, "Qwen3.5-4B", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C["l1_ac"], zorder=6)
    ax.text(cx, cy - 0.002, "零外部教师" if zh else "Zero Teacher", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["slate"], zorder=6)
    pill(ax, cx - 0.046, cy - 0.068, 0.092, 0.040, "演化集" if zh else r"$\mathcal{D}_{\mathrm{evo}}$ Only",
         fc=C["l1_pill"], ec=C["l1_bd"], tc=C["l1_ac"], fs=7.6)

    # 4 Flywheel Nodes (Top, Right, Bottom, Left)
    # 1) Top: Cold-Start Agent A0
    nw, nh = 0.156, 0.155
    card(ax, cx - nw / 2, 0.720, nw, nh, fc="white", ec="#94a3b8", lw=1.25, r=0.015, shadow=True, zorder=5)
    place_icon(ax, "robot.png", cx - 0.046, 0.798, zoom=0.115, zorder=6)
    ax.text(cx + 0.024, 0.822, r"$\mathbf{A_0}$" + (" 冷启动" if zh else " Agent"), ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=C["ink"], zorder=6)
    ax.text(cx + 0.024, 0.768, r"$S_0=\emptyset,\; M_0=\emptyset$", ha="center", va="center",
            fontsize=8.2, color=C["l1_ac"], fontweight="bold", zorder=6)

    # 2) Right: Online Rollouts (N=8)
    rw, rh = 0.128, 0.262
    rx_box = fx + fw - rw - 0.014
    card(ax, rx_box, cy - rh / 2, rw, rh, fc="white", ec=C["pass_bd"], lw=1.25, r=0.015, shadow=True, zorder=5)
    ax.text(rx_box + rw / 2, cy + rh / 2 - 0.026, "在线采样" if zh else "Rollouts",
            ha="center", va="center", fontsize=9.1, fontweight="bold", color=C["ink"], zorder=6)
    pill(ax, rx_box + 0.022, cy + rh / 2 - 0.082, rw - 0.044, 0.036, "N = 8",
         fc=C["l1_bg"], ec=C["l1_bd"], tc=C["l1_ac"], fs=7.8)
    draw_rollout_fan(ax, rx_box + 0.018, cy - 0.040, rx_box + rw - 0.018, 0.122, n_pass=4, n_fail=4, zorder=6)

    # 3) Bottom: 3-Way Reflection
    bw, bh = 0.215, 0.155
    card(ax, cx - bw / 2, 0.072, bw, bh, fc="white", ec=C["amber_bd"], lw=1.25, r=0.015, shadow=True, zorder=5)
    place_icon(ax, "reflection.png", cx - 0.074, 0.150, zoom=0.076, zorder=6)
    ax.text(cx + 0.022, 0.194, "三路轨迹反思" if zh else "3-Way Reflection",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color=C["ink"], zorder=6)
    for pi, (pt, pfc, pec, ptc) in enumerate([
        ("✓ 流程" if zh else "✓ Proc", C["pass_bg"], C["pass_bd"], C["pass_ac"]),
        ("× 避坑" if zh else "× Fail", C["fail_bg"], C["fail_bd"], C["fail_ac"]),
        ("⇄ 对比" if zh else "⇄ Diff", C["con_bg"], C["con_bd"], C["con_ac"]),
    ]):
        pill(ax, cx - 0.044 + pi * 0.050, 0.096, 0.046, 0.052, pt, fc=pfc, ec=pec, tc=ptc, fs=7.4, r=0.008)

    # 4) Left: Shared Case Bank D_mem
    lw_b, lh_b = 0.128, 0.275
    lx_box = fx + 0.014
    card(ax, lx_box, cy - lh_b / 2, lw_b, lh_b, fc=C["cb_bg"], ec=C["cb_ac"], lw=1.55, r=0.015, shadow=True, zorder=5)
    place_icon(ax, "database.png", lx_box + lw_b / 2, cy + 0.068, zoom=0.145, zorder=6)
    ax.text(lx_box + lw_b / 2, cy - 0.028, r"$\mathbf{\mathcal{D}_{\mathrm{mem}}}$",
            ha="center", va="center", fontsize=11.5, color="#0c4a6e", zorder=6)
    ax.text(lx_box + lw_b / 2, cy - 0.070, "共享经验库" if zh else "Case Bank",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=C["cb_ac"], zorder=6)
    pill(ax, lx_box + 0.010, cy - lh_b / 2 + 0.014, lw_b - 0.020, 0.040, "Dense+BM25",
         fc="white", ec=C["cb_bd"], tc=C["cb_ac"], fs=7.3, r=0.008)

    # Clockwise Curved Flywheel Arrows
    arrow(ax, (cx + nw / 2 + 0.002, 0.775), (rx_box + rw / 2, cy + rh / 2 + 0.008),
          color=C["l1_ac"], lw=2.3, rad=-0.26, ms=15, zorder=7)
    arrow(ax, (rx_box + rw / 2, cy - rh / 2 - 0.008), (cx + bw / 2 + 0.002, 0.165),
          color=C["pass_ac"], lw=2.3, rad=-0.26, ms=15, zorder=7)
    arrow(ax, (cx - bw / 2 - 0.002, 0.165), (lx_box + lw_b / 2, cy - lh_b / 2 - 0.008),
          color=C["amber_ac"], lw=2.3, rad=-0.26, ms=15, zorder=7)
    arrow(ax, (lx_box + lw_b / 2, cy + lh_b / 2 + 0.008), (cx - nw / 2 - 0.002, 0.775),
          color=C["cb_ac"], lw=2.3, rad=-0.26, ms=15, zorder=7)

    # ── RIGHT HALF: Hierarchical Capability Expansion (L1 -> L2 -> L3) + Eval ──
    rx0, rw0 = 0.486, 0.341

    # Connector pill from Flywheel to L1/L2/L3
    arrow(ax, (fx + fw + 0.004, 0.76), (rx0 - 0.004, 0.805), color=C["l1_ac"], lw=2.1, rad=-0.06, ms=13.5)
    arrow(ax, (fx + fw + 0.004, 0.50), (rx0 - 0.004, 0.500), color=C["l2_ac"], lw=2.1, rad=0.0, ms=13.5)
    ax.text((fx + fw + rx0) / 2, 0.828, "提炼" if zh else "Distill", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=C["l1_ac"], zorder=8)
    ax.text((fx + fw + rx0) / 2, 0.532, "检索" if zh else "Query", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=C["l2_ac"], zorder=8)

    # L1 Card
    card(ax, rx0, 0.678, rw0, 0.282, fc=C["l1_bg"], ec=C["l1_bd"], lw=1.45, r=0.018, shadow=True, zorder=2)
    badge_header(ax, rx0 + 0.012, 0.922, "L1", "静态技能" if zh else "Static Skill",
                 badge_fc=C["l1_ac"], title_tc="#1e3a8a", badge_w=0.032, fs_title=10.2)
    place_icon(ax, "skill_playbook.png", rx0 + 0.052, 0.785, zoom=0.098, zorder=6)
    ax.text(rx0 + 0.172, 0.826, "技能提炼 + 长文摘要" if zh else "Distill & Summarize",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1e40af", zorder=6)
    pill(ax, rx0 + 0.100, 0.728, 0.145, 0.056, r"从 $\mathcal{D}_{\mathrm{mem}}$ 更新 $S$" if zh else r"$\mathcal{D}_{\mathrm{mem}} \to S^*$",
         fc="white", ec=C["l1_bd"], tc=C["l1_ac"], fs=8.5, r=0.010)
    card(ax, rx0 + 0.268, 0.715, 0.058, 0.145, fc="white", ec=C["l1_ac"], lw=1.7, r=0.012, shadow=True, zorder=5)
    ax.text(rx0 + 0.297, 0.788, r"$\mathbf{S^*}$", ha="center", va="center", fontsize=15.0, color=C["l1_ac"], zorder=6)

    # L2 Card
    card(ax, rx0, 0.359, rw0, 0.282, fc=C["l2_bg"], ec=C["l2_bd"], lw=1.45, r=0.018, shadow=True, zorder=2)
    badge_header(ax, rx0 + 0.012, 0.603, "L2", "动态记忆" if zh else "Dynamic Memory",
                 badge_fc=C["l2_ac"], title_tc="#115e59", badge_w=0.032, fs_title=10.2)
    place_icon(ax, "memory_cards.png", rx0 + 0.052, 0.466, zoom=0.096, zorder=6)
    ax.text(rx0 + 0.172, 0.508, "RRF (1✓+1×) · 门控" if zh else "RRF (1✓+1×) · Gate",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color="#0f766e", zorder=6)
    pill(ax, rx0 + 0.100, 0.410, 0.145, 0.056, "逐轮动态重检注入" if zh else "Per-Turn Re-Query",
         fc="white", ec=C["l2_bd"], tc=C["l2_ac"], fs=8.4, r=0.010)
    card(ax, rx0 + 0.268, 0.396, 0.058, 0.145, fc="white", ec=C["l2_ac"], lw=1.7, r=0.012, shadow=True, zorder=5)
    ax.text(rx0 + 0.297, 0.468, r"$\mathbf{M^*}$", ha="center", va="center", fontsize=15.0, color=C["l2_ac"], zorder=6)

    # L3 Card
    card(ax, rx0, 0.040, rw0, 0.282, fc=C["l3_bg"], ec=C["l3_bd"], lw=1.45, r=0.018, shadow=True, zorder=2)
    badge_header(ax, rx0 + 0.012, 0.284, "L3", "多轮 RL 参数巩固" if zh else "Multi-Turn GRPO",
                 badge_fc=C["l3_ac"], title_tc="#4c1d95", badge_w=0.032, fs_title=10.2)
    place_icon(ax, "freeze_padlock.png", rx0 + 0.048, 0.160, zoom=0.080, zorder=6)
    ax.text(rx0 + 0.048, 0.072, "冻结 S*,M*" if zh else "Freeze S*,M*",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#5b21b6", zorder=6)
    arrow(ax, (rx0 + 0.088, 0.155), (rx0 + 0.105, 0.155), color=C["l3_ac"], lw=1.7, ms=11)
    draw_grpo_curve(ax, rx0 + 0.107, 0.095, 0.116, 0.132, zorder=4)
    ax.text(rx0 + 0.165, 0.068, "奖励更稠密" if zh else "Denser Reward",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color="#5b21b6", zorder=6)
    arrow(ax, (rx0 + 0.225, 0.155), (rx0 + 0.244, 0.155), color=C["l3_ac"], lw=1.7, ms=11)
    card(ax, rx0 + 0.246, 0.068, 0.080, 0.175, fc="white", ec=C["l3_ac"], lw=1.7, r=0.012, shadow=True, zorder=5)
    place_icon(ax, "brain_rl.png", rx0 + 0.286, 0.178, zoom=0.076, zorder=6)
    ax.text(rx0 + 0.286, 0.098, r"$\mathbf{\theta^*}$ (4B)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["l3_ac"], zorder=6)

    # Vertical links between L1 -> L2 -> L3
    arrow(ax, (rx0 + 0.297, 0.676), (rx0 + 0.297, 0.643), color=C["l1_ac"], lw=1.9, ms=11)
    arrow(ax, (rx0 + 0.297, 0.357), (rx0 + 0.297, 0.324), color=C["l3_ac"], lw=1.9, ms=11)

    # ── FAR RIGHT: Isolated Eval Tower ─────────────────────────────────────────
    ax.plot([0.844, 0.844], [0.05, 0.95], color=C["iso_ac"], lw=1.5, ls=(0, (5, 4)), alpha=0.8, zorder=3)

    ex, ew = 0.860, 0.128
    card(ax, ex, 0.040, ew, 0.920, fc=C["ev_bg"], ec=C["ev_bd"], lw=1.45, r=0.018, zorder=1)
    badge_header(ax, ex + 0.010, 0.916, "✓", "测试集" if zh else "Test Eval",
                 badge_fc=C["ev_ac"], title_tc="#065f46", badge_w=0.026, fs_title=9.8)
    place_icon(ax, "eval_board.png", ex + ew / 2, 0.775, zoom=0.095, zorder=6)
    ax.text(ex + ew / 2, 0.655, r"$\mathbf{A^*} = (S^*, M^*, \theta^*)$",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#065f46", zorder=6)

    bmks = [
        ("ALFWorld", "#eff6ff", "#bfdbfe", "#1d4ed8"),
        ("Spreadsheet", "#f0fdfa", "#99f6e4", "#0f766e"),
        ("OfficeQA", "#f5f3ff", "#ddd6fe", "#6d28d9"),
        ("DocVQA", "#fffbeb", "#fde68a", "#b45309"),
        ("LiveMath", "#fdf2f8", "#fbcfe8", "#be185d"),
        ("SearchQA", "#f0f9ff", "#bae6fd", "#0369a1"),
    ]
    for bi, (bn, bfc, bec, btc) in enumerate(bmks):
        by = 0.535 - bi * 0.080
        pill(ax, ex + 0.014, by, ew - 0.028, 0.056, bn, fc=bfc, ec=bec, tc=btc, fs=8.1, r=0.009)

    arrow(ax, (rx0 + rw0 + 0.002, 0.81), (ex - 0.003, 0.78), color=C["l1_ac"], lw=1.8, ms=12)
    arrow(ax, (rx0 + rw0 + 0.002, 0.49), (ex - 0.003, 0.74), color=C["l2_ac"], lw=1.8, rad=0.14, ms=12)
    arrow(ax, (rx0 + rw0 + 0.002, 0.18), (ex - 0.003, 0.70), color=C["l3_ac"], lw=1.8, rad=0.18, ms=12)

    save_fig(fig, "fig2_style_sage_coevolve_zh" if zh else "fig2_style_sage_coevolve")


if __name__ == "__main__":
    render("en")
    render("zh")
