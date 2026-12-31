"""Build the LayerEvo Figure 1 overview in English or Chinese."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from fig_primitives import (
    C, setup_fonts, card, pill, badge_header, arrow,
    place_icon, draw_case_stack, draw_grpo_curve, save_fig,
)


def render(lang: str = "en", stem: str | None = None, *, legacy_icons: bool = False) -> None:
    setup_fonts(lang)
    zh = (lang == "zh")

    fig, ax = plt.subplots(figsize=(14.0, 5.55), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    Y0, H = 0.04, 0.92

    # ── COL 0: Cold-Start & G=8 Rollouts ───────────────────────────────────────
    x0, w0 = 0.010, 0.165
    card(ax, x0, Y0, w0, H, fc=C["neu_bg"], ec=C["neu_bd"], lw=1.25, r=0.018, zorder=1)
    if legacy_icons:
        badge_header(
            ax, x0 + 0.012, 0.918, "0",
            "冷启动与采样" if zh else "Cold-Start",
            badge_fc=C["neu_ac"], fs_title=10.3 if zh else 10.6,
        )
    else:
        ax.text(x0 + w0 / 2, 0.918, "经验采集" if zh else "Online Sampling",
                ha="center", va="center", fontsize=10.2 if zh else 9.8, fontweight="bold", color=C["ink"], zorder=5)

    # Top card: Agent A0 (clean, evo-only — test split belongs in Test Eval)
    card(ax, x0 + 0.011, 0.548, w0 - 0.022, 0.328, fc="white", ec="#e2e8f0", lw=1.1, r=0.014, shadow=True, zorder=3)
    place_icon(ax, "robot.png", x0 + w0 / 2, 0.784, zoom=0.146, zorder=5)
    ax.text(x0 + w0 / 2, 0.674, r"$\mathbf{A_0}\;(\theta_0,\;\emptyset,\;\emptyset,\;\rho)$",
            ha="center", va="center", fontsize=9.1, color=C["ink"], zorder=5)
    ax.text(x0 + w0 / 2, 0.625, "Qwen3.5-4B",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C["l1_ac"], zorder=5)
    pill(ax, x0 + 0.024, 0.566, w0 - 0.048, 0.042,
         r"演化集 $\mathcal{D}_{\mathrm{evo}}$" if zh else r"Evo Split $\mathcal{D}_{\mathrm{evo}}$",
         fc=C["l1_pill"], ec=C["l1_bd"], tc=C["l1_ac"], fs=8.0 if zh else 8.1)

    # Down arrow
    arrow(ax, (x0 + w0 / 2, 0.543), (x0 + w0 / 2, 0.487), color=C["muted"], lw=1.7, ms=12, shrinkA=0, shrinkB=0)

    # Bottom card: eight scored rollouts
    card(ax, x0 + 0.011, 0.064, w0 - 0.022, 0.418, fc="white", ec="#e2e8f0", lw=1.1, r=0.014, shadow=True, zorder=3)
    ax.text(x0 + w0 / 2, 0.448, "轨迹采样" if zh else "Rollouts",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=C["ink"], zorder=5)
    pill(ax, x0 + 0.030, 0.388, w0 - 0.060, 0.038, "G = 8 / 题" if zh else "G = 8 / task",
         fc=C["l1_bg"], ec=C["l1_bd"], tc=C["l1_ac"], fs=8.0)

    # Illustrative outcomes (Row 1: F, P, F, F; Row 2: P, F, P, F).
    outcomes = [
        (False, C["fail_ac"]), (True, C["pass_ac"]), (False, C["fail_ac"]), (False, C["fail_ac"]),
        (True, C["pass_ac"]), (False, C["fail_ac"]), (True, C["pass_ac"]), (False, C["fail_ac"]),
    ]
    axes = ax.get_position()
    display_ratio = fig.get_figwidth() * axes.width / (fig.get_figheight() * axes.height)
    block_width = 0.0210
    block_height = block_width * display_ratio
    for index, (passed, color) in enumerate(outcomes):
        cx = x0 + 0.033 + (index % 4) * 0.0330
        cy = 0.302 - (index // 4) * 0.110
        block = FancyBboxPatch(
            (cx - block_width / 2, cy - block_height / 2),
            block_width, block_height,
            boxstyle=f"round,pad=0,rounding_size={block_width * 0.16}",
            mutation_aspect=display_ratio, facecolor=color,
            edgecolor="white", linewidth=0.7, zorder=6,
        )
        block.set_gid(f"rollout-block-{index + 1}-{'success' if passed else 'failure'}")
        ax.add_patch(block)

    pill(ax, x0 + 0.018, 0.082, 0.060, 0.042, "✓ 成功" if zh else "✓ Pass",
         fc=C["pass_bg"], ec=C["pass_bd"], tc=C["pass_ac"], fs=7.8)
    pill(ax, x0 + 0.087, 0.082, 0.060, 0.042, "× 失败" if zh else "× Fail",
         fc=C["fail_bg"], ec=C["fail_bd"], tc=C["fail_ac"], fs=7.8)

    # ── COL 1: Top = Shared Experience Bank D_mem, Bottom = Trajectory Reflection ───
    x1, w1 = 0.203, 0.207

    # Top container: Shared Experience Bank D_mem (vertically spans L1 & L2 for direct straight arrows)
    cb_y, cb_h = 0.402, 0.558
    card(ax, x1, cb_y, w1, cb_h, fc=C["cb_bg"], ec=C["cb_bd"], lw=1.45, r=0.018, shadow=True, zorder=2)
    ax.text(x1 + w1 / 2, 0.918,
            r"共享经验库 $\mathcal{B}$" if zh else r"Shared Experience Bank $\mathcal{B}$",
            ha="center", va="center", fontsize=10.1 if zh else 9.5, fontweight="bold", color="#0c4a6e", zorder=5)

    # Inner white card of D_mem
    card(ax, x1 + 0.011, cb_y + 0.022, w1 - 0.022, cb_h - 0.106,
         fc="white", ec="#bae6fd", lw=1.1, r=0.014, shadow=True, zorder=3)

    # Upper zone: Database icon + Structured Cases header
    place_icon(ax, "database.png", x1 + 0.048, 0.788, zoom=0.136, zorder=6)
    ax.text(x1 + 0.081, 0.814, "结构化经验库" if zh else "Structured Cases",
            ha="left", va="center", fontsize=9.2 if zh else 8.4, fontweight="bold", color="#0c4a6e", zorder=5)
    ax.text(x1 + 0.081, 0.758, "仅索引演化集" if zh else "Evo Split Only",
            ha="left", va="center", fontsize=7.9, color=C["muted"], zorder=5)

    # Subtle divider
    ax.plot([x1 + 0.024, x1 + w1 - 0.024], [0.712, 0.712], color="#e0f2fe", lw=1.1, zorder=4)

    # Middle zone: Stacked cards graphic + 3 evidence-separated fields
    draw_case_stack(ax, x1 + 0.022, 0.558, 0.066, 0.114, zorder=5)
    tag_x = x1 + 0.098
    for ti, (tk, tc) in enumerate([
        ("成功流程" if zh else "Verified proc.", C["pass_ac"]),
        ("实际错误" if zh else "Actual errors", C["fail_ac"]),
        ("未验证建议" if zh else "Unverified hints", C["amber_ac"]),
    ]):
        ty = 0.654 - ti * 0.040
        ax.scatter([tag_x], [ty], s=20, color=tc, zorder=6)
        ax.text(tag_x + 0.008, ty, tk, ha="left", va="center", fontsize=8.3 if zh else 7.4,
                fontweight="bold", color=C["slate"], zorder=6)

    # Bottom badge inside D_mem: Dense + BM25 Index
    pill(ax, x1 + 0.021, cb_y + 0.042, w1 - 0.042, 0.060,
         "Dense + BM25 双路索引" if zh else "Dense + BM25 Index",
         fc=C["cb_pill"], ec=C["cb_bd"], tc=C["cb_ac"], fs=8.3, r=0.011)

    # Bottom container: Trajectory Reflection (separate process feeding UP into D_mem)
    ref_y, ref_h = Y0, 0.292
    card(ax, x1, ref_y, w1, ref_h, fc="white", ec=C["cb_bd"], lw=1.35, r=0.016, shadow=True, zorder=2)
    place_icon(ax, "reflection.png", x1 + 0.066 if zh else x1 + 0.060, ref_y + ref_h - 0.036, zoom=0.045, zorder=6)
    ax.text(x1 + 0.088 if zh else x1 + 0.082, ref_y + ref_h - 0.038,
            "轨迹反思" if zh else "Reflection",
            ha="left", va="center", fontsize=9.5, fontweight="bold", color="#0c4a6e", zorder=5)

    for y, title, description, bg, border, color in [
        (ref_y + 0.124, "成功反思" if zh else "Success Reflection",
         "提炼有证据支持的成功流程" if zh else "Evidence-backed procedures",
         C["pass_bg"], C["pass_bd"], C["pass_ac"]),
        (ref_y + 0.016, "失败反思" if zh else "Failure Reflection",
         "实际错误 + 未验证建议" if zh else "Actual errors + unverified hints",
         C["fail_bg"], C["fail_bd"], C["fail_ac"]),
    ]:
        card(ax, x1 + 0.013, y, w1 - 0.026, 0.094, fc=bg, ec=border,
             lw=1.0, r=0.011, zorder=4)
        ax.text(x1 + 0.024, y + 0.065, title, fontsize=8.5, fontweight="bold",
                color=color, va="center", zorder=6)
        ax.text(x1 + 0.024, y + 0.027, description, fontsize=7.7 if zh else 7.2,
                color=C["ink"], va="center", zorder=6)

    # Clean straight arrows for left-half pipeline:
    # 1) Rollouts (Col 0 bottom) -> Reflection (Col 1 bottom)
    arrow(ax, (x0 + w0 + 0.004, ref_y + ref_h / 2), (x1 - 0.004, ref_y + ref_h / 2),
          color=C["cb_ac"], lw=2.1, rad=0.0, ms=13.0, shrinkA=0, shrinkB=0).set_gid("rollouts-to-reflection")
    # 2) Reflection (Col 1 bottom) -> Shared Experience Bank D_mem (Col 1 top)
    arrow(ax, (x1 + w1 / 2, ref_y + ref_h + 0.007), (x1 + w1 / 2, cb_y - 0.007),
          color=C["cb_ac"], lw=2.1, rad=0.0, ms=12.5, shrinkA=0, shrinkB=0).set_gid("reflection-to-bank")

    # ── COL 2: Three-Layer Hierarchical Evolution (L1 / L2 / L3) ───────────────
    x2, w2 = 0.456, 0.372

    # --- L1: Static Skill (S) ---
    l1_y, l1_h = 0.676, 0.284
    card(ax, x2, l1_y, w2, l1_h, fc=C["l1_bg"], ec=C["l1_bd"], lw=1.45, r=0.016, shadow=True, zorder=2)
    badge_header(ax, x2 + 0.012, l1_y + l1_h - 0.040, "L1",
                 r"静态技能提炼 ($S$)" if zh else r"Persistent Skill ($S$)",
                 badge_fc=C["l1_ac"], title_tc="#1e3a8a", badge_w=0.034, fs_title=10.3)

    place_icon(ax, "skill_playbook.png", x2 + 0.054, l1_y + 0.115, zoom=0.102, zorder=6)
    pill(ax, x2 + 0.098, l1_y + 0.132, 0.178, 0.068,
         "提炼已验证成功流程" if zh else "Distill verified procedures",
         fc="white", ec=C["l1_bd"], tc="#1e40af", fs=8.6, r=0.011)
    pill(ax, x2 + 0.098, l1_y + 0.044, 0.178, 0.068,
         "过长上下文自动摘要" if zh else "Long-Context Summary",
         fc="white", ec=C["l1_bd"], tc="#1e40af", fs=8.5, r=0.011)
    arrow(ax, (x2 + 0.279, l1_y + 0.120), (x2 + 0.300, l1_y + 0.120), color=C["l1_ac"], lw=1.9, ms=12)
    card(ax, x2 + 0.302, l1_y + 0.048, 0.058, 0.148, fc="white", ec=C["l1_ac"], lw=1.7, r=0.012, shadow=True, zorder=5)
    ax.text(x2 + 0.331, l1_y + 0.140, r"$\mathbf{S^*}$", ha="center", va="center", fontsize=14.5, color=C["l1_ac"], zorder=6)
    ax.text(x2 + 0.331, l1_y + 0.078, "技能" if zh else "Skill", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["muted"], zorder=6)

    # --- L2: Case Retrieval (M) ---
    l2_y, l2_h = 0.358, 0.284
    card(ax, x2, l2_y, w2, l2_h, fc=C["l2_bg"], ec=C["l2_bd"], lw=1.45, r=0.016, shadow=True, zorder=2)
    badge_header(ax, x2 + 0.012, l2_y + l2_h - 0.040, "L2",
                 r"情景案例检索 ($\rho$)" if zh else r"Case Retrieval ($\rho$)",
                 badge_fc=C["l2_ac"], title_tc="#115e59", badge_w=0.034, fs_title=10.3)

    place_icon(ax, "memory_cards.png" if legacy_icons else "icon_l2_memory.png",
               x2 + 0.054, l2_y + 0.115, zoom=0.100 if legacy_icons else 0.106, zorder=6)
    retrieval_labels = (
        "静态：任务开始时检索" if zh else "Static (Start) · Dynamic (Turn)",
        "动态：逐轮重新检索" if zh else "Contrastive · Success + Pitfall",
        "对比：相关性门控" if zh else "Val@8 Gate · Selective Omission",
    )
    for index, label in enumerate(retrieval_labels):
        pill(ax, x2 + 0.098, l2_y + 0.153 - index * 0.055, 0.178, 0.046, label,
             fc="white", ec=C["l2_bd"], tc="#0f766e", fs=8.0 if zh else 7.2, r=0.009)
    arrow(ax, (x2 + 0.279, l2_y + 0.120), (x2 + 0.300, l2_y + 0.120), color=C["l2_ac"], lw=1.9, ms=12)
    card(ax, x2 + 0.302, l2_y + 0.048, 0.058, 0.148, fc="white", ec=C["l2_ac"], lw=1.7, r=0.012, shadow=True, zorder=5)
    ax.text(x2 + 0.331, l2_y + 0.140, r"$\mathbf{\mathcal{B}^*,\rho^*}$", ha="center", va="center", fontsize=11.0, color=C["l2_ac"], zorder=6)
    ax.text(x2 + 0.331, l2_y + 0.078, "经验库" if zh else "Policy", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["muted"], zorder=6)

    # --- L3: Multi-Turn RL (θ -> θ*) ---
    l3_y, l3_h = 0.040, 0.284
    card(ax, x2, l3_y, w2, l3_h, fc=C["l3_bg"], ec=C["l3_bd"], lw=1.45, r=0.016, shadow=True, zorder=2)
    badge_header(ax, x2 + 0.012, l3_y + l3_h - 0.040, "L3",
                 r"多轮 RL 巩固 ($\theta \to \theta^*$)" if zh else r"Multi-Turn RL ($\theta \to \theta^*$)",
                 badge_fc=C["l3_ac"], title_tc="#4c1d95", badge_w=0.034, fs_title=10.3)

    if legacy_icons:
        # Sub-box 1: Freeze Lock
        card(ax, x2 + 0.014, l3_y + 0.034, 0.094, 0.172, fc="white", ec=C["l3_bd"], lw=1.0, r=0.012, zorder=4)
        place_icon(ax, "freeze_padlock.png", x2 + 0.061, l3_y + 0.145, zoom=0.076, zorder=6)
        ax.text(x2 + 0.061, l3_y + 0.066, r"冻结 $(S^*,\mathcal{B}^*,\rho)$" if zh else r"Freeze $(S^*,\mathcal{B}^*,\rho)$",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color="#5b21b6", zorder=6)

        arrow(ax, (x2 + 0.111, l3_y + 0.120), (x2 + 0.130, l3_y + 0.120), color=C["l3_ac"], lw=1.8, ms=11)

        # Sub-box 2: GRPO Curve
        draw_grpo_curve(ax, x2 + 0.132, l3_y + 0.082, 0.130, 0.124, zorder=4)
        ax.text(x2 + 0.197, l3_y + 0.052, "多轮 GRPO · 结果奖励" if zh else "GRPO · Outcome Reward",
                ha="center", va="center", fontsize=7.9, fontweight="bold", color="#5b21b6", zorder=6)

        arrow(ax, (x2 + 0.264, l3_y + 0.120), (x2 + 0.284, l3_y + 0.120), color=C["l3_ac"], lw=1.8, ms=11)

        # Sub-box 3: Brain θ*
        card(ax, x2 + 0.286, l3_y + 0.034, 0.074, 0.172, fc="white", ec=C["l3_ac"], lw=1.7, r=0.012, shadow=True, zorder=5)
        place_icon(ax, "brain_rl.png", x2 + 0.323, l3_y + 0.145, zoom=0.076, zorder=6)
        ax.text(x2 + 0.323, l3_y + 0.065, r"$\mathbf{\theta^*}$ (4B)",
                ha="center", va="center", fontsize=8.9, fontweight="bold", color=C["l3_ac"], zorder=6)
    else:
        # Left icon aligned with L1/L2 (x2 + 0.054): crisp custom flat-vector snowflake (Freeze S*, B*, rho*)
        place_icon(ax, "icon_l3_snowflake.png", x2 + 0.052, l3_y + 0.152, zoom=0.086, zorder=6)
        ax.text(x2 + 0.052, l3_y + 0.074, "冻结" if zh else "Freeze",
                ha="center", va="center", fontsize=7.6 if zh else 7.4, fontweight="bold", color="#5b21b6", zorder=6)
        ax.text(x2 + 0.052, l3_y + 0.040, r"$(S^*,\mathcal{B}^*,\rho^*)$",
                ha="center", va="center", fontsize=7.3, fontweight="bold", color="#5b21b6", zorder=6)

        # Middle column aligned with L1/L2 (x2 + 0.098, w = 0.178): mini GRPO curve + compact pill
        draw_grpo_curve(ax, x2 + 0.098, l3_y + 0.106, 0.178, 0.098, zorder=4)
        pill(ax, x2 + 0.098, l3_y + 0.036, 0.178, 0.056,
             "多轮 GRPO · 结果奖励" if zh else "GRPO · Outcome Reward",
             fc="white", ec=C["l3_bd"], tc="#5b21b6", fs=8.3 if zh else 8.1, r=0.010)

        # Arrow + Output badge θ* strictly aligned with S* and M* (x2 + 0.302, w = 0.058, h = 0.148)
        arrow(ax, (x2 + 0.279, l3_y + 0.120), (x2 + 0.300, l3_y + 0.120), color=C["l3_ac"], lw=1.9, ms=12)
        card(ax, x2 + 0.302, l3_y + 0.048, 0.058, 0.148, fc="white", ec=C["l3_ac"], lw=1.7, r=0.012, shadow=True, zorder=5)
        ax.text(x2 + 0.331, l3_y + 0.140, r"$\mathbf{\theta^*}$", ha="center", va="center", fontsize=14.5, color=C["l3_ac"], zorder=6)
        ax.text(x2 + 0.331, l3_y + 0.078, "权重" if zh else "Weights", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C["muted"], zorder=6)

    # Direct straight horizontal arrows from Shared Experience Bank D_mem -> L1 & L2
    arrow(ax, (x1 + w1 + 0.006, l1_y + l1_h / 2), (x2 - 0.006, l1_y + l1_h / 2),
          color=C["l1_ac"], lw=2.1, rad=0.0, ms=13.0, shrinkA=0, shrinkB=0).set_gid("bank-to-l1")
    ax.text((x1 + w1 + x2) / 2, l1_y + l1_h / 2 + 0.036,
            "提炼" if zh else "Distill",
            ha="center", va="center", fontsize=7.6 if zh else 7.2, fontweight="bold", color=C["l1_ac"], zorder=7)

    arrow(ax, (x1 + w1 + 0.006, l2_y + l2_h / 2), (x2 - 0.006, l2_y + l2_h / 2),
          color=C["l2_ac"], lw=2.1, rad=0.0, ms=13.0, shrinkA=0, shrinkB=0).set_gid("bank-to-l2")
    ax.text((x1 + w1 + x2) / 2, l2_y + l2_h / 2 + 0.036,
            "检索" if zh else "Recall",
            ha="center", va="center", fontsize=7.6 if zh else 7.2, fontweight="bold", color=C["l2_ac"], zorder=7)

    # Join the output cards, including both the shaft and the arrowhead.
    arrow(ax, (x2 + 0.331, l1_y + 0.048 - 0.003),
          (x2 + 0.331, l2_y + 0.048 + 0.148 + 0.003),
          color=C["l1_ac"], lw=1.8, ms=11, zorder=8, shrinkA=0, shrinkB=0).set_gid("link-l1-l2")
    arrow(ax, (x2 + 0.331, l2_y + 0.048 - 0.003),
          (x2 + 0.331, l3_y + 0.048 + 0.148 + 0.003),
          color=C["l3_ac"], lw=1.8, ms=11, zorder=8, shrinkA=0, shrinkB=0).set_gid("link-l2-l3")

    # ── Isolation Barrier (legacy only; removed in clean version) ──────────────
    if legacy_icons:
        iso_x = 0.840
        ax.plot([iso_x, iso_x], [Y0 + 0.01, Y0 + H - 0.01], color=C["iso_ac"], lw=1.6, ls=(0, (5, 4)), alpha=0.80, zorder=3)
        card(ax, iso_x - 0.010, 0.055, 0.020, 0.165, fc=C["iso_bg"], ec=C["iso_bd"], lw=0.9, r=0.007, zorder=8)
        ax.text(iso_x, 0.1375, "测试隔离" if zh else "Isolation", ha="center", va="center",
                rotation=90, fontsize=7.5, fontweight="bold", color=C["iso_ac"], zorder=9)

    # ── COL 3: Isolated Test Evaluation ────────────────────────────────────────
    x3, w3 = (0.858, 0.132) if legacy_icons else (0.858, 0.132)
    card(ax, x3, Y0, w3, H, fc=C["ev_bg"], ec=C["ev_bd"], lw=1.45, r=0.018, zorder=1)
    badge_header(
        ax, x3 + 0.010, 0.916, "✓",
        "测试评测" if zh else "Test Eval",
        badge_fc=C["ev_ac"], title_tc="#065f46", badge_w=0.026, fs_title=10.0,
    )

    # Top card: Frozen A* (upgraded crowned robot mirroring cold-start A0!)
    card(ax, x3 + 0.010, 0.560, w3 - 0.020, 0.310, fc="white", ec="#a7f3d0", lw=1.1, r=0.014, shadow=True, zorder=3)
    if legacy_icons:
        place_icon(ax, "eval_board.png", x3 + w3 / 2, 0.772, zoom=0.095, zorder=6)
    else:
        place_icon(ax, "robot_crown.png", x3 + w3 / 2, 0.778, zoom=0.105, zorder=6)
    ax.text(x3 + w3 / 2, 0.654, "冻结 A*" if zh else r"Frozen $\mathbf{A^*}$",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#065f46", zorder=5)
    bw = (w3 - 0.036) / 3
    for bi, (bt, bfc, bec, btc) in enumerate([
        (r"$S^*$", C["l1_pill"], C["l1_bd"], C["l1_ac"]),
        (r"$\mathcal{B}^*,\rho^*$", C["l2_pill"], C["l2_bd"], C["l2_ac"]),
        (r"$\theta^*$", C["l3_pill"], C["l3_bd"], C["l3_ac"]),
    ]):
        pill(ax, x3 + 0.014 + bi * (bw + 0.004), 0.580, bw, 0.046, bt, fc=bfc, ec=bec, tc=btc, fs=7.7 if bi == 1 else 8.4, r=0.007)

    arrow(ax, (x3 + w3 / 2, 0.556), (x3 + w3 / 2, 0.506), color=C["ev_ac"], lw=1.7, ms=12)

    # Bottom card: 6 Benchmarks compact pill stack
    card(ax, x3 + 0.010, 0.068, w3 - 0.020, 0.434, fc="white", ec="#a7f3d0", lw=1.1, r=0.014, shadow=True, zorder=3)
    ax.text(x3 + w3 / 2, 0.468, "6 基准" if zh else "6 Benchmarks",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#065f46", zorder=5)

    bmks = [
        ("ALFWorld", "#eff6ff", "#bfdbfe", "#1d4ed8"),
        ("Spreadsheet", "#f0fdfa", "#99f6e4", "#0f766e"),
        ("OfficeQA", "#f5f3ff", "#ddd6fe", "#6d28d9"),
        ("DocVQA", "#fffbeb", "#fde68a", "#b45309"),
        ("LiveMath", "#fdf2f8", "#fbcfe8", "#be185d"),
        ("SearchQA", "#f0f9ff", "#bae6fd", "#0369a1"),
    ]
    for bi, (bname, bfc, bec, btc) in enumerate(bmks):
        by = 0.386 - bi * 0.059
        pill(ax, x3 + 0.018, by, w3 - 0.036, 0.046, bname, fc=bfc, ec=bec, tc=btc, fs=8.0, r=0.008)

    # Converging arrows L1 / L2 / L3 -> Test Eval (clean parallel straight horizontal arrows!)
    if legacy_icons:
        arrow(ax, (x2 + w2 + 0.002, 0.800), (x3 - 0.003, 0.785), color=C["l1_ac"], lw=1.8, rad=-0.04, ms=12)
        arrow(ax, (x2 + w2 + 0.002, 0.495), (x3 - 0.003, 0.740), color=C["l2_ac"], lw=1.8, rad=0.14, ms=12)
        arrow(ax, (x2 + w2 + 0.002, 0.255), (x3 - 0.003, 0.700), color=C["l3_ac"], lw=1.8, rad=0.14, ms=12)
    else:
        arrow(ax, (x2 + w2 + 0.003, l1_y + l1_h / 2), (x3 - 0.003, l1_y + l1_h / 2), color=C["l1_ac"], lw=2.1, rad=0.0, ms=13)
        arrow(ax, (x2 + w2 + 0.003, l2_y + l2_h / 2), (x3 - 0.003, l2_y + l2_h / 2), color=C["l2_ac"], lw=2.1, rad=0.0, ms=13)
        arrow(ax, (x2 + w2 + 0.003, l3_y + l3_h / 2), (x3 - 0.003, l3_y + l3_h / 2), color=C["l3_ac"], lw=2.1, rad=0.0, ms=13)

    save_fig(fig, stem or ("fig2_architecture_zh" if zh else "fig2_architecture"))


if __name__ == "__main__":
    render("en", "fig2_architecture")
