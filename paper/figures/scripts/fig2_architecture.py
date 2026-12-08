"""Generate ACL-grade vector architecture diagram (EN & ZH) for LayerEvo.

Pure Matplotlib vector primitives (1:1 aspect ratio, 14.4 x 6.2 in):
- Zero full-AI image generation; crisp vector icons, minimal text, generous whitespace.
- Supports both English (`fig2_architecture.{pdf,png,svg}`) and Chinese
  (`fig2_architecture_zh.{pdf,png,svg}`).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

from style import apply_acl_style

OUT_DIR = Path(__file__).resolve().parents[1] / "out"

FONT_CJK_REG = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FONT_CJK_BOLD = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")


def fp(size: float, bold: bool = False, zh: bool = False):
    if zh:
        p = FONT_CJK_BOLD.copy() if bold else FONT_CJK_REG.copy()
        p.set_size(size)
        return p
    return {"fontsize": size, "fontweight": "bold" if bold else "normal", "family": "DejaVu Sans"}


def txt(ax, x, y, s, *, size=9.5, bold=False, color="#0f172a", ha="center", va="center",
        zh=False, zorder=6, rotation=0, style="normal"):
    if zh:
        ax.text(x, y, s, fontproperties=fp(size, bold=bold, zh=True),
                color=color, ha=ha, va=va, zorder=zorder, rotation=rotation)
    else:
        ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal",
                fontstyle=style, family="DejaVu Sans",
                color=color, ha=ha, va=va, zorder=zorder, rotation=rotation)


def rbox(ax, x, y, w, h, *, fc="#ffffff", ec="#cbd5e1", lw=1.2, ls="-", r=0.14,
         zorder=2, shadow=False):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.035, y - 0.035), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor="#0f172a", edgecolor="none", alpha=0.055, zorder=zorder - 0.5,
        )
        ax.add_patch(sh)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, p1, p2, *, color="#475569", lw=1.6, ls="-", rad=0.0, zorder=5, ms=13):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=0.52,head_width=0.30",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, mutation_scale=ms, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


# ──────────────────────────────────────────────────────────────────────
# Pure-vector ACL icons (1:1 aspect ratio coordinate space)
# ──────────────────────────────────────────────────────────────────────

def icon_agent(ax, cx, cy, r=0.26, color="#334155"):
    # Head
    rbox(ax, cx - r, cy - r * 0.78, 2 * r, 1.56 * r, fc="#eff6ff", ec=color, lw=1.4, r=0.09, zorder=5)
    # Antenna
    ax.plot([cx, cx], [cy + r * 0.78, cy + r * 1.15], color=color, lw=1.4, zorder=5)
    ax.add_patch(Circle((cx, cy + r * 1.22), r * 0.14, fc="#2563eb", ec=color, lw=1.0, zorder=6))
    # Eyes
    ax.add_patch(Circle((cx - r * 0.38, cy + r * 0.06), r * 0.14, fc=color, zorder=6))
    ax.add_patch(Circle((cx + r * 0.38, cy + r * 0.06), r * 0.14, fc=color, zorder=6))
    # Smile / visor bar
    ax.plot([cx - r * 0.32, cx + r * 0.32], [cy - r * 0.34, cy - r * 0.34], color="#2563eb", lw=1.4, zorder=6)


def icon_rollout_tree(ax, x, y, w, h):
    """Fan-out N=8 trajectories: 4 green pass + 4 red fail."""
    sx, sy = x + 0.14, y + h * 0.50
    ex = x + w - 0.18
    ys = [y + h * (0.10 + i * 0.80 / 7.0) for i in range(8)]
    # Mix pass (top 4) and fail (bottom 4) cleanly
    outcomes = [False, False, False, False, True, True, True, True]
    for ty, ok in zip(ys, outcomes):
        col = "#16a34a" if ok else "#dc2626"
        mid_x = sx + (ex - sx) * 0.48
        # Smooth cubic-like polyline
        ax.plot([sx, mid_x, ex], [sy, sy * 0.35 + ty * 0.65, ty],
                color=col, lw=1.25, alpha=0.82, zorder=4)
        ax.add_patch(Circle((ex, ty), 0.055, fc="#dcfce7" if ok else "#fee2e2",
                            ec=col, lw=1.1, zorder=5))
    ax.add_patch(Circle((sx, sy), 0.085, fc="#1e293b", ec="#ffffff", lw=1.0, zorder=6))


def icon_badge_check(ax, cx, cy, r=0.14):
    ax.add_patch(Circle((cx, cy), r, fc="#dcfce7", ec="#16a34a", lw=1.3, zorder=5))
    ax.plot([cx - r * 0.45, cx - r * 0.08, cx + r * 0.48],
            [cy - r * 0.02, cy - r * 0.38, cy + r * 0.36],
            color="#15803d", lw=1.8, solid_capstyle="round", zorder=6)


def icon_badge_cross(ax, cx, cy, r=0.14):
    ax.add_patch(Circle((cx, cy), r, fc="#fee2e2", ec="#dc2626", lw=1.3, zorder=5))
    d = r * 0.38
    ax.plot([cx - d, cx + d], [cy - d, cy + d], color="#b91c1c", lw=1.8, solid_capstyle="round", zorder=6)
    ax.plot([cx - d, cx + d], [cy + d, cy - d], color="#b91c1c", lw=1.8, solid_capstyle="round", zorder=6)


def icon_badge_contrast(ax, cx, cy, r=0.14):
    ax.add_patch(Circle((cx, cy), r, fc="#dbeafe", ec="#2563eb", lw=1.3, zorder=5))
    # Bidirectional comparison arrows
    ax.plot([cx - r * 0.48, cx + r * 0.48], [cy + r * 0.22, cy + r * 0.22], color="#16a34a", lw=1.5, zorder=6)
    ax.plot([cx - r * 0.48, cx + r * 0.48], [cy - r * 0.22, cy - r * 0.22], color="#dc2626", lw=1.5, zorder=6)
    ax.add_patch(Circle((cx + r * 0.42, cy + r * 0.22), r * 0.14, fc="#16a34a", zorder=7))
    ax.add_patch(Circle((cx - r * 0.42, cy - r * 0.22), r * 0.14, fc="#dc2626", zorder=7))


def icon_database(ax, cx, cy, w=0.44, h=0.48, color="#0284c7", fc="#e0f2fe"):
    eh = h * 0.24
    # Body rectangle
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + eh / 2), w, h - eh,
                           fc=fc, ec="none", zorder=4))
    # Side borders
    ax.plot([cx - w / 2, cx - w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2], color=color, lw=1.4, zorder=5)
    ax.plot([cx + w / 2, cx + w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2], color=color, lw=1.4, zorder=5)
    # Bottom arc
    ax.add_patch(Arc((cx, cy - h / 2 + eh / 2), w, eh, angle=0, theta1=180, theta2=360,
                     color=color, lw=1.4, zorder=5))
    # Middle divider arc
    ax.add_patch(Arc((cx, cy), w, eh, angle=0, theta1=180, theta2=360,
                     color=color, lw=1.0, alpha=0.65, zorder=5))
    # Top ellipse
    ax.add_patch(Ellipse((cx, cy + h / 2 - eh / 2), w, eh, fc="#bae6fd", ec=color, lw=1.4, zorder=6))


def icon_magnifier(ax, cx, cy, r=0.11, color="#0369a1"):
    ax.add_patch(Circle((cx - r * 0.22, cy + r * 0.22), r, fc="#ffffff", ec=color, lw=1.6, zorder=6))
    ax.plot([cx + r * 0.45, cx + r * 1.15], [cy - r * 0.45, cy - r * 1.15],
            color=color, lw=2.0, solid_capstyle="round", zorder=6)


def icon_document(ax, cx, cy, w=0.44, h=0.54, color="#2563eb", fc="#eff6ff"):
    fold = 0.13
    x0, y0 = cx - w / 2, cy - h / 2
    pts = [
        (x0, y0), (x0 + w, y0), (x0 + w, y0 + h - fold),
        (x0 + w - fold, y0 + h), (x0, y0 + h),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=color, lw=1.4, zorder=5))
    # Fold triangle
    ax.add_patch(Polygon(
        [(x0 + w - fold, y0 + h), (x0 + w - fold, y0 + h - fold), (x0 + w, y0 + h - fold)],
        closed=True, fc="#bfdbfe", ec=color, lw=1.1, zorder=6,
    ))
    # 3 text lines
    for dy, lw_ratio in [(0.10, 0.52), (-0.02, 0.64), (-0.14, 0.44)]:
        ax.plot([x0 + 0.08, x0 + 0.08 + w * lw_ratio], [cy + dy, cy + dy],
                color=color, lw=1.3, alpha=0.8, solid_capstyle="round", zorder=6)


def icon_funnel(ax, cx, cy, w=0.34, h=0.32, color="#2563eb", fc="#dbeafe"):
    pts = [
        (cx - w / 2, cy + h / 2),
        (cx + w / 2, cy + h / 2),
        (cx + w * 0.16, cy - h * 0.05),
        (cx + w * 0.16, cy - h / 2),
        (cx - w * 0.16, cy - h / 2),
        (cx - w * 0.16, cy - h * 0.05),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=color, lw=1.3, zorder=5))


def icon_refresh(ax, cx, cy, r=0.14, color="#0d9488"):
    ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, angle=0, theta1=25, theta2=165, color=color, lw=1.7, zorder=6))
    ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, angle=0, theta1=205, theta2=345, color=color, lw=1.7, zorder=6))
    # Arrowheads
    ax.add_patch(Polygon([(cx - r * 1.15, cy + r * 0.25), (cx - r * 0.72, cy + r * 0.45),
                          (cx - r * 0.85, cy - r * 0.02)], closed=True, fc=color, ec="none", zorder=6))
    ax.add_patch(Polygon([(cx + r * 1.15, cy - r * 0.25), (cx + r * 0.72, cy - r * 0.45),
                          (cx + r * 0.85, cy + r * 0.02)], closed=True, fc=color, ec="none", zorder=6))


def icon_snowflake(ax, cx, cy, r=0.14, color="#0284c7"):
    for deg in (0, 60, 120):
        rad = math.radians(deg)
        dx, dy = r * math.cos(rad), r * math.sin(rad)
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=1.45, solid_capstyle="round", zorder=6)
    ax.add_patch(Circle((cx, cy), r * 0.22, fc="#e0f2fe", ec=color, lw=1.0, zorder=7))


def icon_reward_curve(ax, x, y, w, h, color="#7c3aed"):
    # Mini axes
    ax.plot([x, x, x + w], [y + h, y, y], color="#64748b", lw=1.1, zorder=5)
    xs = [x + w * t for t in (0.06, 0.22, 0.38, 0.56, 0.74, 0.94)]
    ys = [y + h * v for v in (0.18, 0.30, 0.48, 0.62, 0.80, 0.92)]
    ax.fill_between(xs, [y] * len(xs), ys, color="#ddd6fe", alpha=0.65, zorder=4)
    ax.plot(xs, ys, color=color, lw=1.9, zorder=6)
    ax.scatter([xs[-1]], [ys[-1]], s=20, color="#16a34a", edgecolor="#ffffff", linewidth=0.7, zorder=7)


def icon_neural_net(ax, cx, cy, w=0.52, h=0.46, color="#7c3aed"):
    layers = [
        [(cx - w * 0.42, cy + dy) for dy in (-h * 0.34, 0.0, h * 0.34)],
        [(cx, cy + dy) for dy in (-h * 0.24, h * 0.24)],
        [(cx + w * 0.42, cy + dy) for dy in (-h * 0.34, 0.0, h * 0.34)],
    ]
    for l1, l2 in zip(layers, layers[1:]):
        for p1 in l1:
            for p2 in l2:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=0.85, alpha=0.55, zorder=4)
    for layer in layers:
        for px, py in layer:
            ax.add_patch(Circle((px, py), 0.052, fc="#ede9fe", ec=color, lw=1.1, zorder=6))


def icon_memory_cards(ax, cx, cy, w=0.46, h=0.46, color="#0d9488"):
    rbox(ax, cx - w / 2 + 0.06, cy - h / 2 + 0.06, w - 0.06, h - 0.08, fc="#ccfbf1", ec=color, lw=1.1, r=0.06, zorder=4)
    rbox(ax, cx - w / 2, cy - h / 2, w - 0.06, h - 0.08, fc="#f0fdfa", ec=color, lw=1.4, r=0.06, zorder=5)
    # Green check line & red cross line inside card
    ax.add_patch(Circle((cx - w * 0.22, cy + h * 0.12), 0.045, fc="#16a34a", zorder=6))
    ax.plot([cx - w * 0.10, cx + w * 0.24], [cy + h * 0.12, cy + h * 0.12], color=color, lw=1.3, zorder=6)
    ax.add_patch(Circle((cx - w * 0.22, cy - h * 0.12), 0.045, fc="#dc2626", zorder=6))
    ax.plot([cx - w * 0.10, cx + w * 0.20], [cy - h * 0.12, cy - h * 0.12], color=color, lw=1.3, zorder=6)


def icon_bench(ax, kind: str, cx: float, cy: float):
    """Tiny clean vector glyph for each of the 6 benchmarks."""
    if kind == "home":
        ax.add_patch(Polygon([(cx - 0.11, cy), (cx, cy + 0.11), (cx + 0.11, cy)],
                             closed=True, fc="#fed7aa", ec="#c2410c", lw=1.0, zorder=6))
        ax.add_patch(Rectangle((cx - 0.08, cy - 0.09), 0.16, 0.09, fc="#fff7ed", ec="#c2410c", lw=1.0, zorder=6))
    elif kind == "sheet":
        ax.add_patch(Rectangle((cx - 0.10, cy - 0.08), 0.20, 0.16, fc="#dcfce7", ec="#15803d", lw=1.0, zorder=6))
        ax.plot([cx - 0.10, cx + 0.10], [cy + 0.01, cy + 0.01], color="#15803d", lw=0.8, zorder=7)
        ax.plot([cx - 0.02, cx - 0.02], [cy - 0.08, cy + 0.08], color="#15803d", lw=0.8, zorder=7)
    elif kind == "chart":
        for dx, bh, col in [(-0.07, 0.08, "#93c5fd"), (0.0, 0.13, "#3b82f6"), (0.07, 0.17, "#1d4ed8")]:
            ax.add_patch(Rectangle((cx + dx - 0.025, cy - 0.085), 0.05, bh, fc=col, ec="none", zorder=6))
    elif kind == "doc":
        ax.add_patch(Rectangle((cx - 0.08, cy - 0.10), 0.16, 0.20, fc="#e0e7ff", ec="#4338ca", lw=1.0, zorder=6))
        ax.plot([cx - 0.05, cx + 0.05], [cy + 0.03, cy + 0.03], color="#4338ca", lw=0.9, zorder=7)
        ax.plot([cx - 0.05, cx + 0.03], [cy - 0.03, cy - 0.03], color="#4338ca", lw=0.9, zorder=7)
    elif kind == "math":
        txt(ax, cx, cy, r"$\pi$", size=11.5, bold=True, color="#7c3aed", zorder=7)
    elif kind == "search":
        icon_magnifier(ax, cx, cy, r=0.068, color="#0284c7")


# ──────────────────────────────────────────────────────────────────────
# Language dictionaries (concise, ACL-ready, zero fluff)
# ──────────────────────────────────────────────────────────────────────

LABELS = {
    "en": {
        "c0_hdr": "0. Cold-Start & Rollouts",
        "init_title": "Init Agent $A_0$",
        "init_sub": r"$S_0=\emptyset,\; M_0=\emptyset$",
        "init_model": r"Qwen3.5-4B ($\theta_0$)",
        "split_hdr": "Split (No Val)",
        "split_evo": r"$\mathcal{D}_{\mathrm{evo}}$",
        "split_test": r"$\mathcal{D}_{\mathrm{test}}$",
        "rollout_hdr": r"Online Rollouts ($\mathcal{D}_{\mathrm{evo}}$)",
        "rollout_n": r"$N = 8$ / task",
        "pass_lbl": "Pass (r=1)",
        "fail_lbl": "Fail (r=0)",

        "c1_hdr": r"1. Shared Case Bank ($\mathcal{D}_{\mathrm{mem}}$)",
        "refl_hdr": "3-Way Reflection",
        "r_pass": "Pass-Only",
        "r_pass_s": "Reusable procedure",
        "r_fail": "Fail-Only",
        "r_fail_s": "Errors & causes",
        "r_both": "Pass + Fail",
        "r_both_s": "Contrastive diff",
        "kb_hdr": "Case Schema",
        "schema": [
            ("task_id", "primary key"),
            ("applicability", "scope"),
            ("procedure", "verified steps"),
            ("pitfalls", "error causes"),
            ("comparisons", "pass vs. fail"),
        ],
        "idx_lbl": r"Dense + BM25 Index ($\mathcal{D}_{\mathrm{evo}}$ only)",

        "l1_hdr": r"L1 · Static Skill ($S$) — Distilled from $\mathcal{D}_{\mathrm{mem}}$",
        "l1_agg": "Summarize\n& Distill",
        "l1_note": "Long ctx → summarize",
        "l1_out": "Static Skill",
        "l1_distill": "distill",
        "l1_traces": "traces",

        "l2_hdr": r"L2 · Dynamic Memory ($M$) — Case Retrieval",
        "l2_hyb": "Dense + BM25",
        "l2_rrf": "RRF",
        "l2_inj": "1✓ + 1✗",
        "l2_dyn": "Per-Turn\nRe-Retrieve",
        "l2_gate": r"Gate ($\cos \geq \tau$)",
        "l2_out": "Dynamic Mem.",
        "l2_ret": "retrieve",

        "l3_hdr": r"L3 · Multi-Round RL ($\theta \to \theta^*$)",
        "l3_freeze": r"Freeze $(S^*, M^*)$",
        "l3_grpo": "Multi-Round GRPO",
        "l3_dense": "Denser rewards",
        "l3_out": "4B Weights",
        "l3_arrow_lbl": r"freeze $(S^*, M^*)$",

        "iso_lbl": r"$\mathcal{D}_{\mathrm{test}}$ ISOLATED",
        "c3_hdr": "Test Evaluation",
        "frozen_hdr": r"Frozen $A^* = (S^*, M^*, \theta^*)$",
        "test_hdr": r"6 Benchmarks ($\mathcal{D}_{\mathrm{test}}$)",
        "one_shot": "One-shot final eval",
    },
    "zh": {
        "c0_hdr": "0. 冷启动与在线采样",
        "init_title": "初始智能体 A0",
        "init_sub": r"$S_0=\emptyset,\; M_0=\emptyset$",
        "init_model": "Qwen3.5-4B (θ0)",
        "split_hdr": "划分（无验证集）",
        "split_evo": "演化集",
        "split_test": "测试集",
        "rollout_hdr": "演化集在线轨迹采样",
        "rollout_n": "N = 8 次 / 题",
        "pass_lbl": "成功 (r=1)",
        "fail_lbl": "失败 (r=0)",

        "c1_hdr": "1. 共享经验库 D_mem",
        "refl_hdr": "三路轨迹反思",
        "r_pass": "仅成功",
        "r_pass_s": "提炼复用流程",
        "r_fail": "仅失败",
        "r_fail_s": "记录错误原因",
        "r_both": "正负并存",
        "r_both_s": "对比归因",
        "kb_hdr": "结构化 Schema",
        "schema": [
            ("task_id", "主键去重"),
            ("applicability", "适用场景"),
            ("procedure", "成功流程"),
            ("pitfalls", "错误原因"),
            ("comparisons", "对比结论"),
        ],
        "idx_lbl": "Dense + BM25 索引（仅演化集）",

        "l1_hdr": "L1 · 静态技能 (S) — 从 D_mem 提炼",
        "l1_agg": "摘要总结\n与技能提炼",
        "l1_note": "过长上下文触发摘要",
        "l1_out": "静态技能",
        "l1_distill": "提炼",
        "l1_traces": "轨迹回写",

        "l2_hdr": "L2 · 动态记忆 (M) — 情景记忆检索",
        "l2_hyb": "Dense + BM25",
        "l2_rrf": "RRF",
        "l2_inj": "1✓ + 1✗",
        "l2_dyn": "逐轮动态\n原地重检",
        "l2_gate": "门控 (cos≥τ)",
        "l2_out": "动态记忆",
        "l2_ret": "检索",

        "l3_hdr": "L3 · 多轮 RL (θ → θ*)",
        "l3_freeze": "冻结 (S*, M*)",
        "l3_grpo": "多轮 GRPO 训练",
        "l3_dense": "奖励更稠密",
        "l3_out": "4B 权重",
        "l3_arrow_lbl": "冻结 (S*, M*)",

        "iso_lbl": "测试集严格隔离",
        "c3_hdr": "测试集评测",
        "frozen_hdr": "冻结进化体 A*=(S*,M*,θ*)",
        "test_hdr": "6 基准测试集 D_test",
        "one_shot": "一次性最终评测",
    },
}


def build_figure(lang: str = "en") -> None:
    zh = (lang == "zh")
    L = LABELS[lang]
    apply_acl_style()

    W, H = 14.4, 6.15
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_facecolor("#ffffff")

    # Outer layout coordinates (clean 4-column balanced rhythm)
    col_y, col_h = 0.22, 5.72

    # ══════════════════════════════════════════════════════════════════
    # COL 0: Cold-Start & Rollouts
    # ══════════════════════════════════════════════════════════════════
    c0x, c0w = 0.22, 2.52
    rbox(ax, c0x, col_y, c0w, col_h, fc="#f8fafc", ec="#94a3b8", lw=1.4, r=0.16, zorder=1)
    rbox(ax, c0x + 0.12, col_y + col_h - 0.50, c0w - 0.24, 0.38, fc="#334155", ec="none", r=0.10, zorder=3)
    txt(ax, c0x + c0w / 2, col_y + col_h - 0.31, L["c0_hdr"], size=9.6, bold=True, color="#ffffff", zh=zh)

    # Card A: Init Agent A0 (with robot icon)
    ax_y, ax_h = 4.02, 1.24
    rbox(ax, c0x + 0.14, ax_y, c0w - 0.28, ax_h, fc="#ffffff", ec="#cbd5e1", lw=1.1, r=0.12, shadow=True)
    icon_agent(ax, c0x + 0.56, ax_y + 0.60, r=0.22)
    txt(ax, c0x + 1.58, ax_y + 0.94, L["init_title"], size=9.3, bold=True, color="#0f172a", zh=zh)
    txt(ax, c0x + 1.58, ax_y + 0.58, L["init_sub"], size=9.2, color="#1d4ed8", zh=False)
    txt(ax, c0x + 1.58, ax_y + 0.25, L["init_model"], size=8.4, color="#475569", zh=zh)

    # Card B: Dataset Split visual bar
    bx_y, bx_h = 2.86, 0.92
    rbox(ax, c0x + 0.14, bx_y, c0w - 0.28, bx_h, fc="#ffffff", ec="#cbd5e1", lw=1.1, r=0.12, shadow=True)
    txt(ax, c0x + c0w / 2, bx_y + 0.69, L["split_hdr"], size=8.8, bold=True, color="#0f172a", zh=zh)
    bar_x, bar_y, bar_w, bar_h = c0x + 0.28, bx_y + 0.18, c0w - 0.56, 0.34
    rbox(ax, bar_x, bar_y, bar_w * 0.46, bar_h, fc="#dbeafe", ec="#2563eb", lw=1.1, r=0.07, zorder=4)
    rbox(ax, bar_x + bar_w * 0.50, bar_y, bar_w * 0.50, bar_h, fc="#d1fae5", ec="#059669", lw=1.1, r=0.07, zorder=4)
    txt(ax, bar_x + bar_w * 0.23, bar_y + bar_h / 2, L["split_evo"], size=8.3, bold=True, color="#1e40af", zh=zh)
    txt(ax, bar_x + bar_w * 0.75, bar_y + bar_h / 2, L["split_test"], size=8.3, bold=True, color="#065f46", zh=zh)

    arrow(ax, (c0x + c0w / 2, ax_y), (c0x + c0w / 2, bx_y + bx_h + 0.02), color="#475569", lw=1.4, ms=11)

    # Card C: Online Rollouts N=8 with fan-out tree graphic
    rx_y, rx_h = 0.42, 2.20
    rbox(ax, c0x + 0.14, rx_y, c0w - 0.28, rx_h, fc="#ffffff", ec="#cbd5e1", lw=1.1, r=0.12, shadow=True)
    txt(ax, c0x + c0w / 2, rx_y + 1.96, L["rollout_hdr"], size=8.9, bold=True, color="#0f172a", zh=zh)
    rbox(ax, c0x + 0.62, rx_y + 1.54, c0w - 1.24, 0.28, fc="#eff6ff", ec="#93c5fd", lw=0.9, r=0.08, zorder=4)
    txt(ax, c0x + c0w / 2, rx_y + 1.68, L["rollout_n"], size=8.2, bold=True, color="#1d4ed8", zh=zh)

    icon_rollout_tree(ax, c0x + 0.30, rx_y + 0.52, c0w - 0.60, 0.94)

    # Pass / Fail mini legend pills
    rbox(ax, c0x + 0.24, rx_y + 0.12, 0.98, 0.30, fc="#ecfdf5", ec="#86efac", lw=1.0, r=0.08, zorder=4)
    txt(ax, c0x + 0.73, rx_y + 0.27, L["pass_lbl"], size=7.8, bold=True, color="#15803d", zh=zh)
    rbox(ax, c0x + 1.30, rx_y + 0.12, 0.98, 0.30, fc="#fef2f2", ec="#fca5a5", lw=1.0, r=0.08, zorder=4)
    txt(ax, c0x + 1.79, rx_y + 0.27, L["fail_lbl"], size=7.8, bold=True, color="#b91c1c", zh=zh)

    arrow(ax, (c0x + c0w / 2, bx_y), (c0x + c0w / 2, rx_y + rx_h + 0.02), color="#475569", lw=1.4, ms=11)

    # ══════════════════════════════════════════════════════════════════
    # COL 1: Shared Case Bank (D_mem)
    # ══════════════════════════════════════════════════════════════════
    c1x, c1w = 3.04, 2.74
    rbox(ax, c1x, col_y, c1w, col_h, fc="#f0f9ff", ec="#0284c7", lw=1.6, r=0.16, zorder=1)
    rbox(ax, c1x + 0.12, col_y + col_h - 0.50, c1w - 0.24, 0.38, fc="#0369a1", ec="none", r=0.10, zorder=3)
    txt(ax, c1x + c1w / 2, col_y + col_h - 0.31, L["c1_hdr"], size=9.6, bold=True, color="#ffffff", zh=zh)

    # Top card: 3-Way Reflection (compact icon rows)
    rf_y, rf_h = 3.30, 1.96
    rbox(ax, c1x + 0.14, rf_y, c1w - 0.28, rf_h, fc="#ffffff", ec="#7dd3fc", lw=1.1, r=0.12, shadow=True)
    txt(ax, c1x + c1w / 2, rf_y + 1.74, L["refl_hdr"], size=9.2, bold=True, color="#0369a1", zh=zh)

    rows_refl = [
        (rf_y + 1.16, "#ecfdf5", "#86efac", "#15803d", L["r_pass"], L["r_pass_s"], icon_badge_check),
        (rf_y + 0.64, "#fef2f2", "#fca5a5", "#b91c1c", L["r_fail"], L["r_fail_s"], icon_badge_cross),
        (rf_y + 0.12, "#eff6ff", "#93c5fd", "#1d4ed8", L["r_both"], L["r_both_s"], icon_badge_contrast),
    ]
    for ry, fc_r, ec_r, tc_r, title_r, sub_r, icon_fn in rows_refl:
        rbox(ax, c1x + 0.24, ry, c1w - 0.48, 0.44, fc=fc_r, ec=ec_r, lw=1.0, r=0.09, zorder=4)
        icon_fn(ax, c1x + 0.48, ry + 0.22, r=0.13)
        txt(ax, c1x + 0.72, ry + 0.29, title_r, size=8.4, bold=True, color=tc_r, ha="left", zh=zh)
        txt(ax, c1x + 0.72, ry + 0.11, sub_r, size=7.6, color="#334155", ha="left", zh=zh)

    # Bottom card: Database icon + Case Schema + Retrieval Index
    kb_y, kb_h = 0.42, 2.60
    rbox(ax, c1x + 0.14, kb_y, c1w - 0.28, kb_h, fc="#ffffff", ec="#7dd3fc", lw=1.1, r=0.12, shadow=True)
    icon_database(ax, c1x + 0.56, kb_y + 2.22, w=0.38, h=0.40)
    txt(ax, c1x + 1.56, kb_y + 2.26, L["kb_hdr"], size=9.2, bold=True, color="#0369a1", zh=zh)

    # Compact schema box
    sc_x, sc_y, sc_w, sc_h = c1x + 0.24, kb_y + 0.66, c1w - 0.48, 1.28
    rbox(ax, sc_x, sc_y, sc_w, sc_h, fc="#f8fafc", ec="#cbd5e1", lw=0.95, r=0.08, zorder=4)
    for idx, (k, v) in enumerate(L["schema"]):
        sy = sc_y + sc_h - 0.16 - idx * 0.235
        if idx > 0:
            ax.plot([sc_x + 0.08, sc_x + sc_w - 0.08], [sy + 0.115, sy + 0.115],
                    color="#e2e8f0", lw=0.6, zorder=4.5)
        txt(ax, sc_x + 0.10, sy, k, size=7.7, bold=True, color="#0369a1", ha="left", zh=False)
        txt(ax, sc_x + sc_w - 0.10, sy, v, size=7.5, color="#475569", ha="right", zh=zh)

    # Index badge with magnifier icon
    rbox(ax, c1x + 0.24, kb_y + 0.14, c1w - 0.48, 0.40, fc="#e0f2fe", ec="#38bdf8", lw=1.0, r=0.09, zorder=4)
    icon_magnifier(ax, c1x + 0.40, kb_y + 0.34, r=0.065, color="#0369a1")
    txt(ax, c1x + 1.54, kb_y + 0.34, L["idx_lbl"], size=7.3, bold=True, color="#0c4a6e", zh=zh)

    # Arrows: Col 0 -> Col 1, Reflection -> KB
    arrow(ax, (c0x + c0w - 0.08, rx_y + 1.00), (c1x + 0.12, rf_y + 1.00), color="#0284c7", lw=1.7, rad=-0.08)
    arrow(ax, (c1x + c1w / 2, rf_y), (c1x + c1w / 2, kb_y + kb_h + 0.02), color="#0284c7", lw=1.5, ms=12)

    # ══════════════════════════════════════════════════════════════════
    # COL 2: 3-Layer Progressive Self-Evolution (L1 / L2 / L3)
    # ══════════════════════════════════════════════════════════════════
    c2x, c2w = 6.26, 5.20
    row_h = 1.78
    l1_y, l2_y, l3_y = 4.16, 2.19, 0.22

    # ── L1 · Static Skill (S) ──
    rbox(ax, c2x, l1_y, c2w, row_h, fc="#eff6ff", ec="#60a5fa", lw=1.5, r=0.15, zorder=1)
    rbox(ax, c2x + 0.12, l1_y + row_h - 0.42, c2w - 0.24, 0.32, fc="#2563eb", ec="none", r=0.09, zorder=3)
    txt(ax, c2x + 0.26, l1_y + row_h - 0.26, L["l1_hdr"], size=9.1, bold=True, color="#ffffff", ha="left", zh=zh)

    # Inner visual pipeline: mini cards -> funnel -> Document S*
    rbox(ax, c2x + 0.16, l1_y + 0.14, 3.10, 1.12, fc="#ffffff", ec="#bfdbfe", lw=1.0, r=0.10, shadow=True)
    # Mini stacked case cards on left
    for dy, dc in [(0.08, "#dbeafe"), (0.04, "#bfdbfe"), (0.0, "#eff6ff")]:
        rbox(ax, c2x + 0.32 + dy, l1_y + 0.44 + dy, 0.54, 0.52, fc=dc, ec="#3b82f6", lw=0.9, r=0.05, zorder=4)
    txt(ax, c2x + 0.59, l1_y + 0.70, r"$\mathcal{D}_{\mathrm{mem}}$", size=7.9, bold=True, color="#1d4ed8", zorder=6)
    arrow(ax, (c2x + 1.00, l1_y + 0.72), (c2x + 1.34, l1_y + 0.72), color="#2563eb", lw=1.4, ms=10)
    icon_funnel(ax, c2x + 1.58, l1_y + 0.74, w=0.34, h=0.34, color="#2563eb", fc="#dbeafe")
    txt(ax, c2x + 2.44, l1_y + 0.84, L["l1_agg"], size=8.4, bold=True, color="#1e3a8a", zh=zh)
    rbox(ax, c2x + 1.40, l1_y + 0.22, 1.74, 0.26, fc="#eff6ff", ec="#93c5fd", lw=0.8, r=0.06, zorder=4)
    txt(ax, c2x + 2.27, l1_y + 0.35, L["l1_note"], size=7.3, color="#1d4ed8", zh=zh)

    # Output box S* with document icon
    o_x, o_w = c2x + 3.50, 1.54
    rbox(ax, o_x, l1_y + 0.14, o_w, 1.12, fc="#dbeafe", ec="#2563eb", lw=1.4, r=0.11, zorder=4)
    icon_document(ax, o_x + 0.35, l1_y + 0.72, w=0.36, h=0.46, color="#1d4ed8")
    txt(ax, o_x + 1.04, l1_y + 0.90, L["l1_out"], size=7.8, bold=True, color="#1e3a8a", zh=zh)
    txt(ax, o_x + 1.04, l1_y + 0.46, r"$S^*$", size=14.5, bold=True, color="#1d4ed8", zh=False)
    arrow(ax, (c2x + 3.28, l1_y + 0.70), (o_x - 0.02, l1_y + 0.70), color="#2563eb", lw=1.5, ms=11)

    # ── L2 · Dynamic Memory (M) ──
    rbox(ax, c2x, l2_y, c2w, row_h, fc="#f0fdfa", ec="#2dd4bf", lw=1.5, r=0.15, zorder=1)
    rbox(ax, c2x + 0.12, l2_y + row_h - 0.42, c2w - 0.24, 0.32, fc="#0f766e", ec="none", r=0.09, zorder=3)
    txt(ax, c2x + 0.26, l2_y + row_h - 0.26, L["l2_hdr"], size=9.1, bold=True, color="#ffffff", ha="left", zh=zh)

    # Inner visual pipeline: Hybrid RRF (1✓+1✗) + Dynamic Per-Turn Refresh + Gate
    rbox(ax, c2x + 0.16, l2_y + 0.14, 3.10, 1.12, fc="#ffffff", ec="#99f6e4", lw=1.0, r=0.10, shadow=True)
    # Left half: Dense+BM25 -> RRF -> 1✓+1✗
    rbox(ax, c2x + 0.26, l2_y + 0.80, 1.34, 0.34, fc="#f0fdfa", ec="#5eead4", lw=0.9, r=0.07, zorder=4)
    txt(ax, c2x + 0.93, l2_y + 0.97, L["l2_hyb"], size=7.7, bold=True, color="#0f766e", zh=False)
    # RRF pill + 1✓+1✗
    rbox(ax, c2x + 0.26, l2_y + 0.26, 0.54, 0.34, fc="#ccfbf1", ec="#0d9488", lw=1.0, r=0.07, zorder=4)
    txt(ax, c2x + 0.53, l2_y + 0.43, L["l2_rrf"], size=7.7, bold=True, color="#115e59", zh=False)
    rbox(ax, c2x + 0.94, l2_y + 0.26, 0.66, 0.34, fc="#ecfdf5", ec="#16a34a", lw=0.9, r=0.07, zorder=4)
    txt(ax, c2x + 1.27, l2_y + 0.43, L["l2_inj"], size=7.9, bold=True, color="#15803d", zh=False)
    arrow(ax, (c2x + 0.53, l2_y + 0.79), (c2x + 0.53, l2_y + 0.62), color="#0d9488", lw=1.2, ms=8.5)
    arrow(ax, (c2x + 0.81, l2_y + 0.43), (c2x + 0.93, l2_y + 0.43), color="#0d9488", lw=1.2, ms=8.5)

    # Vertical soft divider
    ax.plot([c2x + 1.72, c2x + 1.72], [l2_y + 0.24, l2_y + 1.16], color="#cbd5e1", lw=0.9, ls=":", zorder=4)

    # Right half: Per-Turn refresh icon + Gate pill
    icon_refresh(ax, c2x + 2.00, l2_y + 0.88, r=0.135, color="#0d9488")
    txt(ax, c2x + 2.66, l2_y + 0.88, L["l2_dyn"], size=7.7, bold=True, color="#115e59", zh=zh)
    rbox(ax, c2x + 1.84, l2_y + 0.24, 1.32, 0.34, fc="#fefce8", ec="#eab308", lw=0.95, r=0.07, zorder=4)
    txt(ax, c2x + 2.50, l2_y + 0.41, L["l2_gate"], size=7.6, bold=True, color="#854d0e", zh=zh)

    # Output box M* with memory cards icon
    rbox(ax, o_x, l2_y + 0.14, o_w, 1.12, fc="#ccfbf1", ec="#0f766e", lw=1.4, r=0.11, zorder=4)
    icon_memory_cards(ax, o_x + 0.35, l2_y + 0.72, w=0.38, h=0.42, color="#0f766e")
    txt(ax, o_x + 1.04, l2_y + 0.90, L["l2_out"], size=7.6, bold=True, color="#115e59", zh=zh)
    txt(ax, o_x + 1.04, l2_y + 0.46, r"$M^*$", size=14.5, bold=True, color="#0f766e", zh=False)
    arrow(ax, (c2x + 3.28, l2_y + 0.70), (o_x - 0.02, l2_y + 0.70), color="#0f766e", lw=1.5, ms=11)

    # ── L3 · Multi-Round RL (θ -> θ*) ──
    rbox(ax, c2x, l3_y, c2w, row_h, fc="#f5f3ff", ec="#a78bfa", lw=1.5, r=0.15, zorder=1)
    rbox(ax, c2x + 0.12, l3_y + row_h - 0.42, c2w - 0.24, 0.32, fc="#7c3aed", ec="none", r=0.09, zorder=3)
    txt(ax, c2x + 0.26, l3_y + row_h - 0.26, L["l3_hdr"], size=9.1, bold=True, color="#ffffff", ha="left", zh=zh)

    # Inner visual pipeline: Snowflake Freeze (S*,M*) + Reward Curve
    rbox(ax, c2x + 0.16, l3_y + 0.14, 3.10, 1.12, fc="#ffffff", ec="#ddd6fe", lw=1.0, r=0.10, shadow=True)
    # Freeze badge
    rbox(ax, c2x + 0.26, l3_y + 0.56, 1.42, 0.52, fc="#f0f9ff", ec="#38bdf8", lw=1.0, r=0.08, zorder=4)
    icon_snowflake(ax, c2x + 0.46, l3_y + 0.82, r=0.105, color="#0284c7")
    txt(ax, c2x + 1.10, l3_y + 0.82, L["l3_freeze"], size=7.8, bold=True, color="#0369a1", zh=zh)
    txt(ax, c2x + 0.97, l3_y + 0.32, L["l3_grpo"], size=7.9, bold=True, color="#5b21b6", zh=zh)

    # Mini GRPO reward rising curve on right half
    icon_reward_curve(ax, c2x + 1.90, l3_y + 0.46, 1.18, 0.64, color="#7c3aed")
    txt(ax, c2x + 2.49, l3_y + 0.28, L["l3_dense"], size=7.4, color="#5b21b6", zh=zh)

    # Output box θ* with neural net icon
    rbox(ax, o_x, l3_y + 0.14, o_w, 1.12, fc="#ede9fe", ec="#7c3aed", lw=1.4, r=0.11, zorder=4)
    icon_neural_net(ax, o_x + 0.35, l3_y + 0.72, w=0.42, h=0.40, color="#6d28d9")
    txt(ax, o_x + 1.04, l3_y + 0.90, L["l3_out"], size=7.8, bold=True, color="#4c1d95", zh=zh)
    txt(ax, o_x + 1.04, l3_y + 0.46, r"$\theta^*$", size=14.5, bold=True, color="#6d28d9", zh=False)
    arrow(ax, (c2x + 3.28, l3_y + 0.70), (o_x - 0.02, l3_y + 0.70), color="#7c3aed", lw=1.5, ms=11)

    # Cross-column arrows: D_mem <-> L1, D_mem -> L2, S*/M* -> L3
    arrow(ax, (c1x + c1w, 4.98), (c2x, 4.98), color="#2563eb", lw=1.7)
    txt(ax, (c1x + c1w + c2x) / 2, 5.14, L["l1_distill"], size=7.8, bold=True, color="#1d4ed8", zh=zh)

    arrow(ax, (c2x, 4.64), (c1x + c1w, 4.64), color="#0284c7", lw=1.35, ls="--", ms=11)
    txt(ax, (c1x + c1w + c2x) / 2, 4.48, L["l1_traces"], size=7.4, color="#0369a1", zh=zh, style="italic")

    arrow(ax, (c1x + c1w, 2.90), (c2x, 2.90), color="#0f766e", lw=1.7)
    txt(ax, (c1x + c1w + c2x) / 2, 3.06, L["l2_ret"], size=7.8, bold=True, color="#0f766e", zh=zh)

    # Vertical staging arrows between L1 -> L2 -> L3
    arrow(ax, (o_x + o_w / 2, l1_y + 0.14), (o_x + o_w / 2, l2_y + 1.26), color="#2563eb", lw=1.25, ls=":", ms=10)
    arrow(ax, (o_x + o_w / 2, l2_y + 0.14), (o_x + o_w / 2, l3_y + 1.26), color="#7c3aed", lw=1.6, ms=12)
    txt(ax, o_x + o_w / 2 - 0.62, 2.06, L["l3_arrow_lbl"], size=7.6, bold=True, color="#6d28d9", zh=zh)

    # ══════════════════════════════════════════════════════════════════
    # ISOLATION WALL (Red Dashed Line)
    # ══════════════════════════════════════════════════════════════════
    iso_x = 11.72
    ax.plot([iso_x, iso_x], [col_y + 0.08, col_y + col_h - 0.08],
            color="#dc2626", lw=1.7, ls=(0, (5, 4)), zorder=3)
    rbox(ax, iso_x - 0.14, 0.34, 0.28, 1.38, fc="#fef2f2", ec="#fca5a5", lw=0.9, r=0.06, zorder=6)
    txt(ax, iso_x, 1.03, L["iso_lbl"], size=7.3, bold=True, color="#b91c1c", rotation=90, zh=zh, zorder=7)

    # ══════════════════════════════════════════════════════════════════
    # COL 3: Test Evaluation (6 Benchmarks)
    # ══════════════════════════════════════════════════════════════════
    c3x, c3w = 11.98, 2.22
    rbox(ax, c3x, col_y, c3w, col_h, fc="#ecfdf5", ec="#10b981", lw=1.5, r=0.16, zorder=1)
    rbox(ax, c3x + 0.12, col_y + col_h - 0.50, c3w - 0.24, 0.38, fc="#047857", ec="none", r=0.10, zorder=3)
    txt(ax, c3x + c3w / 2, col_y + col_h - 0.31, L["c3_hdr"], size=9.6, bold=True, color="#ffffff", zh=zh)

    # Frozen Agent A* card
    fa_y, fa_h = 3.92, 1.34
    rbox(ax, c3x + 0.12, fa_y, c3w - 0.24, fa_h, fc="#ffffff", ec="#6ee7b7", lw=1.1, r=0.12, shadow=True)
    txt(ax, c3x + c3w / 2, fa_y + 1.08, L["frozen_hdr"], size=8.4, bold=True, color="#065f46", zh=zh)

    chips = [
        (r"$S^*$", "#eff6ff", "#2563eb", "#1d4ed8"),
        (r"$M^*$", "#f0fdfa", "#0f766e", "#0f766e"),
        (r"$\theta^*$", "#f5f3ff", "#7c3aed", "#6d28d9"),
    ]
    cw = 0.54
    for i, (clbl, cfc, cec, ctc) in enumerate(chips):
        cx_i = c3x + 0.22 + i * 0.62
        rbox(ax, cx_i, fa_y + 0.26, cw, 0.54, fc=cfc, ec=cec, lw=1.2, r=0.09, zorder=5)
        txt(ax, cx_i + cw / 2, fa_y + 0.53, clbl, size=11.0, bold=True, color=ctc, zh=False)

    # Arrows from S*, M*, θ* into Frozen Agent A*
    arrow(ax, (o_x + o_w, l1_y + 0.72), (c3x + 0.10, fa_y + 0.88), color="#2563eb", lw=1.55)
    arrow(ax, (o_x + o_w, l2_y + 0.72), (c3x + 0.10, fa_y + 0.56), color="#0f766e", lw=1.55)
    arrow(ax, (o_x + o_w, l3_y + 0.72), (c3x + 0.10, fa_y + 0.26), color="#7c3aed", lw=1.55)

    # 6 Benchmarks card (2x3 icon grid!)
    tb_y, tb_h = 0.42, 3.22
    rbox(ax, c3x + 0.12, tb_y, c3w - 0.24, tb_h, fc="#ffffff", ec="#6ee7b7", lw=1.1, r=0.12, shadow=True)
    txt(ax, c3x + c3w / 2, tb_y + 2.98, L["test_hdr"], size=8.4, bold=True, color="#065f46", zh=zh)

    benches = [
        ("home", "ALFWorld", "134"),
        ("sheet", "Spreadsheet", "280"),
        ("chart", "OfficeQA", "172"),
        ("doc", "DocVQA", "374"),
        ("math", "LiveMath", "125"),
        ("search", "SearchQA", "1.4k"),
    ]
    for idx, (icon_kind, bname, bcnt) in enumerate(benches):
        row_i = idx // 2
        col_i = idx % 2
        bx = c3x + 0.20 + col_i * 0.94
        by = tb_y + 2.06 - row_i * 0.78
        rbox(ax, bx, by, 0.88, 0.68, fc="#f8fafc", ec="#cbd5e1", lw=0.9, r=0.08, zorder=4)
        icon_bench(ax, icon_kind, bx + 0.44, by + 0.49)
        txt(ax, bx + 0.44, by + 0.25, bname, size=7.1, bold=True, color="#0f172a", zh=False)
        txt(ax, bx + 0.44, by + 0.10, f"({bcnt})", size=6.6, color="#64748b", zh=False)

    txt(ax, c3x + c3w / 2, tb_y + 0.22, L["one_shot"], size=7.6, color="#047857", zh=zh, style="italic")
    arrow(ax, (c3x + c3w / 2, fa_y), (c3x + c3w / 2, tb_y + tb_h + 0.02), color="#047857", lw=1.5, ms=12)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig2_architecture_zh" if zh else "fig2_architecture"
    for ext in ("pdf", "png", "svg"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=320, bbox_inches="tight", pad_inches=0.04, facecolor="#ffffff")
    plt.close(fig)
    print(f"Wrote {OUT_DIR / stem}.{{pdf,png,svg}}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="both")
    args = parser.parse_args()
    if args.lang == "both":
        build_figure("en")
        build_figure("zh")
    else:
        build_figure(args.lang)
