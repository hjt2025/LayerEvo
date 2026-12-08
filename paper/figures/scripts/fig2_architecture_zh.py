"""生成图 1 中文版：极简 ACL-2026 顶会风格 LayerEvo 三层自进化架构图（嵌入扁平矢量图标）。"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import matplotlib.image as mpimg

from style import PALETTE, apply_acl_style

ICON_DIR = Path(__file__).resolve().parents[1] / "icons"
FONT_REG = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FONT_BOLD = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")


def fp(size, bold=False):
    p = FONT_BOLD.copy() if bold else FONT_REG.copy()
    p.set_size(size)
    return p


def add_icon(ax, name, x, y, zoom=0.14, zorder=6):
    img = mpimg.imread(ICON_DIR / f"{name}.png")
    oi = OffsetImage(img, zoom=zoom, interpolation="antialiased")
    ab = AnnotationBbox(oi, (x, y), frameon=False, pad=0.0, zorder=zorder)
    ax.add_artist(ab)


def draw_box(ax, x, y, w, h, *, fc="#ffffff", ec="#cbd5e1", lw=1.2, ls="-", r=0.014, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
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


def draw_header(ax, x, y, w, h, text, *, fc, fs=10.2, align="center", r=0.011, zorder=4):
    draw_box(ax, x, y, w, h, fc=fc, ec="none", lw=0, r=r, zorder=zorder)
    tx = (x + w / 2) if align == "center" else (x + 0.012)
    ax.text(tx, y + h / 2, text, ha=align, va="center",
            fontproperties=fp(fs, bold=True), color="white", zorder=zorder + 1)


def draw_rollout_fan(ax, x0, y_mid, x1, y_span):
    """绘制 1 -> 8 在线轨迹采样扇形树（4 绿成功 + 4 红失败）。"""
    ax.scatter([x0], [y_mid], s=42, c="#334155", edgecolors="white", linewidths=0.9, zorder=6)
    ys = [y_mid + y_span * (0.5 - i / 7.0) for i in range(8)]
    colors = ["#10b981", "#10b981", "#10b981", "#10b981", "#ef4444", "#ef4444", "#ef4444", "#ef4444"]
    for yy, col in zip(ys, colors):
        ax.plot([x0 + 0.004, x1 - 0.004], [y_mid, yy], color=col, lw=1.35, alpha=0.85, zorder=4)
        ax.scatter([x1], [yy], s=28, c=col, edgecolors="white", linewidths=0.7, zorder=6)


def main():
    apply_acl_style()
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(14.0, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    COL_Y, COL_H = 0.035, 0.930

    # ── 第 1 列：冷启动与在线采样 ─────────────────────────────────────────────
    c1_x, c1_w = 0.010, 0.175
    draw_box(ax, c1_x, COL_Y, c1_w, COL_H, fc="#f8fafc", ec="#cbd5e1", lw=1.25, r=0.016, zorder=1)
    draw_header(ax, c1_x + 0.008, 0.902, c1_w - 0.016, 0.052, "0. 冷启动与在线采样", fc="#334155", fs=9.8)

    draw_box(ax, c1_x + 0.011, 0.625, c1_w - 0.022, 0.258, fc="white", ec="#cbd5e1", lw=1.05, r=0.012, zorder=3)
    add_icon(ax, "robot", c1_x + c1_w / 2, 0.818, zoom=0.17)
    ax.text(c1_x + c1_w / 2, 0.728, r"$\mathbf{A_0}\;(S_0=\emptyset,\;M_0=\emptyset)$",
            ha="center", va="center", fontsize=9.4, color=PALETTE["ink"], zorder=4)
    ax.text(c1_x + c1_w / 2, 0.684, r"Qwen3.5-4B ($\theta_0$)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["l1_main"], zorder=4)

    draw_box(ax, c1_x + 0.020, 0.636, 0.064, 0.032, fc="#eff6ff", ec="#93c5fd", lw=0.9, r=0.008, zorder=4)
    ax.text(c1_x + 0.052, 0.652, "演化集", ha="center", va="center",
            fontproperties=fp(8.0, bold=True), color="#1d4ed8", zorder=5)
    draw_box(ax, c1_x + 0.091, 0.636, 0.064, 0.032, fc="#ecfdf5", ec="#6ee7b7", lw=0.9, r=0.008, zorder=4)
    ax.text(c1_x + 0.123, 0.652, "测试集", ha="center", va="center",
            fontproperties=fp(8.0, bold=True), color="#047857", zorder=5)

    # 在线轨迹采样扇形树
    draw_box(ax, c1_x + 0.011, 0.058, c1_w - 0.022, 0.515, fc="white", ec="#94a3b8", lw=1.1, r=0.012, zorder=3)
    ax.text(c1_x + c1_w / 2, 0.538, "演化集在线采样", ha="center", va="center",
            fontproperties=fp(9.6, bold=True), color=PALETTE["ink"], zorder=4)
    draw_box(ax, c1_x + 0.028, 0.478, c1_w - 0.056, 0.038, fc="#eff6ff", ec="#bfdbfe", lw=0.9, r=0.009, zorder=4)
    ax.text(c1_x + c1_w / 2, 0.497, "N = 8 次 / 题", ha="center", va="center",
            fontproperties=fp(8.4, bold=True), color="#1d4ed8", zorder=5)

    draw_rollout_fan(ax, c1_x + 0.034, 0.305, c1_x + c1_w - 0.034, 0.270)

    draw_box(ax, c1_x + 0.020, 0.082, 0.064, 0.050, fc="#ecfdf5", ec="#6ee7b7", lw=0.95, r=0.008, zorder=4)
    ax.text(c1_x + 0.052, 0.107, "成功\n(r = 1)", ha="center", va="center",
            fontproperties=fp(7.8, bold=True), color="#047857", linespacing=1.18, zorder=5)
    draw_box(ax, c1_x + 0.091, 0.082, 0.064, 0.050, fc="#fef2f2", ec="#fca5a5", lw=0.95, r=0.008, zorder=4)
    ax.text(c1_x + 0.123, 0.107, "失败\n(r = 0)", ha="center", va="center",
            fontproperties=fp(7.8, bold=True), color="#b91c1c", linespacing=1.18, zorder=5)

    draw_arrow(ax, (c1_x + c1_w / 2, 0.625), (c1_x + c1_w / 2, 0.576), color="#475569", lw=1.6)

    # ── 第 2 列：共享经验库 D_mem（核心中枢） ─────────────────────────────────
    c2_x, c2_w = 0.212, 0.190
    draw_box(ax, c2_x, COL_Y, c2_w, COL_H, fc="#f0f9ff", ec="#0284c7", lw=1.55, r=0.016, zorder=1)
    draw_header(ax, c2_x + 0.008, 0.902, c2_w - 0.016, 0.052, "1. 共享经验库 D_mem", fc="#0369a1", fs=9.8)

    # 三路反思
    draw_box(ax, c2_x + 0.011, 0.562, c2_w - 0.022, 0.320, fc="white", ec="#7dd3fc", lw=1.1, r=0.012, zorder=3)
    ax.text(c2_x + c2_w / 2, 0.852, "三路轨迹反思", ha="center", va="center",
            fontproperties=fp(9.6, bold=True), color="#0369a1", zorder=4)

    ref_rows = [
        (0.758, "#ecfdf5", "#6ee7b7", "#047857", "✓", "仅成功 → 复用流程"),
        (0.672, "#fef2f2", "#fca5a5", "#b91c1c", "✗", "仅失败 → 错误原因"),
        (0.586, "#eff6ff", "#93c5fd", "#1d4ed8", "⇄", "正负并存 → 对比归因"),
    ]
    for ry, fc, ec, tc, sym, txt in ref_rows:
        draw_box(ax, c2_x + 0.019, ry, c2_w - 0.038, 0.068, fc=fc, ec=ec, lw=0.95, r=0.009, zorder=4)
        ax.text(c2_x + 0.031, ry + 0.034, sym, ha="center", va="center",
                fontsize=10.2, fontweight="bold", color=tc, zorder=5)
        ax.text(c2_x + 0.045, ry + 0.034, txt, ha="left", va="center",
                fontproperties=fp(8.2, bold=True), color=tc, zorder=5)

    # 结构化 Schema + 数据库图标
    draw_box(ax, c2_x + 0.011, 0.058, c2_w - 0.022, 0.468, fc="white", ec="#7dd3fc", lw=1.1, r=0.012, zorder=3)
    add_icon(ax, "database", c2_x + 0.045, 0.464, zoom=0.145)
    ax.text(c2_x + 0.075, 0.476, "结构化 Schema", ha="left", va="center",
            fontproperties=fp(9.4, bold=True), color="#0369a1", zorder=4)
    ax.text(c2_x + 0.075, 0.444, "仅索引演化集", ha="left", va="center",
            fontproperties=fp(7.6), color=PALETTE["muted"], zorder=4)

    schema_fields = [
        ("task_id", "主键去重"),
        ("applicability", "适用场景"),
        ("procedure", "成功流程"),
        ("pitfalls", "错误原因"),
        ("comparisons", "对比结论"),
    ]
    sy = 0.372
    for idx, (fname, fdesc) in enumerate(schema_fields):
        bg = "#f8fafc" if idx % 2 == 0 else "#ffffff"
        draw_box(ax, c2_x + 0.019, sy, c2_w - 0.038, 0.044, fc=bg, ec="#e2e8f0", lw=0.75, r=0.005, zorder=4)
        ax.text(c2_x + 0.027, sy + 0.022, fname, ha="left", va="center",
                fontsize=8.0, fontweight="bold", family="monospace", color="#0369a1", zorder=5)
        ax.text(c2_x + c2_w - 0.027, sy + 0.022, fdesc, ha="right", va="center",
                fontproperties=fp(7.6), color=PALETTE["muted"], zorder=5)
        sy -= 0.051

    draw_box(ax, c2_x + 0.019, 0.076, c2_w - 0.038, 0.046, fc="#e0f2fe", ec="#38bdf8", lw=1.0, r=0.009, zorder=4)
    ax.text(c2_x + c2_w / 2, 0.099, "Dense + BM25 双路索引", ha="center", va="center",
            fontproperties=fp(8.2, bold=True), color="#0369a1", zorder=5)

    draw_arrow(ax, (c2_x + c2_w / 2, 0.562), (c2_x + c2_w / 2, 0.529), color="#0284c7", lw=1.6)

    # ── 第 3 列：三层自进化（L1 / L2 / L3） ───────────────────────────────────
    c3_x, c3_w = 0.434, 0.362

    # L1：静态技能
    l1_y, l1_h = 0.674, 0.291
    draw_box(ax, c3_x, l1_y, c3_w, l1_h, fc="#eff6ff", ec="#2563eb", lw=1.4, r=0.015, zorder=2)
    draw_header(ax, c3_x + 0.008, l1_y + l1_h - 0.056, c3_w - 0.016, 0.048,
                "L1 · 静态技能 (S)", fc="#2563eb", fs=9.8, align="left")

    add_icon(ax, "skill_scroll", c3_x + 0.046, l1_y + 0.116, zoom=0.175)
    draw_box(ax, c3_x + 0.090, l1_y + 0.128, 0.176, 0.072, fc="white", ec="#93c5fd", lw=1.05, r=0.010, zorder=3)
    ax.text(c3_x + 0.178, l1_y + 0.164, "从 D_mem 提炼技能", ha="center", va="center",
            fontproperties=fp(8.8, bold=True), color="#1e40af", zorder=4)
    draw_box(ax, c3_x + 0.090, l1_y + 0.036, 0.176, 0.072, fc="white", ec="#93c5fd", lw=1.05, r=0.010, zorder=3)
    ax.text(c3_x + 0.178, l1_y + 0.072, "过长上下文触发摘要", ha="center", va="center",
            fontproperties=fp(8.6, bold=True), color="#3b82f6", zorder=4)

    draw_box(ax, c3_x + 0.290, l1_y + 0.056, 0.058, 0.124, fc="#dbeafe", ec="#2563eb", lw=1.25, r=0.012, zorder=3)
    ax.text(c3_x + 0.319, l1_y + 0.132, r"$\mathbf{S^*}$", ha="center", va="center",
            fontsize=13.5, color="#1e3a8a", zorder=4)
    ax.text(c3_x + 0.319, l1_y + 0.082, "静态技能", ha="center", va="center",
            fontproperties=fp(7.6, bold=True), color="#1d4ed8", zorder=4)
    draw_arrow(ax, (c3_x + 0.268, l1_y + 0.118), (c3_x + 0.289, l1_y + 0.118), color="#2563eb", lw=1.6)

    # L2：动态记忆
    l2_y, l2_h = 0.354, 0.291
    draw_box(ax, c3_x, l2_y, c3_w, l2_h, fc="#f0fdfa", ec="#0d9488", lw=1.4, r=0.015, zorder=2)
    draw_header(ax, c3_x + 0.008, l2_y + l2_h - 0.056, c3_w - 0.016, 0.048,
                "L2 · 动态记忆 (M) — 情景记忆检索", fc="#0d9488", fs=9.8, align="left")

    add_icon(ax, "dynamic_memory", c3_x + 0.046, l2_y + 0.116, zoom=0.175)
    draw_box(ax, c3_x + 0.090, l2_y + 0.128, 0.176, 0.072, fc="white", ec="#5eead4", lw=1.05, r=0.010, zorder=3)
    ax.text(c3_x + 0.178, l2_y + 0.164, "混合检索 RRF (1✓ + 1×)", ha="center", va="center",
            fontproperties=fp(8.5, bold=True), color="#0f766e", zorder=4)
    draw_box(ax, c3_x + 0.090, l2_y + 0.036, 0.176, 0.072, fc="white", ec="#5eead4", lw=1.05, r=0.010, zorder=3)
    ax.text(c3_x + 0.178, l2_y + 0.072, "逐轮动态重检 + 门控隔离", ha="center", va="center",
            fontproperties=fp(8.4, bold=True), color="#0d9488", zorder=4)

    draw_box(ax, c3_x + 0.290, l2_y + 0.056, 0.058, 0.124, fc="#ccfbf1", ec="#0d9488", lw=1.25, r=0.012, zorder=3)
    ax.text(c3_x + 0.319, l2_y + 0.132, r"$\mathbf{M^*}$", ha="center", va="center",
            fontsize=13.5, color="#134e4a", zorder=4)
    ax.text(c3_x + 0.319, l2_y + 0.082, "动态记忆", ha="center", va="center",
            fontproperties=fp(7.6, bold=True), color="#0f766e", zorder=4)
    draw_arrow(ax, (c3_x + 0.268, l2_y + 0.118), (c3_x + 0.289, l2_y + 0.118), color="#0d9488", lw=1.6)

    # L3：多轮 RL
    l3_y, l3_h = 0.035, 0.290
    draw_box(ax, c3_x, l3_y, c3_w, l3_h, fc="#f5f3ff", ec="#7c3aed", lw=1.4, r=0.015, zorder=2)
    draw_header(ax, c3_x + 0.008, l3_y + l3_h - 0.056, c3_w - 0.016, 0.048,
                "L3 · 多轮 RL (θ → θ*)", fc="#7c3aed", fs=9.8, align="left")

    draw_box(ax, c3_x + 0.014, l3_y + 0.036, 0.098, 0.168, fc="white", ec="#c4b5fd", lw=1.05, r=0.010, zorder=3)
    add_icon(ax, "freeze_lock", c3_x + 0.063, l3_y + 0.145, zoom=0.145)
    ax.text(c3_x + 0.063, l3_y + 0.068, "冻结\n(S*, M*)", ha="center", va="center",
            fontproperties=fp(8.2, bold=True), color="#5b21b6", linespacing=1.18, zorder=4)

    draw_box(ax, c3_x + 0.134, l3_y + 0.036, 0.128, 0.168, fc="white", ec="#c4b5fd", lw=1.05, r=0.010, zorder=3)
    add_icon(ax, "reward_curve", c3_x + 0.198, l3_y + 0.146, zoom=0.145)
    ax.text(c3_x + 0.198, l3_y + 0.068, "多轮 GRPO\n奖励更稠密", ha="center", va="center",
            fontproperties=fp(8.0, bold=True), color="#6d28d9", linespacing=1.18, zorder=4)

    draw_box(ax, c3_x + 0.284, l3_y + 0.036, 0.064, 0.168, fc="#ede9fe", ec="#7c3aed", lw=1.25, r=0.012, zorder=3)
    add_icon(ax, "neural_weights", c3_x + 0.316, l3_y + 0.146, zoom=0.140)
    ax.text(c3_x + 0.316, l3_y + 0.068, r"$\mathbf{\theta^*}$ (4B)", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#4c1d95", zorder=4)

    draw_arrow(ax, (c3_x + 0.114, l3_y + 0.120), (c3_x + 0.132, l3_y + 0.120), color="#7c3aed", lw=1.5)
    draw_arrow(ax, (c3_x + 0.264, l3_y + 0.120), (c3_x + 0.282, l3_y + 0.120), color="#7c3aed", lw=1.5)

    # ── 第 4 列：测试集评测（红色隔离虚线后） ─────────────────────────────────
    iso_x = 0.814
    ax.plot([iso_x, iso_x], [COL_Y + 0.01, COL_Y + COL_H - 0.01],
            color="#ef4444", lw=1.8, ls=(0, (5, 4)), zorder=4)
    draw_box(ax, iso_x - 0.010, 0.048, 0.020, 0.165, fc="#fef2f2", ec="#fca5a5", lw=0.9, r=0.006, zorder=6)
    ax.text(iso_x, 0.1305, "测试集隔离", ha="center", va="center", rotation=90,
            fontproperties=fp(7.2, bold=True), color="#b91c1c", zorder=7)

    c4_x, c4_w = 0.832, 0.158
    draw_box(ax, c4_x, COL_Y, c4_w, COL_H, fc="#ecfdf5", ec="#10b981", lw=1.4, r=0.016, zorder=1)
    draw_header(ax, c4_x + 0.008, 0.902, c4_w - 0.016, 0.052, "测试集评测", fc="#059669", fs=9.8)

    draw_box(ax, c4_x + 0.010, 0.656, c4_w - 0.020, 0.228, fc="white", ec="#6ee7b7", lw=1.1, r=0.012, zorder=3)
    add_icon(ax, "eval_trophy", c4_x + c4_w / 2, 0.814, zoom=0.16)
    ax.text(c4_x + c4_w / 2, 0.728, "冻结进化体 A*", ha="center", va="center",
            fontproperties=fp(9.2, bold=True), color="#065f46", zorder=4)

    for idx, (sym, fc, ec, tc) in enumerate([
        (r"$\mathbf{S^*}$", "#dbeafe", "#2563eb", "#1e3a8a"),
        (r"$\mathbf{M^*}$", "#ccfbf1", "#0d9488", "#134e4a"),
        (r"$\mathbf{\theta^*}$", "#ede9fe", "#7c3aed", "#4c1d95"),
    ]):
        bx = c4_x + 0.018 + idx * 0.043
        draw_box(ax, bx, 0.668, 0.036, 0.038, fc=fc, ec=ec, lw=1.0, r=0.007, zorder=4)
        ax.text(bx + 0.018, 0.687, sym, ha="center", va="center", fontsize=8.8, color=tc, zorder=5)

    draw_box(ax, c4_x + 0.010, 0.058, c4_w - 0.020, 0.548, fc="white", ec="#6ee7b7", lw=1.1, r=0.012, zorder=3)
    ax.text(c4_x + c4_w / 2, 0.574, "6 基准测试集", ha="center", va="center",
            fontproperties=fp(9.2, bold=True), color="#065f46", zorder=4)

    bmks = [
        ("ALFWorld", "134"), ("Spreadsheet", "280"),
        ("OfficeQA", "172"), ("DocVQA", "374"),
        ("LiveMath", "125"), ("SearchQA", "1.4k"),
    ]
    bw, bh = 0.062, 0.128
    for i, (bname, bcnt) in enumerate(bmks):
        col = i % 2
        row = i // 2
        bx = c4_x + 0.016 + col * 0.066
        by = 0.402 - row * 0.152
        draw_box(ax, bx, by, bw, bh, fc="#f8fafc", ec="#cbd5e1", lw=0.9, r=0.009, zorder=4)
        ax.text(bx + bw / 2, by + 0.082, bname, ha="center", va="center",
                fontsize=6.7, fontweight="bold", color=PALETTE["ink"], zorder=5)
        ax.text(bx + bw / 2, by + 0.036, f"({bcnt})", ha="center", va="center",
                fontsize=7.4, color="#059669", fontweight="bold", zorder=5)

    draw_arrow(ax, (c4_x + c4_w / 2, 0.656), (c4_x + c4_w / 2, 0.610), color="#059669", lw=1.6)

    # ── 列间箭头 ──────────────────────────────────────────────────────────────
    draw_arrow(ax, (c1_x + c1_w + 0.001, 0.340), (c2_x - 0.002, 0.680), color="#0284c7", lw=1.9, rad=-0.10)

    draw_arrow(ax, (c2_x + c2_w + 0.001, 0.800), (c3_x - 0.002, 0.800), color="#2563eb", lw=1.7)
    ax.text((c2_x + c2_w + c3_x) / 2, 0.822, "提炼", ha="center", va="bottom",
            fontproperties=fp(7.6, bold=True), color="#2563eb", zorder=6)
    draw_arrow(ax, (c3_x - 0.002, 0.742), (c2_x + c2_w + 0.001, 0.742), color="#0284c7", lw=1.25, ls="--")
    ax.text((c2_x + c2_w + c3_x) / 2, 0.722, "回写", ha="center", va="top",
            fontproperties=fp(7.3), color="#0369a1", zorder=6)

    draw_arrow(ax, (c2_x + c2_w + 0.001, 0.485), (c3_x - 0.002, 0.485), color="#0d9488", lw=1.7)
    ax.text((c2_x + c2_w + c3_x) / 2, 0.506, "检索", ha="center", va="bottom",
            fontproperties=fp(7.6, bold=True), color="#0d9488", zorder=6)

    draw_arrow(ax, (c3_x + 0.319, l1_y + 0.002), (c3_x + 0.319, l2_y + l2_h - 0.002), color="#2563eb", lw=1.35, ls="--")
    draw_arrow(ax, (c3_x + 0.319, l2_y + 0.002), (c3_x + 0.319, l3_y + l3_h - 0.002), color="#7c3aed", lw=1.65)
    ax.text(c3_x + 0.254, 0.339, "冻结 (S*, M*)", ha="center", va="center",
            fontproperties=fp(7.6, bold=True), color="#6d28d9", zorder=6)

    draw_arrow(ax, (c3_x + c3_w + 0.001, 0.792), (c4_x - 0.002, 0.792), color="#2563eb", lw=1.55)
    draw_arrow(ax, (c3_x + c3_w + 0.001, 0.472), (c4_x - 0.002, 0.752), color="#0d9488", lw=1.55, rad=0.10)
    draw_arrow(ax, (c3_x + c3_w + 0.001, 0.185), (c4_x - 0.002, 0.715), color="#7c3aed", lw=1.55, rad=0.12)

    out_dir = Path(__file__).resolve().parents[1] / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        out_path = out_dir / f"fig2_architecture_zh.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
        print(f"Wrote {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
