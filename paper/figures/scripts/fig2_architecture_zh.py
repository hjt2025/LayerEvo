"""生成图 2 中文版：LayerEvo 以经验库为中枢的三层自进化架构图（ACL / arXiv 双栏矢量图）。"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from style import PALETTE, apply_acl_style

FONT_REG = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FONT_BOLD = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")


def fp(size, bold=False):
    p = FONT_BOLD.copy() if bold else FONT_REG.copy()
    p.set_size(size)
    return p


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
        ha=align, va="center", fontproperties=fp(fs, bold=True),
        color=text_color, zorder=zorder + 1
    )


def main():
    apply_acl_style()
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(14.0, 7.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ── 顶部紧凑单行主标题 ──────────────────────────────────────────────────────
    draw_box(ax, 0.010, 0.932, 0.980, 0.054, fc="#f8fafc", ec="#cbd5e1", lw=1.1, r=0.011, zorder=1)
    ax.text(
        0.500, 0.959,
        "LayerEvo 总体架构：以共享经验库为中枢的三层智能体自进化  A = (S, M, θ)",
        ha="center", va="center", fontproperties=fp(13.6, bold=True), color=PALETTE["ink"], zorder=3
    )

    # 四列统一垂直边界：y = 0.090 .. 0.916（总高 0.826）
    COL_Y, COL_H = 0.090, 0.826

    # ── 第 1 列：冷启动与演化集在线轨迹采样 ─────────────────────────────────────
    z1_x, z1_w = 0.010, 0.168
    draw_box(ax, z1_x, COL_Y, z1_w, COL_H, fc=PALETTE["sub_bg"], ec=PALETTE["sub_border"], lw=1.2, r=0.013, zorder=1)
    draw_header_bar(ax, z1_x + 0.007, 0.866, z1_w - 0.014, 0.041, "0. 冷启动底座",
                    fc=PALETTE["sub_main"], fs=9.4, align="center")

    draw_box(ax, z1_x + 0.010, 0.706, z1_w - 0.020, 0.140, fc="white", ec="#94a3b8", lw=1.1, r=0.010, zorder=3)
    ax.text(z1_x + z1_w / 2, 0.816, "初始智能体 A0", ha="center", va="center", fontproperties=fp(9.7, bold=True), color=PALETTE["ink"], zorder=4)
    ax.text(z1_x + z1_w / 2, 0.778, r"$S_0 = \emptyset,\;\; M_0 = \emptyset$", ha="center", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["l1_main"], zorder=4)
    ax.text(z1_x + z1_w / 2, 0.735, "初始权重 θ0\n（Qwen3.5-4B）", ha="center", va="center", fontproperties=fp(8.2), color=PALETTE["muted"], linespacing=1.28, zorder=4)

    draw_box(ax, z1_x + 0.010, 0.448, z1_w - 0.020, 0.214, fc="white", ec="#94a3b8", lw=1.1, r=0.010, zorder=3)
    ax.text(z1_x + z1_w / 2, 0.634, "数据集划分", ha="center", va="center", fontproperties=fp(9.5, bold=True), color=PALETTE["ink"], zorder=4)
    ax.text(z1_x + z1_w / 2, 0.596, "演化集 / 测试集（无验证集）", ha="center", va="center", fontproperties=fp(7.6, bold=True), color=PALETTE["l1_main"], zorder=4)
    ax.text(
        z1_x + z1_w / 2, 0.518,
        "宿主环境 E（即插即用）：\nsnapshot · run · apply\nactivate / restore\n（运行时 × 模型解耦）",
        ha="center", va="center", fontproperties=fp(7.65), color=PALETTE["muted"], linespacing=1.38, zorder=4
    )

    draw_box(ax, z1_x + 0.010, 0.114, z1_w - 0.020, 0.284, fc="white", ec="#64748b", lw=1.2, r=0.010, zorder=3)
    ax.text(z1_x + z1_w / 2, 0.368, "演化集在线轨迹采样", ha="center", va="center", fontproperties=fp(9.1, bold=True), color=PALETTE["ink"], zorder=4)
    ax.text(z1_x + z1_w / 2, 0.326, "每样本采样 N = 8 次（环境验证）", ha="center", va="center", fontproperties=fp(7.2, bold=True), color=PALETTE["l1_main"], zorder=4)

    draw_box(ax, z1_x + 0.018, 0.222, z1_w - 0.036, 0.062, fc="#ecfdf5", ec="#6ee7b7", lw=1.0, r=0.008, zorder=4)
    ax.text(z1_x + z1_w / 2, 0.253, "成功轨迹（r = 1）", ha="center", va="center", fontproperties=fp(8.2, bold=True), color="#047857", zorder=5)
    draw_box(ax, z1_x + 0.018, 0.140, z1_w - 0.036, 0.062, fc="#fef2f2", ec="#fca5a5", lw=1.0, r=0.008, zorder=4)
    ax.text(z1_x + z1_w / 2, 0.171, "失败轨迹（r = 0）", ha="center", va="center", fontproperties=fp(8.2, bold=True), color="#b91c1c", zorder=5)

    draw_arrow(ax, (z1_x + z1_w / 2, 0.706), (z1_x + z1_w / 2, 0.664), color=PALETTE["sub_main"], lw=1.5)
    draw_arrow(ax, (z1_x + z1_w / 2, 0.448), (z1_x + z1_w / 2, 0.400), color=PALETTE["sub_main"], lw=1.5)

    # ── 第 2 列：共享经验库 / 结构化知识库 D_mem（核心中枢） ─────────────────────
    cb_x, cb_w = 0.198, 0.178
    draw_box(ax, cb_x, COL_Y, cb_w, COL_H, fc="#f0f9ff", ec="#0284c7", lw=1.5, r=0.014, zorder=1)
    draw_header_bar(ax, cb_x + 0.007, 0.866, cb_w - 0.014, 0.041, "1. 共享经验库",
                    fc="#0369a1", fs=9.4, align="center")

    ax.text(cb_x + cb_w / 2, 0.836, "情景案例库 D_mem",
            ha="center", va="center", fontproperties=fp(8.8, bold=True), color="#0369a1", zorder=4)

    # 块 1：三分支轨迹反思
    draw_box(ax, cb_x + 0.010, 0.514, cb_w - 0.020, 0.294, fc="white", ec="#7dd3fc", lw=1.1, r=0.010, zorder=3)
    ax.text(cb_x + cb_w / 2, 0.780, "三分支轨迹反思", ha="center", va="center", fontproperties=fp(9.3, bold=True), color="#0369a1", zorder=4)

    branches = [
        ("仅成功", "提炼可复用操作流程", "#ecfdf5", "#6ee7b7", "#047857"),
        ("仅失败", "记录明确错误及原因", "#fef2f2", "#fca5a5", "#b91c1c"),
        ("成功 + 失败", "正负轨迹对比归因", "#eff6ff", "#93c5fd", "#1d4ed8"),
    ]
    for idx, (btitle, bdesc, bfc, bec, bcol) in enumerate(branches):
        by = 0.706 - idx * 0.080
        draw_box(ax, cb_x + 0.018, by - 0.028, cb_w - 0.036, 0.064, fc=bfc, ec=bec, lw=0.9, r=0.007, zorder=4)
        ax.text(cb_x + cb_w / 2, by + 0.014, btitle, ha="center", va="center", fontproperties=fp(8.2, bold=True), color=bcol, zorder=5)
        ax.text(cb_x + cb_w / 2, by - 0.012, bdesc, ha="center", va="center", fontproperties=fp(7.6), color=PALETTE["ink"], zorder=5)

    # 块 2：结构化知识库维护（Schema + 索引构建）
    draw_box(ax, cb_x + 0.010, 0.114, cb_w - 0.020, 0.354, fc="white", ec="#0284c7", lw=1.2, r=0.010, zorder=3)
    ax.text(cb_x + cb_w / 2, 0.440, "结构化知识库维护", ha="center", va="center", fontproperties=fp(9.2, bold=True), color="#0369a1", zorder=4)

    draw_box(ax, cb_x + 0.017, 0.208, cb_w - 0.034, 0.208, fc="#f8fafc", ec="#94a3b8", lw=0.9, r=0.007, zorder=4)
    ax.text(cb_x + 0.024, 0.398, "Case Schema（仅演化集）", ha="left", va="center", fontproperties=fp(7.4, bold=True), color="#334155", zorder=5)
    schema_rows = [
        ("task_id", "主键（增量去重）"),
        ("applicability", "适用场景条件"),
        ("procedure", "验证成功流程"),
        ("pitfalls", "明确错误及原因"),
        ("comparisons", "正负对比结论"),
    ]
    for idx, (skey, sval) in enumerate(schema_rows):
        sy = 0.366 - idx * 0.035
        ax.text(cb_x + 0.024, sy, skey, ha="left", va="center", fontproperties=fp(7.2, bold=True), color="#0369a1", zorder=5)
        ax.text(cb_x + cb_w - 0.023, sy, sval, ha="right", va="center", fontproperties=fp(7.05), color=PALETTE["ink"], zorder=5)

    draw_box(ax, cb_x + 0.017, 0.128, cb_w - 0.034, 0.066, fc="#e0f2fe", ec="#38bdf8", lw=0.9, r=0.007, zorder=4)
    ax.text(cb_x + cb_w / 2, 0.161, "索引构建（供后续检索）\nDense + BM25（排除同题）",
            ha="center", va="center", fontproperties=fp(7.3, bold=True), color="#0369a1", linespacing=1.34, zorder=5)

    draw_arrow(ax, (cb_x + cb_w / 2, 0.514), (cb_x + cb_w / 2, 0.470), color="#0369a1", lw=1.55)
    draw_arrow(ax, (z1_x + z1_w - 0.008, 0.253), (cb_x + 0.008, 0.660), color="#0369a1", lw=1.6, rad=-0.10)

    # ── 第 3 列：三层正交演化（与四列上下完全对齐：0.090 .. 0.916） ──────────────
    c_x, c_w = 0.422, 0.378

    # --- L1 卡片（上：0.668 .. 0.916，高 0.248） ---
    l1_y, l1_h = 0.668, 0.248
    draw_box(ax, c_x, l1_y, c_w, l1_h, fc=PALETTE["l1_bg"], ec=PALETTE["l1_border"], lw=1.4, r=0.014, zorder=1)
    draw_header_bar(
        ax, c_x + 0.007, l1_y + l1_h - 0.046, c_w - 0.014, 0.038,
        "L1 · 静态语义技能 (S)  —  从 D_mem 提炼技能",
        fc=PALETTE["l1_main"], fs=9.0
    )

    draw_box(ax, c_x + 0.012, l1_y + 0.022, 0.224, 0.162, fc="white", ec=PALETTE["l1_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.124, l1_y + 0.158, "跨任务摘要总结与技能提炼", ha="center", va="center", fontproperties=fp(8.9, bold=True), color=PALETTE["l1_main"], zorder=4)
    ax.text(
        c_x + 0.124, l1_y + 0.082,
        "• 聚合 D_mem 多任务反思生成高层摘要\n• 归纳提炼跨任务通用技能规范 S\n• 过长上下文触发摘要总结\n• 新一轮在线采样轨迹回写至 D_mem",
        ha="center", va="center", fontproperties=fp(7.45), color=PALETTE["ink"], linespacing=1.40, zorder=4
    )

    draw_box(ax, c_x + 0.256, l1_y + 0.044, 0.108, 0.118, fc="#dbeafe", ec=PALETTE["l1_main"], lw=1.4, r=0.012, zorder=3)
    ax.text(c_x + 0.310, l1_y + 0.124, "静态技能", ha="center", va="center", fontproperties=fp(9.0, bold=True), color=PALETTE["l1_main"], zorder=4)
    ax.text(c_x + 0.310, l1_y + 0.080, r"$S^*$", ha="center", va="center", fontsize=14.0, fontweight="bold", color=PALETTE["l1_main"], zorder=4)

    draw_arrow(ax, (c_x + 0.237, l1_y + 0.103), (c_x + 0.254, l1_y + 0.103), color=PALETTE["l1_main"], lw=1.55)

    # --- L2 卡片（中：0.376 .. 0.642，高 0.266） ---
    l2_y, l2_h = 0.376, 0.266
    draw_box(ax, c_x, l2_y, c_w, l2_h, fc=PALETTE["l2_bg"], ec=PALETTE["l2_border"], lw=1.4, r=0.014, zorder=1)
    draw_header_bar(
        ax, c_x + 0.007, l2_y + l2_h - 0.046, c_w - 0.014, 0.038,
        "L2 · 动态记忆管理 (M)  —  检索 D_mem",
        fc=PALETTE["l2_main"], fs=9.0
    )

    draw_box(ax, c_x + 0.012, l2_y + 0.022, 0.224, 0.180, fc="white", ec=PALETTE["l2_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.124, l2_y + 0.175, "情景记忆（Case Memory）检索",
            ha="center", va="center", fontproperties=fp(8.7, bold=True), color=PALETTE["l2_main"], zorder=4)
    ax.text(
        c_x + 0.124, l2_y + 0.090,
        "• 混合检索：Embedding + BM25 RRF 重排，\n"
        "  召回正负轨迹各注入一条\n\n"
        "• 动态注入：多轮交互逐轮重检原地替换，\n"
        "  语义门控（cos ≥ τ）过滤无关记忆",
        ha="center", va="center", fontproperties=fp(7.35), color=PALETTE["ink"], linespacing=1.38, zorder=4
    )

    draw_box(ax, c_x + 0.256, l2_y + 0.053, 0.108, 0.118, fc="#ccfbf1", ec=PALETTE["l2_main"], lw=1.4, r=0.012, zorder=3)
    ax.text(c_x + 0.310, l2_y + 0.133, "动态记忆", ha="center", va="center", fontproperties=fp(9.0, bold=True), color=PALETTE["l2_main"], zorder=4)
    ax.text(c_x + 0.310, l2_y + 0.089, r"$M^*$", ha="center", va="center", fontsize=14.0, fontweight="bold", color=PALETTE["l2_main"], zorder=4)

    draw_arrow(ax, (c_x + 0.237, l2_y + 0.112), (c_x + 0.254, l2_y + 0.112), color=PALETTE["l2_main"], lw=1.55)

    # --- L3 卡片（下：0.090 .. 0.348，高 0.258） ---
    l3_y, l3_h = 0.090, 0.258
    draw_box(ax, c_x, l3_y, c_w, l3_h, fc=PALETTE["l3_bg"], ec=PALETTE["l3_border"], lw=1.4, r=0.014, zorder=1)
    draw_header_bar(
        ax, c_x + 0.007, l3_y + l3_h - 0.046, c_w - 0.014, 0.038,
        "L3 · 参数巩固层 (θ → θ*)",
        fc=PALETTE["l3_main"], fs=9.0
    )

    draw_box(ax, c_x + 0.012, l3_y + 0.022, 0.224, 0.170, fc="white", ec=PALETTE["l3_border"], lw=1.1, r=0.010, zorder=3)
    ax.text(c_x + 0.124, l3_y + 0.165, "冻结 (S*, M*) → 多轮 RL", ha="center", va="center", fontproperties=fp(8.9, bold=True), color=PALETTE["l3_main"], zorder=4)
    ax.text(
        c_x + 0.124, l3_y + 0.086,
        "• 训练与评测严格保持 (S*, M*) 一致\n• 在演化集上执行多轮 GRPO 训练\n• L1/L2 提升通过率，使奖励信号更稠密\n• 将高质量决策习惯内化进 4B 模型权重",
        ha="center", va="center", fontproperties=fp(7.45), color=PALETTE["ink"], linespacing=1.40, zorder=4
    )

    draw_box(ax, c_x + 0.256, l3_y + 0.048, 0.108, 0.118, fc="#ede9fe", ec=PALETTE["l3_main"], lw=1.4, r=0.012, zorder=3)
    ax.text(c_x + 0.310, l3_y + 0.128, "巩固权重", ha="center", va="center", fontproperties=fp(9.0, bold=True), color=PALETTE["l3_main"], zorder=4)
    ax.text(c_x + 0.310, l3_y + 0.084, r"$\theta^*$", ha="center", va="center", fontsize=14.0, fontweight="bold", color=PALETTE["l3_main"], zorder=4)

    draw_arrow(ax, (c_x + 0.237, l3_y + 0.107), (c_x + 0.254, l3_y + 0.107), color=PALETTE["l3_main"], lw=1.55)

    # ── 共享经验库 -> L1 (技能提炼) 与 L2 (动态检索) 箭头 ────────────────────────
    mid_x = (cb_x + cb_w + c_x) / 2
    draw_arrow(ax, (cb_x + cb_w - 0.001, 0.764), (c_x + 0.006, 0.764), color=PALETTE["l1_main"], lw=1.7)
    ax.text(mid_x, 0.782, "技能提炼", ha="center", va="bottom", fontproperties=fp(7.5, bold=True), color=PALETTE["l1_main"], zorder=6)

    draw_arrow(ax, (c_x + 0.006, 0.722), (cb_x + cb_w - 0.001, 0.722), color="#0369a1", lw=1.25, ls="--", ms=10.5)
    ax.text(mid_x, 0.708, "新轨迹回写", ha="center", va="top", fontproperties=fp(6.9), color="#0369a1", zorder=6)

    draw_arrow(ax, (cb_x + cb_w - 0.001, 0.436), (c_x + 0.006, 0.488), color=PALETTE["l2_main"], lw=1.7)
    ax.text(mid_x, 0.486, "动态检索", ha="center", va="bottom", fontproperties=fp(7.5, bold=True), color=PALETTE["l2_main"], zorder=6)

    # 冻结 (S*, M*) -> L3 向下传递
    draw_arrow(ax, (c_x + 0.310, l1_y + 0.042), (c_x + 0.310, l2_y + 0.173),
               color=PALETTE["l1_main"], lw=1.3, ls=":", ms=10.5)
    draw_arrow(ax, (c_x + 0.310, l2_y + 0.051), (c_x + 0.310, l3_y + 0.168),
               color=PALETTE["l3_main"], lw=1.55, ls="-", ms=12)
    ax.text(c_x + 0.301, 0.362, "冻结 (S*, M*)", ha="right", va="center", fontproperties=fp(7.9, bold=True),
            color=PALETTE["l3_main"], zorder=6)

    # ── 严格零泄露红虚线隔离墙 ──────────────────────────────────────────────────
    fw_x = 0.816
    ax.plot([fw_x, fw_x], [COL_Y, COL_Y + COL_H], color="#dc2626", lw=1.55, ls=(0, (5, 3)), zorder=5)
    ax.text(
        fw_x, 0.175,
        "测试集严格隔离",
        ha="center", va="center", rotation=90, fontproperties=fp(7.8, bold=True), color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.85),
        zorder=6
    )

    # ── 第 4 列：冻结进化体与留出集评测（与前三列上下严格齐平） ──────────────────
    z3_x, z3_w = 0.834, 0.156
    draw_box(ax, z3_x, COL_Y, z3_w, COL_H, fc=PALETTE["eval_bg"], ec=PALETTE["eval_border"], lw=1.3, r=0.014, zorder=1)
    draw_header_bar(ax, z3_x + 0.008, 0.866, z3_w - 0.016, 0.041, "测试集评测",
                    fc=PALETTE["eval_main"], fs=9.4, align="center")

    draw_box(ax, z3_x + 0.010, 0.594, z3_w - 0.020, 0.252, fc="white", ec=PALETTE["eval_main"], lw=1.4, r=0.010, zorder=3)
    ax.text(z3_x + z3_w / 2, 0.818, "冻结进化体", ha="center", va="center", fontproperties=fp(9.7, bold=True), color=PALETTE["eval_main"], zorder=4)
    ax.text(z3_x + z3_w / 2, 0.778, "A* = (S*, M*, θ*)", ha="center", va="center", fontproperties=fp(9.2, bold=True), color=PALETTE["ink"], zorder=4)

    comps = [
        ("S* 静态技能", PALETTE["l1_bg"], PALETTE["l1_main"]),
        ("M* 动态记忆", PALETTE["l2_bg"], PALETTE["l2_main"]),
        ("θ* GRPO 权重", PALETTE["l3_bg"], PALETTE["l3_main"]),
    ]
    for idx, (ctext, cbg, ccol) in enumerate(comps):
        cy = 0.724 - idx * 0.047
        draw_box(ax, z3_x + 0.017, cy - 0.016, z3_w - 0.034, 0.035, fc=cbg, ec=ccol, lw=0.9, r=0.006, zorder=4)
        ax.text(z3_x + z3_w / 2, cy + 0.001, ctext, ha="center", va="center", fontproperties=fp(8.0, bold=True), color=ccol, zorder=5)

    draw_box(ax, z3_x + 0.010, 0.114, z3_w - 0.020, 0.436, fc="white", ec=PALETTE["eval_border"], lw=1.2, r=0.010, zorder=3)
    ax.text(z3_x + z3_w / 2, 0.522, "测试集 D_test", ha="center", va="center", fontproperties=fp(9.2, bold=True), color=PALETTE["ink"], zorder=4)
    ax.text(z3_x + z3_w / 2, 0.486, "6 个异构基准套件", ha="center", va="center", fontproperties=fp(8.1), color=PALETTE["muted"], zorder=4)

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
        ax.text(z3_x + z3_w / 2, by + 0.001, bname, ha="center", va="center", fontproperties=fp(7.85), color=PALETTE["ink"], zorder=5)

    ax.text(
        z3_x + z3_w / 2, 0.146,
        "一次性最终评测\n（轨迹不回流演化）",
        ha="center", va="center", fontproperties=fp(7.45), color=PALETTE["eval_main"], linespacing=1.28, zorder=4
    )

    draw_arrow(ax, (z3_x + z3_w / 2, 0.594), (z3_x + z3_w / 2, 0.552), color=PALETTE["eval_main"], lw=1.6)

    # S*, M*, theta* 跨过隔离墙进入冻结进化体 A*
    draw_arrow(ax, (c_x + 0.366, l1_y + 0.103), (z3_x + 0.008, 0.748), color=PALETTE["l1_main"], lw=1.45, rad=-0.03)
    draw_arrow(ax, (c_x + 0.366, l2_y + 0.112), (z3_x + 0.008, 0.692), color=PALETTE["l2_main"], lw=1.45, rad=0.04)
    draw_arrow(ax, (c_x + 0.366, l3_y + 0.107), (z3_x + 0.008, 0.634), color=PALETTE["l3_main"], lw=1.55, rad=0.08)

    # ── 底部全宽核心流程总结条（取代旧治理条，视觉收底大气平衡） ────────────────
    draw_box(ax, 0.010, 0.016, 0.980, 0.056, fc="#f1f5f9", ec="#94a3b8", lw=1.1, r=0.011, zorder=2)
    ax.text(
        0.500, 0.044,
        "核心流程：共享情景经验库 D_mem 同时支撑 L1 静态技能提炼 (S) 与 L2 动态记忆检索 (M)，随后冻结 (S*, M*) 进入 L3 GRPO 参数巩固 (θ)（全程 Qwen3.5-4B 自演化，零外部强教师）。",
        ha="center", va="center", fontproperties=fp(8.5, bold=True), color=PALETTE["sub_main"], zorder=3
    )

    out_dir = Path("/home/tsinghua/LayerEvo/paper/figures/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        out_path = out_dir / f"fig2_architecture_zh.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print("Saved:", out_path)


if __name__ == "__main__":
    main()
