"""Generate the original 2x3 six-benchmark Qwen3.5-4B comparison chart (GitHub + Paper)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA_JSON = REPO / "docs" / "assets" / "results_20261214.json"
OUT_PNG = REPO / "docs" / "assets" / "qwen35_4b_benchmarks.png"
OUT_SVG = REPO / "docs" / "assets" / "qwen35_4b_benchmarks.svg"
OUT_PNG_ZH = REPO / "docs" / "assets" / "qwen35_4b_benchmarks_zh.png"
OUT_SVG_ZH = REPO / "docs" / "assets" / "qwen35_4b_benchmarks_zh.svg"
OUT_PDF_EN = REPO / "paper" / "figures" / "out" / "qwen35_4b_benchmarks.pdf"
OUT_PDF_ZH = REPO / "paper" / "figures" / "out" / "qwen35_4b_benchmarks_zh.pdf"

# Embed TrueType CJK fonts so both PDF and browser viewers render the same glyphs.
for font_path in (REPO / "paper" / "figures" / "fonts").glob("figure_zh_*.ttf"):
    font_manager.fontManager.addfont(font_path)

COLORS = ["#94a3b8", "#f59e0b", "#8b5cf6", "#14b8a6", "#1d63ed"]


def build_items(results, *, l1_l2_only=False):
    items = [
        {
            "key": "alfworld",
            "title_en": "ALFWorld (50 steps · 134 test)",
            "title_zh": "ALFWorld（50 步 · 134 题）",
            "ylabel_en": "Success Rate (%)",
            "ylabel_zh": "通过率（%）",
            "vals": [25.37, 42.80, 45.30, 53.70, results["alfworld"]["final_score"]],
            "ylim": (0, 82),
            "badge_en": f"+{results['alfworld']['gain_over_no_skill']:.1f} pp · #1 Pure 4B",
            "badge_zh": f"+{results['alfworld']['gain_over_no_skill']:.1f} pp · 4B 第一",
            "local": False,
        },
        {
            "key": "spreadsheetbench",
            "title_en": "SpreadsheetBench V400 (280 test)",
            "title_zh": "SpreadsheetBench V400（280 题）",
            "ylabel_en": "Exact Match (%)",
            "ylabel_zh": "通过率（%）",
            "vals": [17.14, 17.50, 14.00, 21.10, results["spreadsheetbench"]["final_score"]],
            "ylim": (0, 31),
            "badge_en": f"+{results['spreadsheetbench']['gain_over_no_skill']:.1f} pp · #1 Pure 4B",
            "badge_zh": f"+{results['spreadsheetbench']['gain_over_no_skill']:.1f} pp · 4B 第一",
            "local": False,
        },
        {
            "key": "officeqa",
            "title_en": "OfficeQA (172 test)",
            "title_zh": "OfficeQA（172 题）",
            "ylabel_en": "Normalized EM (%)",
            "ylabel_zh": "归一化 EM（%）",
            "vals": [12.79, 12.21, 13.37, 16.28, results["officeqa"]["final_score"]],
            "ylim": (0, 37),
            "badge_en": f"+{results['officeqa']['gain_over_no_skill']:.1f} pp · #1 Pure 4B",
            "badge_zh": f"+{results['officeqa']['gain_over_no_skill']:.1f} pp · 4B 第一",
            "local": True,
        },
        {
            "key": "docvqa",
            "title_en": "DocVQA (10% Val · 374 test)",
            "title_zh": "DocVQA（374 题）",
            "ylabel_en": "Mean ANLS (%)",
            "ylabel_zh": "平均 ANLS（%）",
            "vals": [86.95, 87.53, 88.27, 89.45, results["docvqa"]["final_score"]],
            "ylim": (82, 93.4),
            "badge_en": f"+{results['docvqa']['gain_over_no_skill']:.1f} pp · #1 Pure 4B",
            "badge_zh": f"+{results['docvqa']['gain_over_no_skill']:.1f} pp · 4B 第一",
            "local": True,
        },
        {
            "key": "livemathematicianbench",
            "title_en": "LiveMathematicianBench (125 test)",
            "title_zh": "LiveMathematicianBench（125 题）",
            "ylabel_en": "Accuracy (%)",
            "ylabel_zh": "准确率（%）",
            "vals": [27.20, 31.50, 48.70, 49.70, results["livemathematicianbench"]["final_score"]],
            "ylim": (0, 62),
            "badge_en": f"+{results['livemathematicianbench']['gain_over_no_skill']:.1f} pp · > Trace2Skill",
            "badge_zh": f"+{results['livemathematicianbench']['gain_over_no_skill']:.1f} pp · 超越 Trace2Skill",
            "local": False,
        },
        {
            "key": "searchqa",
            "title_en": "SearchQA (1,400 test)",
            "title_zh": "SearchQA（1,400 题）",
            "ylabel_en": "SQuAD EM (%)",
            "ylabel_zh": "SQuAD EM（%）",
            "vals": [65.86, 64.57, 66.43, 65.79, results["searchqa"]["final_score"]],
            "ylim": (60, 70.5),
            "badge_en": f"+{results['searchqa']['gain_over_no_skill']:.1f} pp · #1 Pure 4B",
            "badge_zh": f"+{results['searchqa']['gain_over_no_skill']:.1f} pp · 4B 第一",
            "local": True,
        },
    ]
    if l1_l2_only:
        for item in items:
            scores = results[item["key"]]
            item["vals"][-1] = scores["L1_L2"]
            gain = item["vals"][-1] - scores["no_skill"]
            item["badge_en"] = f"{gain:+.2f} pp"
            item["badge_zh"] = item["badge_en"]
            item["badge_color"] = "#166534" if gain > 0 else "#b91c1c" if gain < 0 else "#475569"
    return items


def render(items, lang="en", for_paper=False):
    is_zh = lang == "zh"
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["LayerEvo Figure", "Noto Sans CJK SC", "DejaVu Sans"] if is_zh else ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
    })

    labels = ["无技能\n基线", "Trace2Skill", "SkillOpt", "WikiSkill", "LayerEvo"] if is_zh else [
        "Local\nBase", "Trace2Skill", "SkillOpt", "WikiSkill", "LayerEvo"
    ]
    if for_paper:
        labels[0] = "无技能" if is_zh else "No skill"
        labels[-1] = "LayerEvo\nL1+L2"

    figsize = (12.8, 5.8) if for_paper else (13.2, 6.8)
    fig, axes = plt.subplots(2, 3, figsize=figsize, dpi=220)
    fig.patch.set_facecolor("white")

    for ax, item in zip(axes.flat, items):
        x = np.arange(len(labels))
        vals = item["vals"]
        bars = ax.bar(x, vals, width=0.58, color=COLORS, edgecolor="none", zorder=3)

        ax.set_ylim(*item["ylim"])
        ax.set_title(item["title_zh" if is_zh else "title_en"], fontsize=10.4, fontweight="bold", color="#0f172a", pad=8)
        ax.set_ylabel(item["ylabel_zh" if is_zh else "ylabel_en"], fontsize=8.8, color="#334155")

        xlabels = [
            (lbl + "†" if not for_paper and item["local"] and lbl in ("Trace2Skill", "SkillOpt", "WikiSkill") else lbl)
            for lbl in labels
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.0, color="#334155")
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.get_xticklabels()[-1].set_color("#1d4ed8")

        ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#e2e8f0", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=8.0, colors="#475569")

        ymin, ymax = item["ylim"]
        offset = (ymax - ymin) * 0.025
        for idx, (b, v) in enumerate(zip(bars, vals)):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + offset,
                f"{v:.1f}%",
                ha="center", va="bottom",
                fontsize=8.2,
                fontweight="bold" if idx == len(vals) - 1 else "normal",
                color="#1d4ed8" if idx == len(vals) - 1 else "#334155",
            )

        ax.text(
            0.03, 0.93, item["badge_zh" if is_zh else "badge_en"],
            transform=ax.transAxes, ha="left", va="top",
            fontsize=8.0, fontweight="bold", color=item.get("badge_color", "#1d4ed8"),
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#eff6ff", edgecolor="#bfdbfe", linewidth=0.8),
        )

    if not for_paper:
        if is_zh:
            fig.suptitle(
                r"LayerEvo 在 Qwen3.5-4B Instruct 上的六基准零初始技能自进化对照（$S_0 = \emptyset$ · 相同测试集）",
                fontsize=12.0, fontweight="bold", color="#0f172a", y=0.975,
            )
            fig.text(
                0.5, 0.014,
                r"各基准技能与案例库均从 $S_0 = \emptyset$ 演化；主结果 GRPO 均采用第 3 轮末轮检查点。" + "\n"
                "ALFWorld、SpreadsheetBench 与 LiveMath 基线引自 WikiSkill Table 1；†OfficeQA、DocVQA 与 SearchQA 基线为本地 Qwen3.5-4B 复现（recipe/baselines/）。",
                ha="center", va="bottom", fontsize=7.6, color="#64748b",
            )
        else:
            fig.suptitle(
                "LayerEvo on Qwen3.5-4B Instruct — Zero-Initial-Skill Self-Evolution (S₀ = ∅, Same Test Splits)",
                fontsize=12.4, fontweight="bold", color="#0f172a", y=0.975,
            )
            fig.text(
                0.5, 0.014,
                "Skills and case banks evolve from S₀ = ∅; main GRPO results use final epoch 3.\n"
                "ALFWorld, SpreadsheetBench & LiveMath baselines: WikiSkill Table 1. "
                "†OfficeQA, DocVQA & SearchQA baselines: local Qwen3.5-4B reproductions (recipe/baselines/).",
                ha="center", va="bottom", fontsize=7.6, color="#64748b", style="italic",
            )
        plt.tight_layout(rect=[0.01, 0.055, 0.99, 0.935], h_pad=1.6, w_pad=1.4)
    else:
        plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.99], h_pad=1.35, w_pad=1.25)

    return fig


def main():
    data = json.loads(DATA_JSON.read_text())
    items = build_items(data["results"])

    # GitHub README PNG + SVG (EN + ZH, with title and footnote)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    for lang, out_png, out_svg in (("en", OUT_PNG, OUT_SVG), ("zh", OUT_PNG_ZH, OUT_SVG_ZH)):
        fig = render(items, lang=lang, for_paper=False)
        fig.savefig(out_png, dpi=220, facecolor="white")
        fig.savefig(out_svg, facecolor="white")
        plt.close(fig)
        out_svg.write_text("\n".join(line.rstrip() for line in out_svg.read_text().splitlines()) + "\n")

    # Paper vector PDFs (EN + ZH, clean without redundant suptitle since LaTeX provides caption)
    OUT_PDF_EN.parent.mkdir(parents=True, exist_ok=True)
    for lang, out_pdf in (("en", OUT_PDF_EN), ("zh", OUT_PDF_ZH)):
        fig_p = render(build_items(data["results"], l1_l2_only=True), lang=lang, for_paper=True)
        fig_p.savefig(out_pdf, bbox_inches="tight", facecolor="white")
        plt.close(fig_p)

    print("Saved:", OUT_PNG, OUT_SVG, OUT_PNG_ZH, OUT_SVG_ZH, OUT_PDF_EN, OUT_PDF_ZH)


if __name__ == "__main__":
    main()
