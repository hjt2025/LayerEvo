"""Regenerate the recall-difference plot from the manuscript's result table."""

from pathlib import Path
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
# Embed TrueType CJK fonts so both PDF and browser viewers render the same glyphs.
for font_path in (PAPER / "figures" / "fonts").glob("figure_zh_*.ttf"):
    font_manager.fontManager.addfont(font_path)

BENCHMARKS = ("ALFWorld", "Spreadsheet", "LiveMath", "DocVQA", "OfficeQA", "SearchQA")
COLUMNS = ("L1", "Static", "Dynamic", "Static + Contrastive", "Dynamic + Contrastive")


def parse_score(cell):
    value = cell.split("%", 1)[0].replace("\\\\", "").strip()
    value = re.sub(r"\\textbf\{([^{}]+)\}", r"\1", value)
    if value in {"", "--", "NA", "N/A", "TBD"}:
        return np.nan
    if not re.fullmatch(r"\d+(?:\.\d+)?", value):
        raise ValueError(f"Unsupported score cell: {cell!r}")
    score = float(value)
    if not 0 <= score <= 100:
        raise ValueError(f"Score outside the percentage scale: {score}")
    return score


def json_values(array):
    return [[round(float(value), 2) if np.isfinite(value) else None for value in row]
            for row in array]


def build():
    source = (PAPER / "main.tex").read_text()
    tables = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", source, re.S)
    table = next(t for t in tables if r"\label{tab:l2_ablation}" in t)
    rows = {}
    for line in table.splitlines():
        cells = line.split("&")
        label = re.sub(r"\$\^\{?\\(?:ddagger|dagger)\}?\$$", "", cells[0].strip())
        if label not in BENCHMARKS:
            continue
        if len(cells) != len(COLUMNS) + 1 or label in rows:
            raise ValueError(f"Malformed or duplicate benchmark row: {line}")
        rows[label] = [parse_score(cell) for cell in cells[1:]]
    if set(rows) != set(BENCHMARKS):
        raise ValueError(f"Expected all six benchmark rows; missing {set(BENCHMARKS) - set(rows)}")
    labels = list(BENCHMARKS)
    scores = np.array([rows[label] for label in labels], dtype=float)
    delta = scores[:, 1:] - scores[:, :1]
    output = PAPER / "figures/out"
    output.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "zh"):
        is_zh = lang == "zh"
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["LayerEvo Figure", "Noto Sans CJK SC", "DejaVu Sans"] if is_zh else ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 9,
            "pdf.fonttype": 42,
        })
        fig, ax = plt.subplots(figsize=(3.35, 2.45))
        cmap = plt.get_cmap("RdBu").copy()
        cmap.set_bad("#eef0f2")
        finite = delta[np.isfinite(delta)]
        limit = max(16.0, float(np.ceil(np.max(np.abs(finite))))) if finite.size else 16.0
        ax.imshow(np.ma.masked_invalid(delta), cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        xlabels = ["静态", "动态", "静态对比", "动态对比"] if is_zh else ["Static", "Dynamic", "Static +\nContr.", "Dynamic +\nContr."]
        ax.set_xticks(range(4), xlabels)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(axis="both", length=0, pad=5)
        for i in range(len(labels)):
            for j in range(delta.shape[1]):
                if not np.isfinite(delta[i, j]):
                    continue
                ax.text(j, i, f"{delta[i, j]:+.2f}", ha="center", va="center",
                        color="white" if abs(delta[i, j]) > 0.60 * limit else "#172b3a", fontsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-0.5, delta.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", length=0)
        title = "加入检索后相对 L1 的分差" if is_zh else "Change from L1 (score points)"
        ax.set_title(title, fontsize=9, pad=9)
        fig.tight_layout(pad=0.45)
        stem = "recall_deltas_zh" if is_zh else "recall_deltas"
        fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(output / f"{stem}.png", dpi=240, bbox_inches="tight")
        plt.close(fig)
    (output / "recall_deltas.json").write_text(json.dumps({
        "source": "main.tex:tab:l2_ablation", "benchmarks": labels,
        "columns": list(COLUMNS),
        "scores": json_values(scores), "delta_from_L1": json_values(delta),
        "missing_value": None,
        "scope": "All six zero-initial-skill benchmarks (S0=empty); ALFWorld L1..S+C from matched BoWen v2.x suite, D+C from local v3.",
    }, indent=2, allow_nan=False))
    print("Generated six-benchmark zero-initial-skill recall-difference figures (EN + ZH).")


if __name__ == "__main__":
    build()
