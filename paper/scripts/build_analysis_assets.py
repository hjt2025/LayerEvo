"""Regenerate the recall-difference plot from the manuscript's result table."""

from pathlib import Path
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]


def build():
    source = (PAPER / "main.tex").read_text()
    tables = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", source, re.S)
    table = next(t for t in tables if r"\label{tab:l2_ablation}" in t)
    labels, scores = [], []
    for line in table.splitlines():
        if not any(line.strip().startswith(n) for n in ["Spreadsheet", "LiveMath", "DocVQA", "OfficeQA", "SearchQA"]):
            continue
        cells = line.split("&")
        if len(cells) != 5:
            continue
        labels.append(cells[0].strip())
        scores.append([float(re.search(r"\d+\.\d+", v).group()) for v in cells[1:]])
    assert len(labels) == 5
    scores = np.array(scores)
    delta = scores[:, 1:] - scores[:, :1]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    ax.imshow(delta, cmap="RdBu", vmin=-16, vmax=16, aspect="auto")
    ax.set_xticks(range(3), ["Static", "Dynamic", "Static+Contr."])
    ax.set_yticks(range(5), labels)
    ax.tick_params(axis="both", length=0, pad=5)
    for i in range(5):
        for j in range(3):
            ax.text(j, i, f"{delta[i, j]:+.2f}", ha="center", va="center",
                    color="white" if abs(delta[i, j]) > 9 else "#172b3a", fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.set_title("Change from L1 (score points)", fontsize=9, pad=10)
    fig.tight_layout(pad=0.5)
    output = PAPER / "figures/out"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "recall_deltas.pdf", bbox_inches="tight")
    fig.savefig(output / "recall_deltas.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    (output / "recall_deltas.json").write_text(json.dumps({
        "source": "main.tex:tab:l2_ablation", "benchmarks": labels,
        "columns": ["L1", "Static", "Dynamic", "Static + Contrastive"],
        "scores": scores.tolist(), "delta_from_L1": np.round(delta, 2).tolist(),
    }, indent=2))
    print("Generated recall-difference figure from the manuscript table.")


if __name__ == "__main__":
    build()
