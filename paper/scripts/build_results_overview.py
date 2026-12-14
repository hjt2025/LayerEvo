"""Render the public six-benchmark score summary from its single JSON source."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def build():
    repo = Path(__file__).resolve().parents[2]
    data = json.loads((repo / 'reports/results_20261214.json').read_text())
    labels = ['ALFWorld', 'SpreadsheetBench', 'OfficeQA', 'DocVQA (ANLS)', 'LiveMath', 'SearchQA (EM)']
    rows = [data['results'][name] for name in data['benchmark_order']]
    settings = [('No skill', '#b6bdc9', 'no_skill'), ('L1', '#7aa9d1', 'L1'),
                ('L1 + L2', '#dfab5b', 'L1_L2'), ('+L3 GRPO', '#449b83', 'L3')]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(rows))
    for i, (label, color, key) in enumerate(settings):
        values = [row[key]['score'] if key == 'L3' else row[key] for row in rows]
        positions = x + (i - 1.5) * .19
        ax.bar(positions, values, width=.18, label=label, color=color)
        for position, value in zip(positions, values):
            ax.text(position, value + 1, f'{value:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Native score (0–100)')
    ax.set_title('LayerEvo: highest observed scores across completed configurations', pad=15)
    ax.legend(ncol=4, frameon=False, loc='upper left')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.18)
    fig.text(.08, .025, 'Configurations and execution settings differ; columns are descriptive summaries, not matched additive ablations.', fontsize=9, color='#444444')
    fig.tight_layout(rect=[0, .06, 1, 1])
    output = repo / 'docs/assets/qwen35_4b_benchmarks'
    fig.savefig(output.with_suffix('.png'), dpi=180)
    fig.savefig(output.with_suffix('.svg'))
    svg = output.with_suffix('.svg')
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    plt.close(fig)


if __name__ == '__main__':
    build()
