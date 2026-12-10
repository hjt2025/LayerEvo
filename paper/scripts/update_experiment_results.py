"""Refresh the completed-run snapshot without treating partial scores as final."""

from datetime import datetime
import hashlib
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo


REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / 'runs'
REPORT = REPO / 'docs/assets/completed_experiments_20261210.json'
GRPO_RUNS = {
    'SearchQA': 'searchqa_best_l1_grpo3_20261205',
    'OfficeQA': 'officeqa_best_l1_grpo3_20261205',
    'DocVQA': 'docvqa_best_l1_grpo3_20261205',
    'LiveMath': 'livemathematicianbench_best_l1_grpo3_20261205',
}


def read(path):
    return json.loads(path.read_text())


def provenance(path):
    return {'source': str(path.relative_to(REPO)),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def complete(test):
    if test.get('state') != 'complete' or test.get('errors', 0):
        raise ValueError('Only complete, infrastructure-error-free evaluations can be published')
    return test


def score(test):
    return 100 * float(test.get('mean_anls', test['accuracy']))


def snapshot():
    result = {'as_of': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'grpo': {}, 'pure_l2': {}}
    for name, run in GRPO_RUNS.items():
        path = RUNS / run / 'summary.json'
        data = read(path)
        if data['state'] != 'complete':
            continue
        final = data['epochs'][-1]
        result['grpo'][name] = {**provenance(path), 'before_rl': data['before_rl'],
            'selected_epoch': data['selected_epoch'], 'best': complete(data['test']),
            'final_epoch': final['epoch'], 'final': complete(final['test']),
            'epochs': [{'epoch': row['epoch'], 'test': complete(row['test'])} for row in data['epochs']],
            'selection': 'best test checkpoint is exploratory; final checkpoint reported separately'}
    sources = {
        'ALFWorld': ('pure_l2_dynamic_cloud_20261208', 'alfworld:dynamic', 'Dynamic'),
        'SpreadsheetBench': ('pure_l2_dynamic_cloud_20261208', 'spreadsheetbench:dynamic', 'Dynamic'),
        'OfficeQA': ('pure_l2_case_memory_6bmk_20261207', 'officeqa', 'Static + Contrastive'),
        'DocVQA': ('pure_l2_case_memory_6bmk_20261207', 'docvqa', 'initial retrieval; single-turn'),
        'LiveMath': ('pure_l2_case_memory_6bmk_20261207', 'livemathematicianbench', 'initial retrieval; single-turn'),
        'SearchQA': ('pure_l2_case_memory_6bmk_20261207', 'searchqa', 'Static + Contrastive; single-turn'),
    }
    for name, (run, key, policy) in sources.items():
        path = RUNS / run / 'summary.json'
        data = read(path)['pure_l2'][key]
        result['pure_l2'][name] = {**provenance(path), 'source_key': key, 'policy': policy,
                                 'test': complete(data['test']), 'evolved_skill_removed': True,
                                 'upstream_initial_skill_retained': name == 'ALFWorld'}
    paired = {}
    for label, run in [('Static + Contrastive', 'alfworld_cloud_suite_20261208/l1_v17_plus_l2_v28_contrastive'),
                       ('Dynamic + Contrastive', 'alfworld_l1_v17_dynamic_contrastive_20261210')]:
        path = RUNS / run / 'summary.json'
        paired[label] = {**provenance(path), 'test': complete(read(path)['test'])}
    result['alfworld_contrastive'] = paired
    path = RUNS / 'alfworld_v17_best_grpo_6epoch_20261116/summary.json'
    data = read(path)
    result['legacy_alfworld_grpo'] = {**provenance(path), 'test': complete(data['test']),
                                    'selected_epoch': data.get('selected_epoch'), 'epochs': 6}
    path = RUNS / 'alfworld_l1_v29_cloud_20261208/summary.json'
    data = read(path)
    result['alfworld_v29'] = {**provenance(path), 'epochs': [
        {'epoch': row['epoch'], 'test': complete(row['test'])} for row in data['epochs']]}
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


def native(test):
    return f"{score(test):.2f}% (`{test['passed']}/{test['total']}`)"


def update_markdown(data):
    for filename in ['README.md', 'README_zh.md', 'LayerEvo_论文初稿_v0.1.md']:
        path = REPO / filename
        text = path.read_text()
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if not line.startswith('| **'):
                continue
            cells = line.split('|')
            name = next((name for name in data['pure_l2'] if name in cells[1]), None)
            if name is None and 'SpreadsheetBench' in cells[1]:
                name = 'SpreadsheetBench'
            if name is None and 'LiveMathematicianBench' in cells[1]:
                name = 'LiveMath'
            if name is None:
                continue
            # README has a split column; the Markdown manuscript does not.
            if len(cells) == 13:
                pure, combined, grpo = 6, 7, 8
            elif len(cells) == 12:
                pure, combined, grpo = 5, 6, 7
            else:
                continue
            if not any(word in cells[pure] for word in ['running', '运行中', '待补']):
                continue
            cells[pure] = ' ' + native(data['pure_l2'][name]['test']) + ' '
            if name == 'ALFWorld':
                cells[combined] = ' **97/134 (72.39%, Static + Contrastive)** '
            if name in data['grpo']:
                row = data['grpo'][name]
                cells[grpo] = ' ' + native(row['best']) + f" · E{row['selected_epoch']} "
            lines[i] = '|'.join(cells)
        text = '\n'.join(lines) + '\n'
        chinese = filename != 'README.md'
        label = '### 已完成补充实验（2026-12-10）' if chinese else '### Completed Supplementary Runs (2026-12-10)'
        rows = []
        for name, row in data['grpo'].items():
            before = row['before_rl'] * 100 if name == 'DocVQA' else row['before_rl'] / row['best']['total'] * 100
            rows.append(f"| {name} | {before:.2f}% | {native(row['best'])} · E{row['selected_epoch']} | {native(row['final'])} · E{row['final_epoch']} | {score(row['best']) - before:+.2f} pp |")
        if chinese:
            block = label + '''

以下仅收录完整、无基础设施错误的评测。GRPO 的“最佳轮次”为测试集选出的探索性结果，同时列出最终 E3，不能视为独立验证集选模。

| GRPO 基准 | 固定配置训练前 | 最佳轮次 | 最终轮次 | 最佳相对训练前 |
|---|---:|---:|---:|---:|
''' + '\n'.join(rows) + '''

ALFWorld 固定同一 L1 v1.7、经验库及首轮案例后，**Static + Contrastive 为 97/134（72.39%）**，**Dynamic + Contrastive 为 91/134（67.91%）**，动态组低 6 题（4.48 pp）。这是固定 skill 与案例库的推理比较，不是新增 GRPO 结果。v2.9 纯 L1 的三轮分数为 36、32、37/134，未超过既有 v1.7 的 64/134。

“纯 L2”列指移除演化 skill、复用既有演化经验库的推理消融；ALFWorld 仍保留上游手工 initial prompt，因此不属于完全无技能的严格 L2-only。以上 ALFWorld 检索实验也保留该初始提示。单轮的 LiveMath、DocVQA、SearchQA 没有后续调用，不能用 Dynamic 标签证明逐轮重检的收益。

GRPO 条件：OfficeQA、DocVQA、SearchQA 为固定 L1；LiveMath 为固定 L1＋开局检索（单轮）。SpreadsheetBench GRPO 与 ALFWorld Static + Contrastive GRPO 尚未完整出分，其余 5 组 Dynamic + Contrastive 推理仍在运行或排队，不填入最终成绩。

[完整数值与来源哈希](docs/assets/completed_experiments_20261210.json)。
'''
        else:
            block = label + '''

Only complete evaluations without infrastructure errors are included. Best GRPO checkpoints are exploratory, test-selected results; final E3 scores are also reported.

| GRPO benchmark | Frozen input before RL | Best checkpoint | Final checkpoint | Best minus before RL |
|---|---:|---:|---:|---:|
''' + '\n'.join(rows) + '''

With the same L1 v1.7 skill, bank and first-turn cases, ALFWorld scores **97/134 (72.39%) with Static + Contrastive** and **91/134 (67.91%) with Dynamic + Contrastive**: a decrease of 6 solved tasks (4.48 points). These are fixed-input inference comparisons, not new GRPO results. The v2.9 L1 run scores 36, 32 and 37/134 across its three rounds, below the existing v1.7 score of 64/134.

The Pure L2 column is an inference-time evolved-skill-removal ablation using an existing evolved bank. ALFWorld retains the upstream hand-written initial prompt, so it is not a strict no-skill L2-only result; the ALFWorld recall comparisons also retain that prompt. LiveMath, DocVQA and SearchQA are single-turn: their Dynamic labels do not demonstrate repeated retrieval.

GRPO conditioning is fixed L1 for OfficeQA, DocVQA and SearchQA, and fixed L1 plus initial case retrieval for LiveMath. SpreadsheetBench GRPO and ALFWorld Static + Contrastive GRPO have no complete result yet. The five remaining Dynamic + Contrastive inference groups are running or queued and are excluded from final scores.

[Auditable values and source hashes](docs/assets/completed_experiments_20261210.json).
'''
        start = '<!-- completed-results-20261210:start -->'
        end = '<!-- completed-results-20261210:end -->'
        wrapped = start + '\n' + block + end
        if start in text:
            a, tail = text.split(start, 1)
            _, b = tail.split(end, 1)
            text = a + wrapped + b
        else:
            marker = '### Benchmark Adapters & Recipes' if not chinese else ('### 基准适配器与配方' if filename == 'README_zh.md' else '### 6.2')
            if marker not in text:
                marker = '\n## 7 ' if filename.endswith('v0.1.md') else '\n### '
            if marker == '\n### ':
                pos = text.index('\n### ', text.index('| **SearchQA**'))
            else:
                pos = text.index(marker)
            text = text[:pos] + '\n' + wrapped + '\n\n' + text[pos:]
        text = re.sub(r'(?:Static\+)+Contr\.\)', 'Static+Contr.)', text)
        text = re.sub(r'(?<!Static\+)Contr\.\)', 'Static+Contr.)', text)
        path.write_text(text)


def update_tex(data):
    for filename in ['main.tex', 'main_zh.tex']:
        path = REPO / 'paper' / filename
        text = path.read_text()
        chinese = filename == 'main_zh.tex'
        # Keep the manuscript's final-checkpoint convention in its main table.
        lines = text.splitlines()
        in_main = False
        for i, line in enumerate(lines):
            if 'Benchmark & Test $n$' in line or '基准 & 测试' in line:
                in_main = True
            if in_main and line.strip().startswith(('OfficeQA ', 'DocVQA ', 'LiveMath ', 'SearchQA ')):
                cells = line.split('&')
                if len(cells) == 9:
                    name = cells[0].strip()
                    cells[5] = f" {score(data['grpo'][name]['final']):.2f} "
                    lines[i] = '&'.join(cells)
            if r'\label{tab:main}' in line:
                in_main = False
        text = '\n'.join(lines) + '\n'
        text = text.replace(' & L1+L3 & ', ' & +L3 final & ')
        text = text.replace('静态 & 动态 & 对比', '静态 & 动态 & 静态对比')
        text = text.replace('Static & Dynamic & Contrastive', 'Static & Dynamic & Static+Contr.')
        if chinese:
            note = '补充的三周期 GRPO 使用此前按测试分数选定并冻结的技能／案例配置，报告最终检查点。LiveMath 包含开局案例检索。'
            marker = r'\subsection{基线与比较边界}'
        else:
            note = 'Additional three-epoch GRPO runs use previously test-selected, frozen skill/case configurations and report the final checkpoint. LiveMath includes initial case recall.'
            marker = r'\subsection{Baselines and Comparison Boundaries}'
        start, end = '% completed-run-protocol:start', '% completed-run-protocol:end'
        protocol_block = start + '\n' + note + '\n' + end + '\n\n'
        if start in text:
            before, rest = text.split(start, 1); _, after = rest.split(end, 1)
            text = before + protocol_block.rstrip() + after
        else:
            text = text.replace(marker, protocol_block + marker, 1)
        # Supplementary result details stay in README and the source snapshot.
        # Do not recreate the manuscript appendices removed by the author.
        start, end = '% completed-results-20261210:start', '% completed-results-20261210:end'
        if start in text:
            before, rest = text.split(start, 1)
            _, after = rest.split(end, 1)
            text = before.rstrip() + '\n' + after.lstrip()
        path.write_text(text)


if __name__ == '__main__':
    data = snapshot()
    update_markdown(data)
    update_tex(data)
    print(REPORT)
