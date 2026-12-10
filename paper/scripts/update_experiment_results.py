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
            note = ('2026 年 12 月 10 日补充的三周期 GRPO 使用此前已选出的固定 skill／案例配置。'
                    '主表新增 L3 数字采用最终 E3；附录~\\ref{app:completed-runs} 同时列出测试集选出的最佳轮次，'
                    '后者是探索性结果，不属于独立验证集选模。LiveMath 的输入含开局案例，不能归为纯 L1+L3。')
            marker = r'\subsection{基线与比较边界}'
        else:
            note = ('The supplementary three-epoch GRPO runs completed on 10 December 2026 freeze previously selected '
                    'skill/case configurations. New L3 entries in the main table use final E3; '
                    'Appendix~\\ref{app:completed-runs} also reports the exploratory, test-selected best checkpoint. '
                    'LiveMath conditions on initial cases and is not a pure L1+L3 run.')
            marker = r'\subsection{Baselines and Comparison Boundaries}'
        start, end = '% completed-run-protocol:start', '% completed-run-protocol:end'
        protocol_block = start + '\n' + note + '\n' + end + '\n\n'
        if start in text:
            before, rest = text.split(start, 1); _, after = rest.split(end, 1)
            text = before + protocol_block.rstrip() + after
        else:
            text = text.replace(marker, protocol_block + marker, 1)
        rows = []
        for name, row in data['grpo'].items():
            before = row['before_rl'] * 100 if name == 'DocVQA' else row['before_rl'] / row['best']['total'] * 100
            rows.append(f"{name} & {before:.2f} & {score(row['best']):.2f} & {row['selected_epoch']} & {score(row['final']):.2f} & {row['final']['passed']}/{row['final']['total']} " + r'\\')
        if chinese:
            heading = r'\section{已完成的补充实验（2026-12-10）}'
            intro = ('这里只收录完整且无基础设施错误的评测，保留原始测试划分与原生指标。'
                     'OfficeQA 与 LiveMath 的最佳 GRPO 检查点仍低于其训练前固定配置；'
                     'DocVQA 的最佳提升仅为约 0.05 个 ANLS 百分点，最终 E3 低于训练前。'
                     'SearchQA 的最终 E3 从 933 提高至 940/1400（约 0.50 个百分点）。')
            header = r'基准 & 训练前 & 最佳 & 轮次 & 最终 E3 & 最终精确数 \\'
            caption = ('三周期 GRPO：最佳检查点由测试分数选出，属于探索性汇总；主表采用最终 E3。'
                       'DocVQA 的分数为 mean ANLS，精确数是硬匹配数，两者不能互换。'
                       'LiveMath 含冻结的开局案例，其余三组不含 L2 检索。')
            comparison = ('固定同一 ALFWorld L1 v1.7、案例库与首轮案例后，Static + Contrastive 为 '
                          '97/134（72.39\\%），Dynamic + Contrastive 为 91/134（67.91\\%），'
                          '动态版本低 6 题（4.48 个百分点）。两组均无基础设施错误，均保留上游初始提示。'
                          '这是一组固定输入的推理对照，不是额外的 GRPO 结果。'
                          'v2.9 纯 L1 三轮分别为 36、32、37/134，未超过已有 v1.7 的 64/134。')
            ablation_intro = ('移除演化 skill、复用既有演化经验库的推理消融已完成：'
                              'ALFWorld 93/134（69.40\\%）、SpreadsheetBench 66/280（23.57\\%）、'
                              'OfficeQA 23/172（13.37\\%）、DocVQA 87.94\\% ANLS（303/374 硬匹配）、'
                              'LiveMath 35/125（28.00\\%）、SearchQA 891/1400（63.64\\%）。'
                              'ALFWorld 仍保留手工 initial prompt，因此不能称为严格无技能 L2-only；'
                              '上述案例库也不是从无经验条件重新建立。')
            pending = ('ALFWorld Static + Contrastive GRPO、SpreadsheetBench GRPO 与其余五组 '
                       'Dynamic + Contrastive 推理尚无完整结果，未填入最终分数。')
        else:
            heading = r'\section{Completed Supplementary Runs (10 December 2026)}'
            intro = ('Only complete evaluations without infrastructure errors are included. Original test splits '
                     'and native metrics are retained. Even the best GRPO checkpoint remains below its frozen input '
                     'on OfficeQA and LiveMath. DocVQA improves by only about 0.05 ANLS points at its best checkpoint, '
                     'while final E3 is below its input. SearchQA final E3 rises from 933 to 940/1400 (0.50 points).')
            header = r'Benchmark & Before RL & Best & Epoch & Final E3 & Final exact \\'
            caption = ('Completed three-epoch GRPO runs. Best checkpoints are exploratory and test-selected; '
                       'the main table uses final E3. DocVQA scores are mean ANLS, while its exact count is hard EM. '
                       'LiveMath includes frozen initial cases; the other three runs have no L2 retrieval.')
            comparison = ('With the same ALFWorld L1 v1.7 skill, case bank and first-turn cases, '
                          'Static + Contrastive scores 97/134 (72.39\\%) and Dynamic + Contrastive scores '
                          '91/134 (67.91\\%), a decrease of six successes (4.48 points). Both have zero '
                          'infrastructure errors and retain the upstream initial prompt. This controlled '
                          'inference comparison is not an additional GRPO result. The v2.9 L1 run scores '
                          '36, 32 and 37/134 across its three rounds, below the existing v1.7 score of 64/134.')
            ablation_intro = ('Inference ablations removing the evolved skill while reusing an existing evolved '
                              'bank are complete: ALFWorld 93/134 (69.40\\%), SpreadsheetBench 66/280 (23.57\\%), '
                              'OfficeQA 23/172 (13.37\\%), DocVQA 87.94\\% ANLS (303/374 hard matches), '
                              'LiveMath 35/125 (28.00\\%), and SearchQA 891/1400 (63.64\\%). '
                              'ALFWorld retains the hand-written initial prompt, so this is not strict '
                              'no-skill L2-only; the reused banks are also not learned from a no-experience condition.')
            pending = ('ALFWorld Static + Contrastive GRPO, SpreadsheetBench GRPO, and the remaining five '
                       'Dynamic + Contrastive inference groups have no complete results and are excluded from final scores.')
        block = heading + '\n' + r'\label{app:completed-runs}' + '\n' + intro + '\n\n'
        block += '\\begin{table*}[t]\n\\centering\n\\small\n\\begin{tabular}{lrrrrr}\n\\toprule\n'
        block += header + '\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n'
        block += '\\caption{' + caption + '}\n\\label{tab:completed-grpo}\n\\end{table*}\n\n'
        block += comparison + '\n\n' + ablation_intro + '\n\n' + pending + '\n'
        block += '\\par\\noindent Source snapshot: \\path{docs/assets/completed_experiments_20261210.json}.\n'
        start, end = '% completed-results-20261210:start', '% completed-results-20261210:end'
        wrapped = start + '\n' + block + end + '\n'
        if start in text:
            before, rest = text.split(start, 1); _, after = rest.split(end, 1)
            text = before + wrapped.rstrip() + after
        else:
            text = text.replace(r'\end{document}', wrapped + r'\end{document}')
        path.write_text(text)


if __name__ == '__main__':
    data = snapshot()
    update_markdown(data)
    update_tex(data)
    print(REPORT)
