import importlib.util
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / 'runs'


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def score(result, metric, denominator):
    if result is None:
        return '未完成'
    count = result[f'{metric}_passes']
    total = result[denominator]
    return f'{count}/{total}（{100 * count / total:.2f}%）'


def trace2skill_section():
    root = REPO.parent / 'Trace2Skill/outputs/reproduce_qwen35_4b/unified_reactexec_3seeds'
    source = root / 'seed_41/results.json'
    result = read_json(source)
    if result is None:
        raise FileNotFoundError(f'Missing completed unified Trace2Skill results: {source}')
    manifest = read_json(root / 'manifest.json')
    if result['seed'] != 41:
        raise ValueError('Expected the completed seed 41 run')
    labels = [
        ('none', '无技能（统一评测基线）'),
        ('original', 'Trace2Skill 原始人工 xlsx 技能'),
        ('trace2skill_error', 'Trace2Skill ＋Error 演化技能'),
        ('layerevo_l1_frozen', '冻结 LayerEvo L1 技能（10 条规则）'),
    ]
    lines = ['## Trace2Skill 对照', '',
        '采用已完成的 **seed 41 统一协议复现**，覆盖原先误引的早期 Bash 版本结果。', '',
        'Qwen3.5-4B；temperature=1.0、top_p=1.0、thinking 关闭，每次模型输出最多 4096 tokens。'
        '首个文件最多 5 轮决策，生成程序应用于其余用例；四种方法使用同一个原生 react_exec Python kernel 和评分器，输入与技能资源只读、输出可写。', '',
        '| 方法 | Vrf /200 | Soft /2131 | Hard /712 |',
        '|---|---|---|---|']
    rows = []
    for key, label in labels:
        metrics = result['metrics'][key]
        vrf, full = metrics['vrf_counts'], metrics['extended_counts']
        if (vrf['total_instances'], full['total_instances'], full['total_test_cases']) != (200, 712, 2131):
            raise ValueError(f'Incomplete or mismatched Trace2Skill evaluation: {key}')
        counts = {'vrf': vrf['fully_correct_instances'], 'soft': full['passed_test_cases'],
                  'hard': full['fully_correct_instances']}
        totals = {'vrf': 200, 'soft': 2131, 'hard': 712}
        cells = []
        row = {'key': key, 'label': label}
        for metric, count in counts.items():
            rate = count / totals[metric]
            if abs(rate - metrics[metric]) > 1e-12:
                raise ValueError(f'Count/rate mismatch: {key}/{metric}')
            row[metric + '_passes'] = count
            row[metric + '_total'] = totals[metric]
            row[metric + '_percent'] = rate * 100
            cells.append(f'{count}/{totals[metric]}（{rate * 100:.2f}%）')
        rows.append(row)
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    lines += ['',
        '原始技能为未加载已发布大模型演化产物的人工 xlsx 技能；＋Error 技能由 seed 41 的训练轨迹重新演化。'
        'LayerEvo 使用历史冻结的 10 条 L1 规则在相同协议下重新评测，未重新运行 LayerEvo 演化；它与上方 #11 第一次 L1 的 12 条规则不是同一技能产物。', '',
        '仅 seed 41 完成，其他 seed 按要求停止，以上不是三次重复的均值。冻结 LayerEvo L1 在此单次对照中优于无技能基线；'
        'Trace2Skill ＋Error 在测试集上低于无技能基线。不能将这一单次 Qwen3.5-4B 适配复现等同于 Trace2Skill 原论文成绩，或据此声称多 seed 的稳定增益。', '',
        f'结果来源：[seed_41/results.json]({source})；评测协议：[manifest.json]({root / "manifest.json"})。', '']
    return lines, {'source': str(source), 'seed': 41, 'rows': rows, 'result': result,
                   'protocol': manifest, 'completed_seeds': [41], 'scope': 'Unified Python-kernel seed 41 evaluation'}


def selected_comparison(module, trace2skill):
    rows = []
    for arm_id, label in [('1', '无演化基线'), ('2', '只有 L1：冻结基线轨迹'),
                          ('11', '只有 L1：on-policy'), ('4', '只有 L2')]:
        arm = next(arm for arm in module.ARMS if arm[0] == arm_id)
        metrics = module.metrics(arm)
        rows.append({'method': label, 'protocol': 'A：历史', 'source': f'#{arm_id}',
                     'vrf': metrics['vrf'], 'soft': metrics['soft'], 'hard': metrics['hard']})
    for label, directory in [
        ('只有一次 L3', 'spreadsheetbench_l3_only_retest_t1/epoch1'),
        ('L1＋一次 L3', 'spreadsheetbench_exp11_first_l1_then_l3_t1/epoch1'),
    ]:
        vrf = read_json(RUNS / directory / 'vrf_result.json')
        full = read_json(RUNS / directory / 'full_result.json')
        assert vrf['tasks'] == 200 and full['tasks'] == 712 and full['cases'] == 2131
        rows.append({'method': label, 'protocol': 'B：隔离输入', 'source': directory,
                     'vrf': vrf['hard_passes'], 'soft': full['soft_passes'], 'hard': full['hard_passes']})
    for row in trace2skill['rows']:
        if row['key'] == 'layerevo_l1_frozen':
            continue
        rows.append({'method': row['label'], 'protocol': 'C：统一环境，seed 41',
                     'source': trace2skill['source'], 'vrf': row['vrf_passes'],
                     'soft': row['soft_passes'], 'hard': row['hard_passes']})
    lines = ['## 选定方法统一对比', '',
             '| 方法 | 评测协议 | Vrf /200 | Soft /2131 | Hard /712 |',
             '|---|---|---:|---:|---:|']
    for row in rows:
        cells = [f'{row[key]}（{100 * row[key] / total:.2f}%）'
                 for key, total in [('vrf', 200), ('soft', 2131), ('hard', 712)]]
        lines.append(f'| {row["method"]} | {row["protocol"]} | ' + ' | '.join(cells) + ' |')
    lines += ['',
              'A 组 L1/L2 演化温度显式设为 0.2，历史共享输入存在完整性限制；B、C 组评测温度为 1.0、thinking 关闭。'
              'B 组仅 L3 与 L1＋L3 使用各组自身轨迹，分别为 81/63 条样本、6656/7168 token 窗口；不能视为仅改变 L1 的严格消融。'
              'C 组采用同一 Python kernel 与评分器，只完成 seed 41。按要求，此表不列入冻结 LayerEvo L1 同协议重测的 36/279/79 行。', '']
    return lines, rows


def recent_comparisons():
    specs = [
        ('GLM 完整轨迹：直接＋修正', '88 任务 /197 样本', '原始提示词', 'spreadsheetbench_teacher_epoch_series/epochb02e3'),
        ('GLM 完整轨迹：仅直接成功', '74 任务 /167 样本', '原始提示词', 'spreadsheetbench_teacher_direct_success/epochb02e3'),
        ('GLM 完整轨迹：仅修正成功', '14 任务 /39 样本', '原始提示词', 'spreadsheetbench_teacher_repaired_success/epochb02e3'),
        ('无 L 基线', '不训练', '动态轮次提示', 'spreadsheetbench_round_budget_baseline_t1'),
        ('三次 L1：无 L3', '不训练', '动态轮次提示', 'spreadsheetbench_qwenflash_roundbudget_strict5/after_l1x3/baseline'),
        ('Qwen Flash：仅 L3，直接＋修正', '90 任务 /250 样本', '训练、评测均有动态轮次提示', 'spreadsheetbench_qwenflash_roundbudget_strict5/from_zero/epochb02e3'),
        ('Qwen Flash：仅 L3，直接＋修正', '90 任务 /250 样本', '训练有动态提示，评测去掉', 'spreadsheetbench_qwenflash_plain_retest_20261014/l3'),
        ('Qwen Flash：三次 L1＋L3，直接＋修正', '88 任务 /242 样本', '训练有动态提示，评测去掉', 'spreadsheetbench_qwenflash_plain_retest_20261014/l1l3'),
        ('Qwen Flash：仅 L3，仅修正成功', '110 任务 /295 样本', '生成、训练、评测均无动态轮次提示', 'spreadsheetbench_qwenflash_plain_repairedonly_20261014/evaluation/l3'),
        ('Qwen Flash：三次 L1＋L3，仅修正成功', '104 任务 /273 样本', '生成、训练、评测均无动态轮次提示', 'spreadsheetbench_qwenflash_plain_repairedonly_20261014/evaluation/l1l3'),
    ]
    lines = ['## 教师蒸馏与轮次提示：最新完整结果', '',
             '以下全部评测温度 1.0、thinking 关闭。GLM 三组均附加 #11 第一次 L1 规则；Qwen Flash 的 L1 组附加 #11b 三次 L1 规则。数据量是过滤后参与训练的任务数/逐动作样本数。', '',
             '| 实验 | 训练数据 | 轮次提示协议 | Vrf /200 | Soft /2131 | Hard /712 |',
             '|---|---|---|---:|---:|---:|']
    rows = []
    for label, data, prompt, source in specs:
        folder = RUNS / source
        vrf, full = read_json(folder / 'vrf_result.json'), read_json(folder / 'full_result.json')
        for result, tasks in [(vrf, 200), (full, 712)]:
            if result is not None and result['tasks'] != tasks:
                raise ValueError(f'Unexpected task count: {source}')
        if full is not None and full['cases'] != 2131:
            raise ValueError(f'Unexpected case count: {source}')
        rows.append({'experiment': label, 'data': data, 'prompt_protocol': prompt,
                     'source': source, 'vrf': vrf, 'full': full})
        lines.append(f'| {label} | {data} | {prompt} | {score(vrf, "hard", "tasks")} | {score(full, "soft", "cases")} | {score(full, "hard", "tasks")} |')
    lines += ['',
        '- 最新两组均已完成 3 个训练 epoch 和全部评测。仅修正组教师为 Qwen3.8-Flash，学生从原始 Qwen3.5-4B 训练：lr=5e-6，rank=16，alpha=32，dropout=0，有效 batch=16，warmup=0.05，cosine。',
        '- 轨迹生成、修正均最多 5 轮；剔除超过 8192 token 的整条轨迹，失败操作不作为监督目标；保留通过校验的中间操作和最终程序。第二组另有 1 题超出教师接口输入上限，记录为剔除项。',
        '- 直接＋修正与仅修正两批 Qwen Flash 数据重新采样，轮次提示协议也不同，不能把分数差归因于仅改变数据类别。',
        '- 动态提示指每轮追加当前轮次/剩余轮次；原始提示词仍包含总轮数限制。旧模型仅在评测时撤去提示，不等于用无提示数据重新训练。',
        '- 此前无 L 原始提示词基线曾记录 28/253/73，其原运行目录已按要求删除，现仅有历史记录；最新两组均未超过该记录。本轮没有重新测试无 L 或三次 L1 基线，不能作为严格配对增益。',
        '- 已删除的旧 Qwen Flash 实验、不完整的三次 L1＋L3 动态提示评测均不补算为完成成绩。', '']
    return lines, rows


def artifact_inventory():
    import csv

    rows = []
    for path in sorted(RUNS.glob('spreadsheetbench*/**/*_result.json')):
        result = read_json(path)
        if not isinstance(result, dict) or not {'tasks', 'hard_passes'} <= result.keys():
            continue
        if not isinstance(result['tasks'], int) or result['tasks'] <= 0:
            continue
        if not 0 <= result['hard_passes'] <= result['tasks']:
            raise ValueError(f'Invalid hard counts: {path}')
        if result.get('soft_passes') is not None and result.get('cases') is not None:
            if not 0 <= result['soft_passes'] <= result['cases']:
                raise ValueError(f'Invalid soft counts: {path}')
        rows.append({'source': str(path.relative_to(RUNS)), 'suite': path.stem.removesuffix('_result'),
                     'tasks': result['tasks'], 'cases': result.get('cases'),
                     'hard_passes': result['hard_passes'], 'soft_passes': result.get('soft_passes'),
                     'temperature': result.get('temperature'), 'thinking': result.get('thinking'),
                     'legacy_shared_inputs': 'legacy_shared_inputs' in path.parts})
    output = RUNS / 'spreadsheetbench_results_inventory.csv'
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# SpreadsheetBench 结构化评测产物索引', '',
             f'共 {len(rows)} 份带任务数与通过数的评测摘要。按产物路径列出，保留重复存档，不能把行数视为独立实验数。', '',
             '40 题 dev、200 题 Vrf、712 题完整集的分母不同；历史共享输入存档与新隔离输入结果不能直接混比。', '',
             '| 产物路径 | 题数 | Hard 通过 | 用例数 | Soft 通过 |',
             '|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| [{row["source"]}]({row["source"]}) | {row["tasks"]} | {row["hard_passes"]} | {row["cases"] if row["cases"] is not None else "—"} | {row["soft_passes"] if row["soft_passes"] is not None else "—"} |')
    (RUNS / 'spreadsheetbench_results_inventory.md').write_text('\n'.join(lines) + '\n')
    return rows


def main():
    timestamp = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    arms = [
        ('#11 第一次 L1：基线', '无 L3', 'spreadsheetbench_artifact_audit_20261011/baseline'),
        ('＋Qwen 最终成功操作及验证修正', 'Qwen 自身', 'spreadsheetbench_artifact_audit_20261011/final_only'),
        ('＋Qwen 数据超参数搜索 c06', 'Qwen 自身', 'spreadsheetbench_l3_search/epochc06'),
        ('＋GLM/Qwen 混合最终程序 g02', '88 条教师＋39 条 Qwen', 'spreadsheetbench_glm_distillation/epochg02'),
        ('＋纯 GLM 最终程序 t01', '88 条教师，无 Qwen', 'spreadsheetbench_glm_teacher_only_retrain_v1/epocht01'),
    ]
    lines = [
        '# SpreadsheetBench 实验对比', '', f'结果快照：{timestamp}。仅将已完成的评测计入分数。', '',
        '## 评测口径', '',
        '- Vrf：200 道题；完整评测：712 道题、2131 个测试用例。Soft 按用例计，Hard 要求一道题的全部用例通过。',
        '- 最新实验：Qwen3.8-Flash 教师修正成功轨迹蒸馏到 Qwen3.5-4B；仅 L3、三次 L1＋L3 两组，评测温度 1.0、thinking 关闭、隔离输入、无动态轮次提示。',
        '- 进化集 200 题与 Vrf 200 题不重合；完整 712 题包含全部 Vrf。历史 GLM 超参数搜索用 Vrf 选模，另报剩余 512 题；最新 Qwen Flash 两组固定 epoch3，没有据 Vrf 选检查点。',
        '- 历史表的演化温度、评测温度需分别阅读；早期共享工作簿存在输入污染风险，保留历史数字，但严格结论以隔离输入评测为准。', '',
        '## 当前主对比：固定 #11 第一次 L1 后加 L3', '',
        '| 实验 | 训练数据 | Vrf | Soft | Hard |',
        '|---|---|---|---|---|',
    ]
    snapshot = {'generated_at': timestamp, 'main_comparison': [], 'epoch_checkpoints': []}
    for label, data, directory in arms:
        folder = RUNS / directory
        vrf = read_json(folder / 'vrf_result.json')
        full = read_json(folder / 'full_result.json')
        lines.append(f'| {label} | {data} | {score(vrf, "hard", "tasks")} | {score(full, "soft", "cases")} | {score(full, "hard", "tasks")} |')
        snapshot['main_comparison'].append({'experiment': label, 'data': data, 'source': directory, 'vrf': vrf, 'full': full})
    lines += ['', '上述已完成 L3 实验的完整集 Soft、Hard 均低于 L1 基线。混合教师数据的 Vrf 达到 26/200，但完整集未提升，不能据此认定整体有效。', '',
              '## 当前纯教师完整轨迹超参数实验', '',
              '数据为 GLM-5.3 的 88 道任务，构造 197 条样本（109 条有效中间操作＋88 条验证通过的最终程序）。输入保留此前全部操作与工具反馈，失败操作不作为监督目标；教师隐藏 thinking 未保存。窗口 40960，无历史压缩或截断，无 Qwen 样本。', '',
              'LoRA rank 16、alpha 32、dropout 0、warmup 0.05、cosine 衰减；每个分支从原始模型训练 3 个 epoch，保存 3 个检查点，沿用同一优化器与学习率调度。表中 batch 是有效 batch；物理 batch 最多 2，长样本为 1。', '',
              '| 分支 | 学习率 | 有效 batch | epoch 1 Vrf | epoch 2 Vrf | epoch 3 Vrf |',
              '|---|---|---|---|---|---|']
    root = RUNS / 'spreadsheetbench_teacher_epoch_series'
    protocol = read_json(root / 'protocol.json')
    completed = 0
    for branch in protocol['training_branches']:
        cells = []
        for epoch in (1, 2, 3):
            name = f'{branch["id"]}e{epoch}'
            result = read_json(root / f'epoch{name}' / 'vrf_result.json')
            conv = REPO / f'.external/SpreadsheetBench/inference/outputs/conv_multi_react_exec_q-glm-series-{name}-vrf-t1.jsonl'
            progress = None
            if result is not None:
                completed += 1
                cells.append(score(result, 'hard', 'tasks'))
            elif conv.exists():
                with conv.open() as handle:
                    progress = sum(1 for line in handle if line.strip())
                cells.append(f'轨迹完成 {progress}/200；分数待完成')
            else:
                cells.append('待评测')
            snapshot['epoch_checkpoints'].append({'checkpoint': name, 'lr': branch['lr'], 'effective_batch': branch['effective_batch'], 'result': result, 'trajectory_rows': progress})
        lines.append(f'| {branch["id"]} | {branch["lr"]:g} | {branch["effective_batch"]} | ' + ' | '.join(cells) + ' |')
    lines += ['', f'已完成 {completed}/15 个检查点的 Vrf 评测。训练已全部完成；完整 712 题及独立 512 题结果以对应产物为准。', '']
    for filename in ('selection_vrf200.json', 'full512_comparison.json'):
        result = read_json(root / filename)
        snapshot[filename.removesuffix('.json')] = result
        if result is not None and filename == 'selection_vrf200.json':
            selected = result['selected']
            lines += ['', f'选中 {selected["candidate"]}，Vrf={selected["vrf_passes"]}/200；15 个候选的成绩已完整列于上表。', '']
        elif result is not None:
            lines += ['### 不参与本次选模的 512 题', '', '| 模型 | Soft /1532 | Hard /512 |', '|---|---:|---:|']
            for label, row in [('L1 基线', result['baseline']), ('GLM 完整轨迹，Vrf 选中检查点', result['candidate'])]:
                lines.append(f'| {label} | {score(row, "soft", "cases")} | {score(row, "hard", "tasks")} |')
            for folder, key, label in [('spreadsheetbench_teacher_direct_success', 'direct_success', 'GLM 仅直接成功'), ('spreadsheetbench_teacher_repaired_success', 'repaired_success', 'GLM 仅修正成功')]:
                detail = read_json(RUNS / folder / 'full512_comparison.json')
                if detail is not None:
                    row = detail[key]
                    lines.append(f'| {label} | {score(row, "soft", "cases")} | {score(row, "hard", "tasks")} |')
            lines += ['']
    spec = importlib.util.spec_from_file_location('historical_export', RUNS / 'export_results.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    historical = (RUNS / 'results_export.md').read_text().split('## L3 实验补充对比', 1)[0]
    historical = historical.split('\n', 1)[1].strip()
    trace_lines, trace2skill = trace2skill_section()
    snapshot['trace2skill'] = trace2skill
    selected_lines, selected_rows = selected_comparison(module, trace2skill)
    snapshot['selected_comparison'] = selected_rows
    recent_lines, recent_rows = recent_comparisons()
    snapshot['recent_comparisons'] = recent_rows
    snapshot['artifact_inventory'] = artifact_inventory()
    index = lines.index('## 当前主对比：固定 #11 第一次 L1 后加 L3')
    lines[index:index] = recent_lines + selected_lines
    dev_paths = sorted(RUNS.glob('spreadsheetbench*/**/dev_result.json'))
    lines += ['## 早期 40 题内部筛选（历史记录）', '', '这些内部筛选分数不是 Vrf 200 或完整 712 题成绩，不能与主表混用。f01～f06 属于早期方案探索，后续 b01～b05 才是保存各 epoch 检查点的系列。', '', '| 配置产物 | Hard /题数 | Soft /用例数 |', '|---|---:|---:|']
    for path in dev_paths:
        result = read_json(path)
        if result is not None and 'hard_passes' in result:
            lines.append(f'| {path.parent.relative_to(RUNS)} | {score(result, "hard", "tasks")} | {score(result, "soft", "cases")} |')
    lines += ['', '逐份产物见 [完整评测索引](spreadsheetbench_results_inventory.md)，可下载 [CSV](spreadsheetbench_results_inventory.csv)。索引包括重复存档，不代表独立实验数量。', '']
    lines += trace_lines
    lines += ['## 历史实验：来自 results_export.md', '',
              '以下并入原有历史基线、L1/L2、冻结轨迹与重新采样策略，以及温度对照。历史结果及统计检验保留原口径，输入审计限制仍适用。原文件：[results_export.md](results_export.md)。', '',
              historical, '',
              module.l3_comparison_markdown(), '',
              '历史补充表包含共享输入阶段及不同温度的实验，不能全部与当前主对比直接混算。DeepSeek 教师实验已放弃，只保留历史结果。', '',
              '## 结果来源', '',
              '当前主对比和检查点分数读取各运行目录的 `vrf_result.json`、`full_result.json`；未完成检查点仅统计轨迹行数，不据部分轨迹计算最终准确率。', '',
              '运行 `python benchmarks/spreadsheetbench/summarize_experiments.py` 可更新此文件及同名 JSON 结果快照。', '']
    output = RUNS / 'spreadsheetbench_comparison.md'
    output.write_text('\n'.join(lines))
    output.with_suffix('.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + '\n')
    print(f'{output}\nCompleted Vrf checkpoints: {completed}/15')


if __name__ == '__main__':
    main()
