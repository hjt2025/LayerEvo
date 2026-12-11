"""Publish completed Dec 11 evaluations with source hashes and separate protocols."""
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'docs/assets/completed_experiments_20261211.json'
NAMES = {'alfworld': 'ALFWorld', 'spreadsheetbench': 'SpreadsheetBench', 'officeqa': 'OfficeQA',
         'docvqa': 'DocVQA', 'livemathematicianbench': 'LiveMath', 'searchqa': 'SearchQA'}


def read(path): return json.loads(path.read_text())
def source(path): return {'source': str(path.relative_to(ROOT)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
def metric(test): return 100 * test.get('mean_anls', test['accuracy'])
def verified(test):
    if test.get('state') != 'complete' or test.get('errors', 0):
        raise ValueError('Only complete, error-free scores may be published')
    return test


def collect():
    data = {'as_of': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'contrastive': {}, 'v3': {},
            'excluded': {'alfworld_v3_original': 'all L1 updates skipped due to native-action parser; replaced by isolated corrected rerun'},
            'grpo_status': 'paused by user; no new complete SpreadsheetBench or ALFWorld L1+L2 GRPO scores'}
    runs = ROOT / 'runs'
    for key, label in NAMES.items():
        path = (runs / 'alfworld_l1_v17_dynamic_contrastive_20261210/summary.json' if key == 'alfworld'
                else runs / 'dynamic_contrastive_6bmk_cloud_20261210' / key / 'summary.json')
        d = read(path)
        record = {**source(path), 'dynamic': verified(d['test']),
                  'effective_timing': 'initial-only' if key in {'docvqa','livemathematicianbench','searchqa'} else 'per-turn'}
        if key == 'alfworld':
            static = runs / 'alfworld_cloud_suite_20261208/l1_v17_plus_l2_v28_contrastive/summary.json'
            record.update(static_source=source(static), static=verified(read(static)['test']))
        else:
            static = path.parent / 'source_spec.json'
            record.update(static_source=source(static), static=verified(read(static)['test']))
        data['contrastive'][label] = record
        folder = (runs / 'v3_alfworld_repaired_20261211/alfworld' if key == 'alfworld'
                  else runs / 'v3_six_benchmarks_20261210' / key)
        status = read(folder / 'status.json')
        item = {'status_at_collection': status, 'epochs': []}
        for e in [1, 2, 3]:
            p = folder / f'epoch{e:02d}/result.json'
            if not p.exists(): continue
            d = read(p)
            if key == 'alfworld' and not d['state']['skills'].strip():
                raise ValueError('Do not publish empty-L1 ALFWorld as v3')
            item['epochs'].append({**source(p), 'epoch': e, 'test': verified(d['test']) if d['test'] else None,
                                   'skill_characters': len(d['state']['skills'])})
        data['v3'][label] = item
    retry = runs / 'alfworld_cloud_suite_20261208/l1_v17_plus_l2_v271_dynamic/test/summary.json'
    data['alfworld_dynamic_ungated'] = {**source(retry), 'test': verified(read(retry)),
        'infrastructure_retry': 'two user-authorized failed episodes retried; 132 valid original task outcomes retained'}
    static = runs / 'alfworld_cloud_suite_20261208/l1_v17_plus_l2_v27_static/summary.json'
    data['alfworld_static_ungated'] = {**source(static), 'test': verified(read(static)['test'])}
    REPORT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    return data


def splice(text, start, end, block):
    wrapped = start + '\n' + block + '\n' + end
    if start in text:
        before, rest = text.split(start, 1); _, after = rest.split(end, 1)
        return before + wrapped + after
    return text.rstrip() + '\n\n' + wrapped + '\n'


def md(data, chinese):
    text = ('### 2026-12-11 完成结果更新\n\n云端六组 Contrastive 补充评测已完成，无基础设施错误。分数为百分制，DocVQA 为 ANLS。\n\n'
            if chinese else '### Completed results update: 2026-12-11\n\nAll six cloud Contrastive evaluations are complete without infrastructure errors. Scores are percentages; DocVQA uses ANLS.\n\n')
    text += ('| 基准 | Static + Contrastive | Dynamic + Contrastive | 差值（pp） |\n' if chinese
             else '| Benchmark | Static + Contrastive | Dynamic + Contrastive | Difference (pp) |\n')
    text += '|---|---:|---:|---:|\n'
    for name, row in data['contrastive'].items():
        old, new = metric(row['static']), metric(row['dynamic'])
        text += f'| {name} | {old:.2f} | {new:.2f} | {new-old:+.2f} |\n'
    if chinese:
        text += '\nALFWorld 无门控检索为 Static **94/134（70.15%）**、Dynamic **91/134（67.91%）**。Dynamic 的两题连接异常经用户授权重试后均成功，其余 132 题未改动，原错误和重试记录保留。ALFWorld 检索补充实验保留上游手工 initial prompt。\n\nLiveMath、DocVQA、SearchQA 是单轮协议，Dynamic 标签实际只有开局检索；上述分差不能解释为逐轮检索的因果收益，亦未控制推理后端和采样方差。\n\n'
        text += '| v3 基准 | E2 完整测试 | E3 完整测试 | 当前状态 |\n|---|---:|---:|---|\n'
    else:
        text += '\nUngated ALFWorld recall scores **94/134 (70.15%) with Static** and **91/134 (67.91%) with Dynamic**. Both connection-failed episodes succeeded after a user-authorized retry; all 132 valid original outcomes were retained. Original errors and retry traces remain available. ALFWorld supplementary recall retains the upstream hand-written initial prompt.\n\nLiveMath, DocVQA and SearchQA have one model call, so Dynamic is effectively initial retrieval. These differences do not isolate retrieval timing or control backend and sampling variability.\n\n'
        text += '| v3 benchmark | E2 complete test | E3 complete test | Current state |\n|---|---:|---:|---|\n'
    for name, row in data['v3'].items():
        scores = {e['epoch']: metric(e['test']) for e in row['epochs'] if e['test']}
        values = [f'{scores[e]:.2f}%' if e in scores else '—' for e in (2,3)]
        status = row['status_at_collection']
        text += f"| {name} | {values[0]} | {values[1]} | {status['state']} · E{status.get('epoch',1)} · {status.get('stage','')} |\n"
    if chinese:
        text += '\nv3 采用 E1 复用无技能、无案例的训练轨迹，仅更新 L1、不测测试集；E2/E3 共同更新 v2.1 L1 与训练案例库，采用门控检索，多轮任务逐轮替换，单轮任务开局注入。固定日程，不按测试分数回退。旧 ALFWorld v3 因解析问题一直为空 L1，全部排除；修复组单独重跑，未完成不填分。GRPO 按用户要求暂停，SpreadsheetBench 与 ALFWorld 检索条件 GRPO 均无新增完整分数。\n'
    else:
        text += '\nv3 reuses no-skill/no-case training trajectories for E1 L1 updates with no test. E2/E3 update v2.1 L1 and the training-only bank, using gated per-turn replacement for multi-turn tasks and initial injection for single-turn tasks. Tests are reporting-only with no rollback. The original empty-L1 ALFWorld v3 run is excluded; its corrected run is independent. GRPO is paused; no new complete SpreadsheetBench or recall-conditioned ALFWorld GRPO score is reported.\n'
    text += '\n[数值与来源哈希](docs/assets/completed_experiments_20261211.json)。' if chinese else '\n[Values and source hashes](docs/assets/completed_experiments_20261211.json).'
    return text


def tex_block(data, chinese):
    text = ('\\section{2026 年 12 月 11 日补充结果}\n' if chinese else '\\section{Completed supplementary results: 11 December 2026}\n')
    text += '\\label{app:dec11-results}\n'
    text += ('六组 Contrastive 评测均已完成且无基础设施错误，分数见表~\\ref{tab:l2_ablation}。无门控 ALFWorld 的 Static 为 94/134（70.15\\%），Dynamic 为 91/134（67.91\\%）。两道连接失败题经用户授权重试后成功，其余 132 道有效结果保持不变，原错误记录保留。ALFWorld 检索实验保留上游 initial prompt。\n\n'
             if chinese else 'All six Contrastive evaluations completed without infrastructure errors (Table~\\ref{tab:l2_ablation}). Ungated ALFWorld Static scores 94/134 (70.15\\%); Dynamic scores 91/134 (67.91\\%). Two connection-failed episodes succeeded after user-authorized retries; all 132 valid original outcomes and the original error records were preserved. ALFWorld recall retains the upstream initial prompt.\n\n')
    text += ('LiveMath、DocVQA 和 SearchQA 只有一次模型调用，因此 Dynamic 实际为开局检索。Static/Dynamic 的差异不能归因于逐轮检索，且尚未控制推理后端与采样方差。\n\n'
             if chinese else 'LiveMath, DocVQA and SearchQA make one model call; Dynamic is initial-only. Score differences cannot establish a per-turn retrieval effect and do not control backend or sampling variability.\n\n')
    text += ('v3 使用三轮固定日程：E1 复用无技能、无案例训练轨迹，仅更新 L1、不评测；E2/E3 更新 L1 与训练案例库并逐轮评测，测试仅用于报告，不用于回退。多轮任务使用动态门控检索，单轮任务开局检索。下表仅列完整轮次，横线表示未完成。\n'
             if chinese else 'v3 follows a three-round schedule: E1 reuses no-skill/no-case training trajectories for L1 updates without testing; E2/E3 update L1 and a training-only case bank with reporting-only tests and no rollback. Multi-turn tasks use dynamic gated recall; single-turn tasks use initial recall. Only completed rounds are shown below.\n')
    text += '\\begin{table}[ht]\n\\centering\\small\n\\begin{tabular}{lrr}\n\\toprule\nBenchmark & v3 E2 & v3 E3 \\\\\n\\midrule\n'
    for name, row in data['v3'].items():
        scores = {e['epoch']: metric(e['test']) for e in row['epochs'] if e['test']}
        text += name + ' & ' + ' & '.join(f'{scores[e]:.2f}' if e in scores else '--' for e in (2,3)) + ' \\\\\n'
    text += '\\bottomrule\n\\end{tabular}\n'
    text += ('\\caption{v3 完整测试轮次，DocVQA 为 ANLS，其他为原生通过率／准确率。未完成的 E3 不作为最终成绩。}\n' if chinese
             else '\\caption{Completed v3 test rounds. DocVQA uses ANLS; other rows use native success/accuracy. Pending E3 is not a final score.}\n')
    text += '\\end{table}\n'
    text += ('旧 ALFWorld v3 因原生动作反思解析错误导致 L1 为空，排除全部旧分数；修复组独立重跑。GRPO 已暂停，未将部分训练轮次当作最终结果。\n'
             if chinese else 'The original ALFWorld v3 run retained an empty L1 due to a native-action reflection parsing error and is excluded. A corrected run is independent. GRPO is paused; partial training is not reported as a final result.\n')
    text += '\\noindent Source snapshot: \\path{docs/assets/completed_experiments_20261211.json}.\n'
    return text


def update(data):
    for name in ['README.md','README_zh.md','LayerEvo_论文初稿_v0.1.md']:
        path = ROOT / name; text = path.read_text()
        text = text.replace('The five remaining Dynamic + Contrastive inference groups are running or queued and are excluded from final scores.', 'All six Dynamic + Contrastive groups are complete; the 2026-12-11 update below records their results.')
        text = text.replace('其余 5 组 Dynamic + Contrastive 推理仍在运行或排队，不填入最终成绩。', '六组 Dynamic + Contrastive 已完成，见下方 2026-12-11 更新。')
        text = text.replace('以及其余五组 Dynamic + Contrastive 推理。', '；六组 Dynamic + Contrastive 已完成。')
        text = text.replace('、其余五组 Dynamic + Contrastive', '（六组 Dynamic + Contrastive 已完成）')
        text = splice(text,'<!-- completed-results-20261211:start -->','<!-- completed-results-20261211:end -->',md(data,name!='README.md'))
        path.write_text(text)
    for filename in ['main.tex','main_zh.tex']:
        path = ROOT / 'paper' / filename; text = path.read_text();chinese=filename=='main_zh.tex'
        def replace_row(match):
            line=match.group();cells=line.split('&');name=cells[0].strip()
            mapping={'ALFWorld':'ALFWorld','Spreadsheet':'SpreadsheetBench','LiveMath':'LiveMath','DocVQA':'DocVQA','OfficeQA':'OfficeQA','SearchQA':'SearchQA'}
            label=mapping.get(name)
            if label and len(cells)==6:
                if label=='ALFWorld':cells[2]=' 70.15 ';cells[3]=' 67.91 '
                cells[5]=f" {metric(data['contrastive'][label]['dynamic']):.2f} \\\\"
                return '&'.join(cells)
            return line
        text=re.sub(r'^    (?:ALFWorld|Spreadsheet|LiveMath|DocVQA|OfficeQA|SearchQA)\s*&.*$',replace_row,text,flags=re.M)
        text=text.replace('Blank cells are pending; bold marks the highest reported score.', 'D+C uses fixed previously selected skills/banks; bold marks the highest reported score.')
        text=text.replace('空白为待完成项，粗体表示已报告结果中的最高值。','D+C 使用此前选定并冻结的 skill 与案例库；粗体表示最高分。')
        text=text.replace('All three reported recall policies exceed L1 on LiveMath.', 'All four reported recall configurations exceed L1 on LiveMath.')
        text=text.replace('已报告的三种检索策略在 LiveMath 上均高于 L1','已报告的四种检索配置在 LiveMath 上均高于 L1')
        start='% completed-results-20261211:start';end='% completed-results-20261211:end'
        block=tex_block(data,chinese)
        if start in text:text=splice(text,start,end,block)
        else:text=text.replace('\\end{document}',start+'\n'+block+'\n'+end+'\n\\end{document}')
        path.write_text(text)


if __name__ == '__main__':
    update(collect())
    print(REPORT)
