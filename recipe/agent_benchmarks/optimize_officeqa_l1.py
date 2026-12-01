"""Independent L1 or L2 search with locked, separately scored OfficeQA tests."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import time

from recipe.agent_benchmarks.run_suite import read, write, phase, analyze, ask, load_tasks, validate_proposal
from recipe.agent_benchmarks.provider import MODEL, tokenizer
from recipe.math_evolution.dual_backend import DualBackend
from layerevo.evolution.reflection import ModelSelfReflector


RETRIEVAL = """Treasury Bulletin retrieval and evidence
1. Parse the requested entity, dates, fiscal versus calendar period, units, operation and output precision. Keep these constraints visible in your reasoning.
2. Search the LOCAL corpus first. Use Glob to discover actual basenames. A bulletin published after a target period may contain its historical tables; publication date is not the observation date.
3. Use short Grep patterns for distinctive table titles, agency names or stable abbreviations. Narrow the glob by the plausible publication year when useful. Search results are limited and ordered; a long global list is not evidence that later documents lack the information. If truncated, narrow the glob and search again.
4. After finding a matching line, Read a small range containing the table title, headers, requested row and footnotes. Map each numeric position to its own header. Treasury text may put headings above several blocks; inspect neighboring lines instead of guessing a column.
5. Confirm fiscal/calendar scope, gross/net, cumulative/monthly, actual/estimated, currency and million/billion scale. For historical ranges, look for retrospective tables in later bulletins. Check adjacent issues when a requested month is not the publication month.
6. Build an explicit compact evidence ledger of period -> value -> source basename and line. For a multi-period calculation, count the observations and check endpoints before computing. Do not replace missing observations by zero, interpolation or unrelated periods.
7. If a query fails, change the keyword, spelling, abbreviation, document year or table section. Do not repeat an identical Read/Grep/Calculate call hoping for a different result.
8. External WebSearch/WebFetch are for genuinely external quantities such as historical CPI or exchange rates, after local evidence is checked. Do not use broad web searches as a substitute for reading Treasury tables; never search for a benchmark answer or the full question.
"""

CALCULATION = """Executable numeric calculation and final output
Calculate accepts exactly ONE Python expression and starts a fresh process on every call. There are no persistent variables, imports, assignments, semicolons, lambda, files, pandas or numpy. Put observed numeric data directly into an expression or list comprehension. On an error, correct the expression rather than repeat it unchanged.
Use statistics.geometric_mean([2,3,5]) for a positive geometric mean; statistics.pstdev for population standard deviation and statistics.stdev only when sample deviation is requested. Coefficient of variation is the requested deviation divided by the mean, times 100 for a percentage. Mean absolute deviation is a mean of absolute deviations, not standard deviation.
Percentage change is (new-old)/old*100; a percentage-point difference is new-old when both inputs are percentages. CAGR is ((end/start)**(1/number_of_intervals)-1)*100: count intervals, not the number of listed observations. Do not substitute a logarithm unless requested.
For a linear projection, statistics.linear_regression(years,values) returns (slope, intercept); use [0] and [1] to select them, and do not access .slope or .intercept because the calculator restricts attributes to math/statistics functions. Write the entire fitted expression with literal lists in the same call.
Use Calculate for sums, differences, ratios and rounding too. Convert units explicitly once; preserve signs, order and full precision until the final step. Verify the number of included periods and sanity-check magnitude against source units.
End with exactly one <FINAL_ANSWER>requested value</FINAL_ANSWER>. Put reasoning outside the tags. Inside, include only the requested scalar or ordered list, at the requested precision; no citations or explanations, no thousands separators in a scalar. Do not round to an integer unless requested. Never describe an estimated value as verified.
"""


def validate_skill(payload):
    skill = payload.get('skills')
    if payload.get('layer') != 'L1' or not isinstance(skill, str) or not 100 <= len(skill) <= 16000:
        raise ValueError('Return L1 skills as 100..16000 characters of complete reusable instructions')
    if re.search(r'UID\d{4}|treasury_bulletin_\d{4}|\b(?:19|20)\d{2}\b', skill):
        raise ValueError('Skills must not include question IDs, specific bulletin filenames or specific years')
    if '<FINAL_ANSWER>' not in skill or 'Calculate' not in skill:
        raise ValueError('Retain executable calculator guidance and the required final-answer tags')


def validate_workflow(payload, used=()):
    validate_proposal(payload, ['L2'])
    if set(payload['workflow']) != {'history_turns', 'loop_threshold'}:
        raise ValueError('Specify both history_turns and loop_threshold')
    if payload.get('skills') or payload.get('adapter'):
        raise ValueError('L2 search cannot modify skills or weights')
    if payload['workflow'] in used:
        raise ValueError('This workflow has already been evaluated; choose an untested pair')


def candidate_state(choice):
    if choice['layer'] == 'L1':
        validate_skill(choice)
        return {'skills': choice['skills'], 'workflow': {}, 'adapter': None}
    validate_workflow(choice)
    return {'skills': '', 'workflow': choice['workflow'], 'adapter': None}


def train_evidence(output, allowed_ids):
    config = read(output / 'run_config.json')
    if config['split'] != 'train' or set(config['ids']) != set(allowed_ids):
        raise ValueError('Only the complete pinned evolution partition may guide L1 search')
    rows = read(output / 'results.json')
    if {row['uid'] for row in rows} != set(allowed_ids) or any(row['split'] != 'train' for row in rows):
        raise ValueError('Missing or non-train evidence')
    if any(row['exit_reason'] == 'error' for row in rows):
        raise ValueError('Do not select skills using runs containing runtime errors')
    return rows


def rank(rows):
    return (sum(bool(row['passed']) for row in rows), -sum(row['tokens'] for row in rows))


def paired_test(baseline, candidate):
    left = {row['uid']: bool(row['passed']) for row in baseline}
    right = {row['uid']: bool(row['passed']) for row in candidate}
    if set(left) != set(right) or len(left) != 172:
        raise ValueError('Final comparison requires all 172 matching held-out questions')
    gained = sum(right[key] and not left[key] for key in left)
    lost = sum(left[key] and not right[key] for key in left)
    discordant = gained + lost
    p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1)) / 2**discordant)
    return {'baseline_passed': sum(left.values()), 'candidate_passed': sum(right.values()),
            'total': 172, 'gained': gained, 'lost': lost, 'net_gain': gained - lost,
            'mcnemar_exact_p': p, 'note': 'Exploratory sequential evaluations; p is descriptive, not adjusted for repeated tests.'}


async def optimize(root, layer='L1', max_new_candidates=0):
    protocol = read(root / 'manifest.json')
    tasks = load_tasks('officeqa', 'train')
    allowed = [task.uid for task in tasks]
    if allowed != protocol['benchmarks']['officeqa']['train']:
        raise ValueError('Evolution data changed')
    backend = DualBackend(root, tool_calling=True, sft_max_length=8192)
    await backend.ensure(None)
    raw = {'skills': '', 'workflow': {}, 'adapter': None}
    reflector = ModelSelfReflector(base_url='http://127.0.0.1:18092/v1', model='qwen3.5-4b',
                                   api_key='EMPTY', temperature=1., max_tokens=6144, timeout=1200)
    baseline_rows = await phase(root, 'officeqa', 'train', raw, root / 'baseline_train', concurrency=24)
    baseline_rows = train_evidence(root / 'baseline_train', allowed)
    checkpoint = root / 'search_checkpoint.json'
    if checkpoint.exists():
        saved = read(checkpoint)
        best, history = saved['best'], saved['history']
        last_tested_rank, start = saved['last_tested_rank'], saved['next_iteration']
    else:
        analyses = await analyze(root, 'officeqa', root / 'baseline_train', reflector)
        best = {'state': raw, 'rank': rank(baseline_rows), 'source': 'baseline_train', 'insights': analyses}
        history, last_tested_rank, start = [], -1, 1
    completed_new = 0

    def finish_turn(iteration, is_new):
        nonlocal completed_new
        completed_new += int(is_new)
        write(checkpoint, {'best': best, 'history': history, 'last_tested_rank': last_tested_rank,
                          'next_iteration': iteration + 1})
        return bool(max_new_candidates and completed_new >= max_new_candidates)

    for iteration in range(start, 1000000):
        directory = root / f'candidate{iteration:04d}'
        is_new = not (directory / 'selection.json').exists()
        choice_path = directory / 'proposal.json'
        if layer == 'L2':
            used = [read(p)['payload']['workflow'] for p in sorted(root.glob('candidate*/proposal.json'))
                    if p != choice_path]
            if len(used) >= 48:
                write(root / 'optimizer_status.json', {'state': 'search_space_exhausted', 'layer': layer,
                                                       'configurations': len(used), 'time': time.time()})
                return
            compact = [{k: str(row.get(k, ''))[:200] for k in
                        ['task_id', 'outcome', 'failure_class', 'failure_cause', 'reusable_rule']}
                       for row in best['insights']]
            prompt = ('Optimize only executable L2 organization for the OfficeQA agent. '
                      'Return JSON {"layer":"L2","workflow":{"history_turns":16,"loop_threshold":5},'
                      '"rationale":"train-supported hypothesis"}. No skill text or weight changes. '
                      'history_turns must be one of 0,4,8,16,32,64: retain that many latest complete '
                      'assistant/tool interaction groups; 0 retains all that fit the fixed context. '
                      'System and first user task anchors are always preserved. loop_threshold must be '
                      '3..10: terminate repeated identical tool calls at that count, with warning before it. '
                      'No token/step/timeout budget changes. Choose an untested pair, using only train '
                      'evidence. Test outcomes are never supplied. Balance retained evidence and context '
                      'pressure, and useful recovery versus repeated failed searches.\n' + json.dumps({
                          'champion_workflow': best['state']['workflow'], 'used': used,
                          'train_history': history[-12:], 'train_analyses': compact}, ensure_ascii=False))
            choice = await ask(reflector, prompt, choice_path, lambda p: validate_workflow(p, used))
        elif iteration == 1:
            choice = {'layer': 'L1', 'skills': RETRIEVAL + '\n' + CALCULATION,
                      'rationale': 'Operational retrieval and calculator constraints; no task answers or specific documents.'}
            validate_skill(choice)
            if choice_path.exists() and read(choice_path)['payload'] != choice:
                raise ValueError('Seed skill changed during resume')
            write(choice_path, {'payload': choice})
        else:
            compact = [{k: str(row.get(k, ''))[:200] for k in
                        ['task_id', 'outcome', 'failure_class', 'failure_cause', 'required_vs_actual', 'reusable_rule']}
                       for row in best['insights']]
            prompt = ('Improve ONLY reusable L1 instructions for a Qwen3.5-4B Treasury Bulletin agent. '
                      'Return JSON {"layer":"L1","skills":"complete replacement skill text","rationale":"hypothesis"}. '
                      'Only evolution/train evidence is supplied. Do not memorize numeric answers, question IDs, '
                      'specific years, literal document names or question-specific entities in the skill. '
                      'No new tools, no code/runtime/workflow/weights changes. Keep instructions actionable and concise. '
                      'Tools are Glob, Grep, Read, Calculate, WebSearch and WebFetch. Grep accepts pattern, glob, '
                      'max_matches<=100; Read accepts basename, offset>=1, limit<=500. '
                      'Calculate is a stateless restricted numeric Python expression, no assignments/imports/lambdas. '
                      'Do not use answers as retrieval evidence. Preserve <FINAL_ANSWER> output and calculator correctness. '
                      'Use the iteration history to try a different concrete hypothesis when prior changes did not improve.\n'
                      + json.dumps({'iteration': iteration, 'champion_skills': best['state']['skills'],
                                    'train_only_history': history[-10:], 'train_analyses': compact,
                                    'tool_contract_reference': CALCULATION}, ensure_ascii=False))
            if len(tokenizer().encode(prompt)) > 24000:
                raise ValueError('Train-only synthesis prompt exceeds reserved input budget')
            choice = await ask(reflector, prompt, choice_path, validate_skill)
        state = candidate_state(choice)
        write(root / 'optimizer_status.json', {'state': 'evaluating_train', 'iteration': iteration,
              'best_train_success': best['rank'][0], 'time': time.time()})
        await phase(root, 'officeqa', 'train', state, directory / 'roll', concurrency=24)
        rows = train_evidence(directory / 'roll', allowed)
        score = rank(rows)
        write(directory / 'selection.json', {'rank': score, 'baseline_rank': rank(baseline_rows),
              'previous_best_rank': best['rank'], 'selection_split': 'train',
              'policy_sha256': hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()})
        history.append({'iteration': iteration, 'train_passed': score[0], 'tokens': -score[1],
                        'hypothesis': choice['rationale'][:600]})
        write(root / 'train_history.json', history)
        if score > tuple(best['rank']):
            insights = await analyze(root, 'officeqa', directory / 'roll', reflector)
            best = {'state': state, 'rank': score, 'source': str(directory.relative_to(root)), 'insights': insights}
        else:
            # The latest failed hypothesis also supplies new train-only failure evidence.
            best['insights'] = await analyze(root, 'officeqa', directory / 'roll', reflector)
        write(root / 'champion.json', best)
        # Internal screening is advisory: any success-count gain can reach a locked full test.
        selected = Path(root / best['source'])
        if best['rank'][0] <= rank(baseline_rows)[0] or (selected / 'test_comparison.json').exists():
            if finish_turn(iteration, is_new):
                return
            continue
        confirmation = (train_evidence(selected / 'confirmation_train', allowed)
                        if (selected / 'confirmation_train/summary.json').exists() else None)
        lock = {'selection_split': 'train_only', 'state': best['state'], 'train_rank': best['rank'],
                'confirmation_rank': rank(confirmation) if confirmation is not None else None,
                'screening': 'Any train success-count gain; confirmation is advisory, not a gate', 'time': time.time(),
                'policy_sha256': hashlib.sha256(json.dumps(best['state'], sort_keys=True).encode()).hexdigest()}
        frozen = selected / 'frozen_selection.json'
        if frozen.exists():
            previous = read(frozen)
            if previous['state'] != best['state']:
                raise ValueError('Selected policy changed after freeze')
        else:
            write(frozen, lock)
        baseline_test = await phase(root, 'officeqa', 'test', raw, root / 'paired_baseline_test', concurrency=24)
        candidate_test = await phase(root, 'officeqa', 'test', best['state'], selected / 'locked_test', concurrency=24)
        comparison = paired_test(baseline_test, candidate_test)
        write(selected / 'test_comparison.json', comparison)
        last_tested_rank = best['rank'][0]
        write(root / 'latest_test_comparison.json', {'candidate': best['source'], **comparison})
        if comparison['net_gain'] >= 4 and comparison['mcnemar_exact_p'] <= .05:
            write(root / 'optimizer_status.json', {'state': 'improvement_confirmed', 'candidate': best['source'],
                  'comparison': comparison, 'time': time.time()})
            return
        if finish_turn(iteration, is_new):
            return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layer', choices=['L1', 'L2'], default='L1')
    parser.add_argument('--max-new-candidates', type=int, default=0)
    args = parser.parse_args()
    if args.max_new_candidates < 0:
        parser.error('max-new-candidates must be nonnegative')
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger('LiteLLM').setLevel(logging.WARNING)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'optimizer.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tasks = {split: [task.uid for task in load_tasks('officeqa', split)] for split in ['train', 'test']}
    from benchmarks.officeqa.tools import ripgrep_binary
    manifest = {'model': MODEL, 'benchmarks': {'officeqa': tasks}, 'layer': 'L1 only; workflow={}, adapter=None',
                'selection': 'Full74 evolution tasks; frozen selection before test; test outcomes never fed into synthesis',
                'context_policy_version': 2, 'ripgrep': ripgrep_binary(),
                'generation': {'temperature': 1., 'thinking': False, 'top_p': 1., 'top_k': 40,
                    'presence_penalty': 2., 'max_tokens_per_call': 8192, 'seed': 6000, 'context': 32768},
                'budgets': {'token_budget': 5000000, 'max_steps': 120, 'max_env_steps': 100, 'episode_timeout': 3600},
                'concurrency': 24, 'inference_gpus': 2,
                'test_interpretation': 'Exploratory repeated locked evaluations; report all tests, not confirmatory significance'}
    if args.layer == 'L2':
        manifest['layer'] = 'L2 only; skills="", adapter=None; history_turns and loop_threshold'
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Optimizer protocol changed')
    write(root / 'manifest.json', manifest)
    write(root / 'screening_policy.json', {'train_success_gain_required': 1,
          'mandatory_repeat_train': False, 'scope': 'Train-only selection; freeze before full172 test',
          'reason': 'User relaxed evolution screening; test effectiveness remains the objective'})
    if (root / 'optimizer_status.json').exists() and read(root / 'optimizer_status.json').get('state') == 'improvement_confirmed':
        return
    asyncio.run(optimize(root, layer=args.layer, max_new_candidates=args.max_new_candidates))


if __name__ == '__main__':
    main()
