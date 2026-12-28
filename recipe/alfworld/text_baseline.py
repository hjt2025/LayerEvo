"""ALFWorld text actions: full unseen split, one attempt, at most50 environment calls."""

import argparse
import asyncio
from collections import Counter
import fcntl
import hashlib
import json
import logging
import re
from pathlib import Path
import subprocess
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from layerevo.core.events import Message
from recipe.agent_benchmarks.provider import ToolProvider, CAPTURE, MODEL
from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld.official import UPSTREAM, official_config, upstream_hashes
from recipe.alfworld.official_session import OfficialSession
from recipe.alfworld.protocol import (
    API_MODEL, CONCURRENCY, MAX_ENV_STEPS, MAX_OUTPUT_TOKENS, SAMPLES_PER_TASK,
    OBSERVATION_TEMPLATE, PROTOCOL_VERSION, SEED, TEMPERATURE, THINKING, sampling_kwargs,
)
from recipe.math_evolution.dual_backend import DualBackend


INITIAL_SKILL = UPSTREAM / 'skillopt_initial.md'


def initial_skill():
    source = json.loads(INITIAL_SKILL.with_suffix('.source.json').read_text())
    if hashlib.sha256(INITIAL_SKILL.read_bytes()).hexdigest() != source['sha256']:
        raise ValueError('Vendored SkillOpt initial skill differs from its recorded upstream source')
    return INITIAL_SKILL.read_text().strip()


def system_prompt(include_initial_skill=True):
    if not include_initial_skill:
        return ('You are an expert agent operating in the ALFWorld text environment. '
                'Each observation includes the current admissible commands. '
                'Choose exactly one of those commands for the next environment step. '
                'Do not invent environment feedback.\n\n'
                '**Output format**: Always output `<think>...</think>` for reasoning, '
                'then `<action>...</action>` for the chosen action.\n')
    return ('You are an expert agent operating in the ALFWorld text environment. '
            'Each observation includes the current admissible commands. '
            'Choose exactly one of those commands for the next environment step. '
            'Use the SkillOpt output format below; do not invent environment feedback.\n\n'
            + initial_skill() + '\n')


def public_observation(session, observation):
    commands = getattr(session, 'admissible_commands', [])
    initial = getattr(session, 'initial_obs', '')
    task = initial.split('Your task is to:', 1)[-1].strip() if 'Your task is to:' in initial else ''
    reminder = f'Your task is to: {task}\n' if task and 'Your task is to:' not in observation else ''
    return OBSERVATION_TEMPLATE.format(task_reminder=reminder, observation=observation,
                                       commands='\n'.join(commands))


def extract_action(raw, xml_only=False):
    """Remove only a wire-format label; never correct or choose a game command."""
    text = (raw or '').strip().replace('\r\n', '\n').replace('\r', '\n')
    # Markdown is presentation only; stripping a complete wrapper must not alter
    # entity spelling or choose between several proposed actions.
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0] in ('```', '```text', '```plaintext') and lines[-1] == '```':
        text = '\n'.join(lines[1:-1]).strip()
    tagged = re.findall(r'<action>(.*?)</action>', text, flags=re.DOTALL | re.IGNORECASE)
    if tagged:
        complete = (len(tagged) == text.lower().count('<action>')
                    == text.lower().count('</action>') == 1)
        return tagged[0].strip() if complete and '\n' not in tagged[0].strip() else ''
    if '<action' in text.lower() or '</action>' in text.lower():
        return ''
    if xml_only:
        return ''
    actions = re.findall(r'^[ \t]*Action:[ \t]*([^\r\n]+)$', text, flags=re.MULTILINE | re.IGNORECASE)
    if len(actions) == 1:
        action = actions[0].strip()
        return action[1:-1].strip() if action.startswith('`') and action.endswith('`') else action
    if not actions and '\n' not in text:
        if re.match(r'^(?:Thought|Observation|Action):', text, flags=re.IGNORECASE):
            return ''
        return text[1:-1].strip() if text.startswith('`') and text.endswith('`') else text
    return ''


async def run_one(task, provider, folder, skills='', case_memory_suffix='', dynamic_case_state=None):
    saved = folder / 'result.json'
    if saved.exists():
        return read(saved)
    # A process crash must never cause a second environment attempt for this question.
    if (folder / 'attempt.json').exists():
        previous = read(folder / 'attempt.json')
        result = {'task_id': task.task_id, 'task_type': task.task_type, 'split': getattr(task, 'split', 'test'), 'attempts': 1,
                  'passed': False, 'exit_reason': 'interrupted_attempt', 'error': 'Previous attempt interrupted; not retried',
                  'env_steps': len(previous.get('actions', []))}
        write(saved, result)
        return result
    attempt = {'task_id': task.task_id, 'attempt': 1, 'resets': 0, 'actions': [], 'started': time.time()}
    write(folder / 'attempt.json', attempt)
    session = OfficialSession(task.game_file)
    token = CAPTURE.set(folder / 'calls')
    try:
        attempt['resets'] = 1
        write(folder / 'attempt.json', attempt)
        observation = await asyncio.to_thread(session.reset)
        prompt = system_prompt(include_initial_skill=not getattr(provider, 'omit_initial_skill', False)) + (f'\nEvolved reusable rules:\n{skills}\n' if skills else '')
        user_obs = public_observation(session, observation)
        if case_memory_suffix:
            user_obs += case_memory_suffix
        messages = [Message('system', prompt), Message('user', user_obs)]
        write(folder / 'initial_observation.json', {'observation': public_observation(session, observation),
                                                     'native_observation': observation})
        organization = getattr(provider, 'organization', None)
        manager = None
        if organization:
            from recipe.alfworld.organization import OrganizationRuntime
            manager = OrganizationRuntime(organization, provider, folder)
        for index in range(MAX_ENV_STEPS):
            context = await manager.prepare(messages, index) if manager else messages
            if dynamic_case_state and dynamic_case_state.get('_case_memory_dynamic'):
                from recipe.agent_benchmarks.case_retrieval import retrieve_turn
                from layerevo.evolution.case_memory import inject_current_cases
                audit_root = Path(dynamic_case_state['_case_memory_file']).parent / 'dynamic_retrieval'
                msg_dicts = [{'role': m.role, 'content': m.content} for m in context]
                retrieval = await asyncio.to_thread(
                    retrieve_turn,
                    dynamic_case_state['_case_memory_index'],
                    task.task_id,
                    msg_dicts,
                    audit_root,
                    dynamic_case_state['_case_memory_index_sha256'],
                )
                injected = inject_current_cases(msg_dicts, retrieval['context'])
                context = [Message(m['role'], m['content']) for m in injected]
            response = await provider.complete(context, [])
            action = '' if response.finish_reason == 'length' else extract_action(response.content, xml_only=True)
            step = {'step': index + 1, 'raw_model_output': response.content, 'action': action,
                    'reasoning': getattr(response, 'thinking', ''),
                    'finish_reason': response.finish_reason, 'format_error': not bool(action),
                    'stage': 'generated'}
            attempt['actions'].append(step)
            write(folder / 'attempt.json', attempt)
            observation, reward, done = await asyncio.to_thread(session.step, action)
            step.update(observation=observation, reward=reward, done=done, won=session.won, stage='executed')
            if manager:
                manager.state.feedback(action, observation, step['format_error'])
                attempt['management_calls'] = manager.state.calls
                attempt['management_output_tokens'] = manager.state.output_tokens
            write(folder / 'attempt.json', attempt)
            messages += [Message('assistant', response.content or ''), Message('user', public_observation(session, observation))]
            if done:
                break
        result = {'task_id': task.task_id, 'task_type': task.task_type, 'split': 'test', 'attempts': 1,
                  'passed': session.won, 'exit_reason': 'environment_success' if session.won else 'environment_limit',
                  'env_steps': session.n_steps, 'error': None, 'game_file': task.game_file}
        if not session.done or session.n_steps > MAX_ENV_STEPS:
            raise ValueError('Official environment failed to terminate by50 calls')
    except Exception as exc:
        result = {'task_id': task.task_id, 'task_type': task.task_type, 'split': 'test', 'attempts': 1,
                  'passed': False, 'exit_reason': 'infrastructure_error', 'env_steps': session.n_steps,
                  'error': f'{type(exc).__name__}: {exc}', 'game_file': task.game_file}
    finally:
        CAPTURE.reset(token)
        await asyncio.to_thread(session.close)
    result['split'] = getattr(task, 'split', 'test')
    result['format_errors'] = sum(bool(step.get('format_error')) for step in attempt['actions'])
    if 'management_calls' in attempt:
        result['management_calls'] = attempt['management_calls']
        result['management_output_tokens'] = attempt['management_output_tokens']
    write(saved, result)
    return result


async def evaluate(root, concurrency=CONCURRENCY, train_check=False, shared=False, split='test', samples_per_task=None,
                   max_output_tokens=MAX_OUTPUT_TOKENS, seed=SEED, state=None, omit_initial_skill=False,
                   task_serial=False, task_ids=None, episode_limiter=None):
    state = state or {'skills': '', 'workflow': {}, 'adapter': None}
    omit_initial_skill = omit_initial_skill or state.get('omit_initial_skill', False)
    if samples_per_task is None:
        samples_per_task = SAMPLES_PER_TASK if split == 'train' and not train_check else 1
    if concurrency < 1 or samples_per_task < 1 or max_output_tokens < 1:
        raise ValueError('Concurrency, sample count and output budget must be positive')
    if not shared:
        await DualBackend(root, tool_calling=True).ensure(state['adapter'])
    split = 'train' if train_check else split
    tasks = load_benchmark_tasks(split)
    if train_check:
        tasks = [next(task for task in tasks if task.task_type == kind)
                 for kind in sorted({task.task_type for task in tasks})]
    assert len(tasks) == (6 if train_check else {'train': 39, 'val': 18, 'test': 134}[split]) and len({task.task_type for task in tasks}) == 6
    if task_ids is not None:
        known = {task.task_id: task for task in tasks}
        if not task_ids or len(set(task_ids)) != len(task_ids) or set(task_ids) - known.keys():
            raise ValueError('Requested tasks must be unique members of the selected split')
        tasks = [known[key] for key in task_ids]
    providers = []
    for sample in range(samples_per_task):
        provider = ToolProvider(max_tokens=max_output_tokens, seed=seed + sample)
        provider.model = 'openai/qwen3.5-4b' if state['adapter'] else f'openai/{API_MODEL}'
        if 'organization' in state['workflow']:
            from layerevo.evolution.organization import validate_organization
            if set(state['workflow']) != {'organization', 'organization_version'} or state['workflow']['organization_version'] != 1:
                raise ValueError('Unknown organization workflow protocol')
            policy = state['workflow']['organization']
            validate_organization(policy)
            provider.organization = policy
            provider.history_turns = policy.get('context', {}).get('history_turns', 0)
        else:
            provider.history_turns = state['workflow'].get('history_turns', 0)
        provider.omit_initial_skill = omit_initial_skill
        # Preserve complete SkillOpt responses; newline stops discard the action tag.
        provider.kwargs.update(sampling_kwargs(seed=seed + sample, max_tokens=max_output_tokens))
        providers.append(provider)
    semaphore, lock = episode_limiter if episode_limiter is not None else asyncio.Semaphore(concurrency), asyncio.Lock()
    results = {}
    total = len(tasks) * samples_per_task
    write(root / 'sampling_schedule.json', {
        'task_order': 'sequential' if task_serial else 'concurrent',
        'trajectories_per_task': samples_per_task,
        'episode_concurrency_limit': min(concurrency, samples_per_task) if task_serial else concurrency,
        'dynamic_episode_concurrency': episode_limiter is not None,
        'next_task_after': 'all trajectories of current task complete' if task_serial else None,
        'time': time.time()})
    async def one(task, sample):
        folder = root / 'tasks' / task.task_id.replace(':', '_')
        if samples_per_task > 1:
            folder /= f'sample{sample + 1:02d}'
        async with semaphore:
            case_suffix = ''
            is_dyn = bool(state.get('_case_memory_dynamic'))
            if state.get('_case_memory_file') and not is_dyn:
                from recipe.agent_benchmarks.case_retrieval import for_task
                case_suffix = for_task(state, task.task_id)
            if state.get('skills') or case_suffix or is_dyn:
                result = await run_one(task, providers[sample], folder,
                                       skills=state.get('skills', ''),
                                       case_memory_suffix=case_suffix,
                                       dynamic_case_state=state if is_dyn else None)
            else:
                result = await run_one(task, providers[sample], folder)
            result = {**result, 'sample_index': sample + 1, 'sampling_seed': seed + sample}
            write(folder / 'result.json', result)
        async with lock:
            results[(task.task_id, sample)] = result
            write(root / 'status.json', {'state': 'running', 'completed': len(results), 'total': total,
                'tasks': len(tasks), 'samples_per_task': samples_per_task,
                'passed': sum(row['passed'] for row in results.values()), 'time': time.time()})
            print('TEXT',len(results),'/',total,task.task_id,'sample',sample+1,result['passed'],result['env_steps'],flush=True)
    if task_serial:
        for task in tasks:
            await asyncio.gather(*(one(task, sample) for sample in range(samples_per_task)))
    else:
        await asyncio.gather(*(one(task, sample) for task in tasks for sample in range(samples_per_task)))
    rows = [results[(task.task_id, sample)] for task in tasks for sample in range(samples_per_task)]
    errors = sum(bool(row['error']) for row in rows)
    write(root / 'results.json', rows)
    summary = {'state': 'complete' if not errors else 'complete_with_infrastructure_errors',
        'total': total, 'tasks': len(tasks), 'samples_per_task': samples_per_task,
        'passed': sum(row['passed'] for row in rows),
        'accuracy': sum(row['passed'] for row in rows) / total, 'errors': errors,
        'scope': 'train-only format validation' if train_check else f'{"selected" if task_ids is not None else "full"} {split} split baseline',
        'format_errors': sum(row.get('format_errors', 0) for row in rows),
        'attempts_per_trajectory': 1, 'maximum_environment_calls': MAX_ENV_STEPS,
        'tasks_solved_at_least_once': sum(any(results[(task.task_id, sample)]['passed']
            for sample in range(samples_per_task)) for task in tasks),
        'task_types': dict(Counter(row['task_type'] for row in rows)), 'time': time.time()}
    if any('management_calls' in row for row in rows):
        summary['management_calls'] = sum(row.get('management_calls', 0) for row in rows)
        summary['management_output_tokens'] = sum(row.get('management_output_tokens', 0) for row in rows)
        summary['management_call_limit_per_trajectory'] = 8
        summary['management_output_limit_per_call'] = 1024
    write(root / 'summary.json', summary)
    write(root / 'status.json', summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=CONCURRENCY)
    parser.add_argument('--split', choices=['train', 'test'], default='test')
    parser.add_argument('--samples-per-task', type=int, default=None,
                        help='Defaults to 8 for full train sampling, 1 for held-out tests or format checks')
    parser.add_argument('--max-output-tokens', type=int, default=MAX_OUTPUT_TOKENS)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--wait-for-officeqa-phase', type=Path)
    parser.add_argument('--train-check', action='store_true')
    parser.add_argument('--shared-replicas', action='store_true')
    parser.add_argument('--omit-initial-skill', action='store_true')
    args = parser.parse_args()
    if args.samples_per_task is None:
        args.samples_per_task = SAMPLES_PER_TASK if args.split == 'train' and not args.train_check else 1
    if min(args.concurrency, args.samples_per_task, args.max_output_tokens) < 1:
        parser.error('Concurrency, sample count and output budget must be positive')
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger('LiteLLM').setLevel(logging.WARNING)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'evaluation.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = official_config()
    manifest = {'model': MODEL, 'protocol_version': PROTOCOL_VERSION,
        'observation_template_sha256': hashlib.sha256(OBSERVATION_TEMPLATE.encode()).hexdigest(),
        'mode': 'SkillOpt XML action format with native admissible commands; no tool schemas',
        'split': 'train' if args.train_check else args.split,
        'test': 'six train tasks for format validation' if args.train_check else f'original full {args.split} split; all six task types',
        'official_alfworld': '0.4.2',
        'attempts_per_trajectory': 1, 'samples_per_task': args.samples_per_task,
        'sampling_seeds': list(range(args.seed, args.seed + args.samples_per_task)),
        'concurrency': args.concurrency, 'original_partition_counts': {'train': 39, 'val': 18, 'test': 134},
        'environment_calls_per_trajectory': MAX_ENV_STEPS,
        'admissible_actions_visible': True, 'expert_plan_visible': False,
        'retrieval_tools': False, 'code_execution_tools': False, 'evolved_layers': [],
        'baseline_skill': 'None; XML output format only' if args.omit_initial_skill else 'Verbatim SkillOpt official initial skill',
        'initial_skill_sha256': None if args.omit_initial_skill else hashlib.sha256(INITIAL_SKILL.read_bytes()).hexdigest(),
        'api_model': API_MODEL,
        'custom_strategy': False, 'action_documentation': 'Current native admissible commands; no expert plan',
        'action_parser': 'Require exactly one complete XML action tag; no semantic repair or candidate lookup',
        'prompt_sha256': hashlib.sha256(system_prompt(include_initial_skill=not args.omit_initial_skill).encode()).hexdigest(), 'upstream_sha256': upstream_hashes(),
        'environment_seed': cfg['general']['random_seed'],
        'sampling': {'temperature': TEMPERATURE, 'thinking': THINKING, 'seed': args.seed, 'top_p': 1., 'top_k': 40,
                     'presence_penalty': 2., 'max_output_tokens': args.max_output_tokens, 'context': 32768},
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'recovery': 'Never restart an episode; interrupted attempts retained as errors, not selectively retried'}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Text evaluation protocol changed')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    stopped = False
    try:
        if args.wait_for_officeqa_phase:
            while not (args.wait_for_officeqa_phase / 'summary.json').exists():
                write(root / 'status.json', {'state': 'waiting_for_officeqa_phase',
                    'source': str(args.wait_for_officeqa_phase), 'time': time.time()})
                time.sleep(3)
            subprocess.run(['systemctl', '--user', 'stop', 'layerevo-officeqa-onpolicy.service'], check=True)
            stopped = True
        asyncio.run(evaluate(root, args.concurrency, train_check=args.train_check, shared=args.shared_replicas,
            split=args.split, samples_per_task=args.samples_per_task,
            max_output_tokens=args.max_output_tokens, seed=args.seed, omit_initial_skill=args.omit_initial_skill))
    finally:
        if stopped:
            subprocess.run(['systemctl', '--user', 'start', 'layerevo-officeqa-onpolicy.service'], check=True)


if __name__ == '__main__':
    main()
