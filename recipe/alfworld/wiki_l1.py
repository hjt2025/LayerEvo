from copy import deepcopy
import difflib
import hashlib
import json
from pathlib import Path
import random
import re

from layerevo.evolution import skill_wiki
from recipe.alfworld import arms
from recipe.alfworld.memory_l1 import reflector
from recipe.agent_benchmarks.run_suite import ask, read, write

MAX_TURNS = 32
READ_LENGTH = 12000


def save_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(text)
    temporary.replace(path)


async def analyses(model, phase, output):
    groups = arms.training_evidence(phase)
    epoch = int(phase.parent.name.removeprefix('epoch'))
    rows = []
    for task_id, records in sorted(groups.items()):
        for row in sorted(records, key=lambda r: r['sample']):
            folder = phase / 'tasks' / task_id.replace(':', '_') / f"sample{row['sample']:02d}"
            attempt, initial = folder / 'attempt.json', folder / 'initial_observation.json'
            rows.append({'id': f'e{epoch:02d}:t{len(rows) + 1:04d}', 'task_id': task_id,
                         'sample': row['sample'], 'passed': row['passed'], 'steps': len(row['steps']),
                         'attempt': str(attempt.resolve()), 'initial': str(initial.resolve()),
                         'attempt_sha256': hashlib.sha256(attempt.read_bytes()).hexdigest(),
                         'initial_sha256': hashlib.sha256(initial.read_bytes()).hexdigest()})
    manifest = {'epoch': epoch, 'records': rows, 'policy': read(phase / 'arm_protocol.json')['policy']}
    path = output / 'raw_manifest.json'
    if path.exists() and read(path) != manifest:
        raise ValueError('Immutable training evidence changed')
    write(path, manifest)
    return [manifest]


def trace_text(row):
    for key in ['attempt', 'initial']:
        if hashlib.sha256(Path(row[key]).read_bytes()).hexdigest() != row[key + '_sha256']:
            raise ValueError('Immutable training trace hash mismatch')
    attempt, initial = read(row['attempt']), read(row['initial'])
    return json.dumps({'trace_id': row['id'], 'task_id': row['task_id'], 'sample': row['sample'],
                       'passed': row['passed'], 'initial_observation': initial['observation'],
                       'actions': attempt['actions']}, ensure_ascii=False, indent=2)


def stratified_records(rows, epoch):
    generator = random.Random(arms.SEED + epoch)
    selected = []
    for passed, count in [(False, 5), (True, 3)]:
        pool = [row for row in rows if row['passed'] == passed]
        generator.shuffle(pool)
        unique, repeated, seen = [], [], set()
        for row in pool:
            (repeated if row['task_id'] in seen else unique).append(row)
            seen.add(row['task_id'])
        selected.extend((unique + repeated)[:count])
    return selected


def trace_view(text):
    trace = json.loads(text)
    limit = 360
    while True:
        view = {**trace, 'initial_observation': trace['initial_observation'][:4000],
            'full_trace_characters': len(text), 'field_excerpt_characters': limit,
            'actions': [{'step': i, 'action': step['action'],
                'observation': step.get('observation', '')[:limit],
                'model_output': step.get('raw_model_output', '')[:limit]}
                for i, step in enumerate(trace['actions'], 1)]}
        rendered = json.dumps(view, ensure_ascii=False, indent=2)
        if len(rendered) <= 15000:
            return rendered
        limit //= 2
        if limit < 8:
            raise ValueError('Cannot retain the complete action sequence in the trace view')


def wiki_files(state):
    files = {'wiki/index.md': state['index'], 'wiki/logs.md': json.dumps(state['logs'], ensure_ascii=False, indent=2),
             'wiki/skill-impact.md': json.dumps(state['impacts'], ensure_ascii=False, indent=2)}
    for name, row in state['patterns'].items():
        files['wiki/patterns/' + name] = row['content'] + '\n\nEvidence ' + json.dumps(row['evidence'])
    for name, row in state['skills'].items():
        files[f'skills/{name}/SKILL.md'] = row['skill_md']
        files[f'skills/{name}/PURPOSE.md'] = row['purpose_md']
    return files


def read_request(files, request):
    if set(request) != {'tool', 'path', 'offset', 'length', 'reason'} or request.get('tool') != 'read_file':
        raise ValueError('Use the read_file schema')
    path, offset, length = request['path'], request['offset'], request['length']
    if not isinstance(path, str) or path not in files:
        raise ValueError('Read only listed training traces, wiki pages and skill files')
    if type(offset) is not int or type(length) is not int or not 0 <= offset < max(1, len(files[path])) or not 1 <= length <= READ_LENGTH:
        raise ValueError('Read a valid character range, up to 12000 characters')
    if not isinstance(request['reason'], str) or not request['reason'].strip() or len(request['reason']) > 1200:
        raise ValueError('Give a concise investigation reason')
    text = files[path][offset:offset + length]
    return {'path': path, 'offset': offset, 'total_characters': len(files[path]),
            'next_offset': offset + len(text), 'text': text}


def fully_read(intervals, total):
    end = 0
    for start, stop in sorted(intervals):
        if start > end:
            return False
        end = max(end, stop)
    return end >= total


async def evolve(layer, model, insights, output, current=None):
    if layer != 'L1':
        raise ValueError('Wiki-guided optimizer changes L1 only')
    manifest = insights[0]
    if manifest['policy'] != current:
        raise ValueError('Training traces came from a different policy')
    epoch, rows = manifest['epoch'], manifest['records']
    previous = read(current['wiki_state_path']) if current.get('wiki_state_path') else skill_wiki.empty_wiki()
    if previous['epoch'] != epoch - 1 or skill_wiki.render_skills(previous['skills']) != current['skills']:
        raise ValueError('Wiki lineage does not match the active skill library')
    counts = {task: sum(row['passed'] for row in rows if row['task_id'] == task) for task in {row['task_id'] for row in rows}}
    if previous['impacts']:
        previous['impacts'][-1]['subsequent_train_successes'] = counts
        previous['impacts'][-1]['feedback_note'] = 'Fresh on-policy training outcomes; sampled association'
    raw = {f"raw/traces/{row['id']}.json": trace_text(row) for row in rows}
    views = {f"traces/{row['id']}.json": trace_view(raw[f"raw/traces/{row['id']}.json"]) for row in rows}
    sampled = stratified_records(rows, epoch)
    context = {'wiki': {key: previous[key] for key in ['patterns', 'index', 'logs']},
               'prior_skill_impacts': [{'epoch': row['epoch'], 'outcome': row['outcome'],
                    'proposal': row['proposal'], 'review': row['review'],
                    'input_train_total': sum(row['input_train_successes'].values()),
                    'subsequent_train_total': sum(row['subsequent_train_successes'].values())
                        if 'subsequent_train_successes' in row else None} for row in previous['impacts']],
               'active_skills': current['skills']}
    limit = 15000
    while True:
        prompt = skill_wiki.MAINTAINER + '\n' + json.dumps({**context, 'sampled_traces': [
            {'trace_id': row['id'], 'passed': row['passed'], 'source_characters': len(raw[f"raw/traces/{row['id']}.json"]),
             'visible_characters': limit, 'execution': views[f"traces/{row['id']}.json"][:limit]} for row in sampled]})
        if len(arms.tokenizer().encode(prompt)) <= 23500:
            break
        limit //= 2
        if limit < 100:
            raise ValueError('Wiki maintenance context exceeds reserved budget')
    allowed = {row['id'] for row in sampled}
    maintenance = await ask(model, prompt, output / 'wiki_maintenance.json',
        lambda v: skill_wiki.apply_wiki_update(previous, v, epoch, allowed))
    state = skill_wiki.apply_wiki_update(previous, maintenance, epoch, allowed)
    write(output / 'maintained_wiki.json', state)
    files = {**wiki_files(state), **raw, **views}
    summary = [{'task': task, 'traces': [[r['id'], r['passed'], r['steps'],
                len(views[f"traces/{r['id']}.json"])] for r in rows if r['task_id'] == task]}
               for task in sorted(counts)]
    base = {'wiki_index': state['index'], 'skill_impact_tail': files['wiki/skill-impact.md'][-6000:],
            'active_skills': current['skills'], 'train_outcomes': summary,
            'trace_columns': ['id', 'passed', 'steps', 'characters'], 'trace_path_template': 'traces/<id>.json',
            'full_raw_trace_path_template': 'raw/traces/<id>.json',
            'wiki_paths': [p for p in files if not p.startswith(('traces/', 'raw/traces/'))],
            'runtime_protocol': arms.system_prompt(include_initial_skill=not current.get('omit_initial_skill', False))}
    history, coverage = [], {}
    for turn in range(1, MAX_TURNS + 1):
        view = deepcopy(history)
        while True:
            prompt = skill_wiki.PROPOSER + '\n' + json.dumps({'context': base, 'history': view,
                'turn': turn, 'turn_limit': MAX_TURNS,
                'fully_read_files': [p for p, intervals in coverage.items() if fully_read(intervals, len(files[p]))]})
            if len(arms.tokenizer().encode(prompt)) <= 23500:
                break
            oldest = next((item for item in view[:-1] if 'text' in item.get('result', {})), None)
            if oldest is None:
                latest = view[-1].get('result') if view else None
                if not latest or len(latest.get('text', '')) < 400:
                    raise ValueError('Wiki proposer context exceeds reserved budget')
                latest['text'] = latest['text'][:len(latest['text']) // 2]
                latest['next_offset'] = latest['offset'] + len(latest['text'])
                history[-1]['result'] = deepcopy(latest)
                coverage[latest['path']][-1] = (latest['offset'], latest['next_offset'])
                continue
            oldest['result'].pop('text')
            oldest['result']['receipt'] = 'Earlier read content is available via read_file'
        def validate(value):
            if value.get('tool') == 'read_file':
                read_request(files, value)
                return
            if set(value) != {'tool', 'proposal'} or value['tool'] != 'finish':
                raise ValueError('Use read_file or finish')
            candidate = skill_wiki.apply_skill_proposal(state['skills'], value['proposal'], state['patterns'])
            if value['proposal']['action'] != 'no_action':
                complete = {p for p, intervals in coverage.items() if fully_read(intervals, len(files[p]))}
                if len([p for p in complete if p.startswith('traces/')]) < min(4, len(raw)):
                    raise ValueError('Read at least four complete training trace views before proposing a change')
                if any('wiki/patterns/' + name not in complete for name in value['proposal']['patterns']):
                    raise ValueError('Read every motivating pattern page completely')
            if re.search(r'alfworld:|trial_T|game\.tw-pddl|\b(?:cabinet|drawer|fridge|mug|desk)\s+\d+', skill_wiki.render_skills(candidate), re.I):
                raise ValueError('Abstract task identities and entity instances in runtime skills')
            review_context = {'previous': current['skills'], 'candidate': skill_wiki.render_skills(candidate),
                'patterns': {p: state['patterns'][p] for p in value['proposal'].get('patterns', [])},
                'runtime_protocol': base['runtime_protocol']}
            if len(arms.tokenizer().encode(json.dumps(review_context))) > 23000:
                raise ValueError('Cite fewer motivating patterns to fit the consistency review context')
        request = await ask(model, prompt, output / f'proposer/turn{turn:02d}.json', validate)
        if request['tool'] == 'read_file':
            result = read_request(files, request)
            coverage.setdefault(request['path'], []).append((result['offset'], result['next_offset']))
            history.append({'request': request, 'result': result})
            continue
        proposal = request['proposal']
        candidate = skill_wiki.apply_skill_proposal(state['skills'], proposal, state['patterns'])
        def review_schema(value):
            if set(value) != {'consistent', 'reason'} or type(value['consistent']) is not bool or not isinstance(value['reason'], str):
                raise ValueError('Return consistent and reason')
        review = await ask(model, 'Audit the candidate skill library against the motivating wiki patterns '
            'and runtime protocol. Check contradictory preconditions, invented facts, unsupported completion '
            'claims and premature termination. Return {"consistent":true,"reason":"..."} or false.\n'
            + json.dumps({'previous': current['skills'], 'candidate': skill_wiki.render_skills(candidate),
                          'patterns': {p: state['patterns'][p] for p in proposal.get('patterns', [])},
                          'runtime_protocol': base['runtime_protocol']}), output / f'proposer/review{turn:02d}.json', review_schema)
        impact = {'epoch': epoch, 'proposal': proposal, 'review': review,
                  'outcome': 'applied' if review['consistent'] else 'consistency_rejected',
                  'input_train_successes': counts, 'heldout_feedback_used': False}
        state['impacts'].append(impact)
        if not review['consistent']:
            rejected_path = f'proposals/epoch{epoch:02d}_turn{turn:02d}.json'
            files[rejected_path] = json.dumps(impact, ensure_ascii=False, indent=2)
            files['wiki/skill-impact.md'] = json.dumps(state['impacts'], ensure_ascii=False, indent=2)
            base['skill_impact_tail'] = files['wiki/skill-impact.md'][-6000:]
            base['wiki_paths'].append(rejected_path)
            history.append({'proposal_file': rejected_path, 'rejection': review['reason'][:2000]})
            continue
        state['skills'] = candidate
        impact['skill_diff'] = '\n'.join(difflib.unified_diff(current['skills'].splitlines(),
            skill_wiki.render_skills(candidate).splitlines(), fromfile='previous', tofile='candidate'))
        bank = output / 'wiki/state.json'
        write(bank, state)
        for name, content in wiki_files(state).items():
            save_text(output / name, content)
        write(output / 'wiki_update.json', {'paper': skill_wiki.PAPER_URL, 'maintainer_sample_ids': sorted(allowed),
            'maintainer_trace_character_cap': limit, 'proposer_turns': turn, 'review': review,
            'fully_read_files': [p for p, intervals in coverage.items() if fully_read(intervals, len(files[p]))]})
        return {**current, 'skills': skill_wiki.render_skills(candidate), 'wiki_state_path': str(bank.resolve())}
    raise RuntimeError('Wiki skill proposer exhausted its turn budget; inspect cached investigation')
