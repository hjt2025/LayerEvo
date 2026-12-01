from copy import copy, deepcopy
import json
import re

from layerevo.evolution import skill_memory
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import ask, write

VERSION = 'short-three-part-guide-success-and-failure-v1'
MAX_CHARACTERS = 4000
SECTIONS = {'locate': 'Locate evidence', 'verify': 'Verify and compute',
            'submit': 'Submit the answer or artifact'}
PROMPT = '''Improve a short, coherent task guide using the current training experience.
Organize it into locate evidence -> verify and compute -> submit the answer/artifact.
Success procedures support positive steps. Observed failures also support corrections
and preventative rules, including when every attempt failed. Distinguish actual tool
feedback from intended actions. An untested suggestion is not a proven fix: include a
correction only when justified by observed evidence or the public tool contract.
A failed search never proves absent data. Do not prescribe calculations irrelevant to
the question, invent tools, memorize answers/filenames/years, or add extra mandatory
searches when the needed evidence is already available. Address completion and output
errors as well as retrieval errors. Preserve useful existing rules, remove redundancy
and contradictions, and generalize across tasks. Keep runtime instructions easy to follow.
FIRST choose explicit add/modify/delete operations. Return only
{"actions":[{"action":"add|modify|delete","section":"locate|verify|submit",
"target":"exact existing rule; empty for add","text":"new rule; empty for delete"}]}.
At most 6 actions. No no_op. The program applies exact edits and renders the guide.
Do not write memory IDs or citations. Each section has at most 6 rules; the complete
rendered guide must fit 4000 characters. Use concise, actionable English.'''


def sections(entries):
    result = {key: [] for key in SECTIONS}
    for entry in entries:
        if set(entry) != {'id', 'rules'} or entry['id'] not in result:
            raise ValueError('Short guide cannot resume a different skill representation')
        result[entry['id']] = list(entry['rules'])
    return result


def render(guide):
    return '\n\n'.join('## '+title+'\n'+'\n'.join('- '+rule for rule in guide[key])
                       for key, title in SECTIONS.items())


def apply(guide, payload):
    if set(payload) != {'actions'} or not isinstance(payload['actions'], list) or not 1 <= len(payload['actions']) <= 6:
        raise ValueError('Return 1..6 explicit guide edits')
    result = deepcopy(guide); touched = set()
    for edit in payload['actions']:
        if set(edit) != {'action', 'section', 'target', 'text'}:
            raise ValueError('Each edit needs action, section, target and text')
        kind, section, target, text = (edit[k] for k in ['action', 'section', 'target', 'text'])
        if kind not in {'add', 'modify', 'delete'} or section not in SECTIONS:
            raise ValueError('Use add/modify/delete within locate/verify/submit')
        if not isinstance(target, str) or not isinstance(text, str):
            raise ValueError('Rule targets and text must be strings')
        if kind == 'add':
            if target or not text.strip():
                raise ValueError('Add needs an empty target and a nonempty new rule')
            result[section].append(text.strip())
        else:
            if target not in guide[section] or (section, target) in touched:
                raise ValueError('Modify/delete must target one untouched existing rule exactly')
            touched.add((section, target))
            if (kind == 'delete' and text) or (kind == 'modify' and (not text.strip() or text.strip() == target)):
                raise ValueError('Delete has no replacement; modify must change the rule')
            index = result[section].index(target)
            if kind == 'delete': result[section].pop(index)
            else: result[section][index] = text.strip()
    rules = [rule for values in result.values() for rule in values]
    if any(len(values) > 6 for values in result.values()) or len(render(result)) > MAX_CHARACTERS:
        raise ValueError('Guide exceeds 6 rules per section or 4000 characters; merge, shorten or delete')
    if len({re.sub(r'\s+', ' ', rule).casefold() for rule in rules}) != len(rules):
        raise ValueError('Duplicate rules must be merged')
    if re.search(r'\bUID\d+\b|treasury_bulletin_\d{4}|/home/tsinghua/|\bm\d{4}\b', render(result)):
        raise ValueError('Use abstract roles rather than training identities, file paths or memory IDs')
    return result


def proposal_format():
    fields = {'action': {'type': 'string', 'enum': ['add', 'modify', 'delete']},
        'section': {'type': 'string', 'enum': list(SECTIONS)},
        'target': {'type': 'string'}, 'text': {'type': 'string'}}
    return {'type': 'json_schema', 'json_schema': {'name': 'short_guide_edits', 'strict': True,
        'schema': {'type': 'object', 'additionalProperties': False, 'required': ['actions'],
            'properties': {'actions': {'type': 'array', 'minItems': 1, 'maxItems': 6,
                'items': {'type': 'object', 'additionalProperties': False,
                    'properties': fields, 'required': list(fields)}}}}}}


def review_format():
    return {'type': 'json_schema', 'json_schema': {'name': 'short_guide_review', 'strict': True,
        'schema': {'type': 'object', 'additionalProperties': False, 'required': ['consistent', 'issues'],
            'properties': {'consistent': {'type': 'boolean'},
                'issues': {'type': 'array', 'items': {'type': 'string'}}}}}}


def validate_review(value):
    if set(value) != {'consistent', 'issues'} or type(value['consistent']) is not bool:
        raise ValueError('Return consistent and issues')
    if not isinstance(value['issues'], list) or any(not isinstance(x, str) or not x.strip() for x in value['issues']):
        raise ValueError('Issues must contain substantive strings')
    if value['consistent'] != (not value['issues']):
        raise ValueError('The consistency flag must agree with the issues')


async def evolve(layer, model, insights, output, current=None, experience_epoch=None):
    if layer != 'L1':
        raise ValueError('Short guide optimizer supports L1 only')
    from recipe.agent_benchmarks.run_suite import read
    from recipe.agent_benchmarks.provider import tokenizer
    previous = read(current['skill_memory_path']) if current.get('skill_memory_path') else []
    records = skill_memory.merge_experiences(previous, insights, experience_epoch)
    bank = output/'experience_memory.json'; write(bank, records)
    state = {**deepcopy(current), 'skill_memory_path': str(bank.resolve())}
    guide = sections(current['skill_entries'])
    experiences = [{key: deepcopy(row[key]) for key in
        ['applicability', 'successful_procedure', 'other_reflection']} for row in insights]
    if not any(row['successful_procedure'] or row['other_reflection']['observed_problems'] for row in experiences):
        write(output/'skill_update.json', {'skipped': True, 'reason': 'no_observed_signal'})
        return state
    context = {'tool_protocol': model.base_protocol, 'current_guide': guide,
               'current_training_experiences': experiences}
    issues = []
    for repair in range(1, 4):
        folder = output/f'guide_attempt{repair:02d}'
        prompt = PROMPT+'\n'+json.dumps({**context, 'previous_review_issues': issues}, ensure_ascii=False)
        if len(tokenizer().encode(prompt)) > getattr(model, 'reflection_input_tokens', 23500):
            raise ValueError('Complete guide update exceeds context; do not truncate training experience')
        proposer = copy(model); proposer.response_format = proposal_format()
        reviewer = copy(model); reviewer.response_format = review_format()
        try:
            proposal = await ask(proposer, prompt, folder/'edits.json', lambda p: apply(guide, p))
            candidate = apply(guide, proposal)
            review_prompt = ('Audit the complete guide against the public tool contract and training '
                'experience. Preserve supported existing rules. Check new/modified rules for unsupported '
                'claims, invented tools, redundant mandatory searches, irrelevant formula workflows and '
                'contradictions. Failure-derived preventative rules ARE allowed when justified by actual '
                'feedback or contract. Do not approve hypothetical repairs as demonstrated solutions. '
                'The three sections should lead toward completing and submitting the requested answer '
                'or artifact. Return {"consistent":true,"issues":[]} or false with concrete issues.\n'
                +json.dumps({**context, 'edits': proposal['actions'], 'candidate_guide': candidate}, ensure_ascii=False))
            if len(tokenizer().encode(review_prompt)) > getattr(model, 'reflection_input_tokens', 23500):
                raise ValueError('Complete guide review exceeds context')
            review = await ask(reviewer, review_prompt, folder/'review.json', validate_review)
        except ModelAttemptsExhausted as error:
            write(output/'skipped.json', {'reason': 'model_attempt_limit', 'details': error.details,
                                        'experience_preserved': True})
            return state
        if review['consistent']:
            entries = [{'id': key, 'rules': candidate[key]} for key in SECTIONS]
            write(output/'skill_update.json', {'version': VERSION, 'edits': proposal['actions'],
                'review': review, 'entries': entries, 'runtime_characters': len(render(candidate))})
            return {**state, 'skill_entries': entries, 'skills': render(candidate)}
        issues = review['issues']
    write(output/'skipped.json', {'reason': 'three_content_reviews_failed', 'issues': issues,
                                'experience_preserved': True})
    return state
