"""Evidence-linked procedure catalog and a three-part operating guide."""

from copy import deepcopy
import json
import re

PARTS = {'principles': 'General Execution Principles', 'workflows': 'Task Workflows',
         'recovery': 'Failure Recovery'}

CATALOG_PROMPT = '''Update the catalog from training evidence. Return add, modify, delete lists.
Add: goal, conditions, steps, completion, recovery, evidence. Do not supply an ID;
the host assigns it. Modify: the same fields plus one existing catalog ID. Delete:
an existing ID, evidence, reason. Keep untouched procedures. Correct, merge or delete
only with evidence; deletion must cite new evidence. Preserve full successful paths,
conditional alternatives and full-goal completion. Use role variables and observed
commands; mark unverified remedies as hypotheses. Keep changes concise. No expert
content or held-out feedback is supplied.'''

GUIDE_PROMPT = '''Write ONLY the requested section body of ONE operating guide.
Return only {"paragraphs":["instruction paragraph", "next instruction paragraph"]}.
Write actionable sentences, not headings. Principles: practices shared across workflows, no specific
task solutions. Workflows: each supported goal, conditions, ordered subgoals and completion.
Recovery: failure, supported remedy and subgoal to resume. Preserve distinct procedures,
conditional branches and final delivery/quantity requirements. Avoid repetition and concrete
entity instances. No document title, outer section headings or metadata. Include actual
instructions, not just a heading. Raw task/action/feedback overrides a mistaken catalog.
Do not infer prerequisites from incidental actions in a successful path. Preserve useful
content supported by other evidence batches. Fix review defects using the supplied raw
evidence; remove unsupported claims rather than inventing replacements. State evidence
gaps briefly. Respect the character budget; do not pad.'''


def runtime_catalog(procedures):
    return [{key: deepcopy(row[key]) for key in
             ('goal', 'conditions', 'steps', 'completion', 'recovery')} for row in procedures]


def without_identifiers(value):
    if isinstance(value, str):
        return re.sub(r'\b[mp]\d{3,}\b', '[internal reference]', value, flags=re.I)
    if isinstance(value, list):
        return [without_identifiers(row) for row in value]
    if isinstance(value, dict):
        return {key: without_identifiers(item) for key, item in value.items()
                if key not in ('id', 'record_id', 'source_task_id', 'source_phase', 'task_id')}
    return value


def validate_body(value, limit):
    if set(value) != {'text'} or not isinstance(value['text'], str) or not 1 <= len(value['text']) <= limit:
        raise ValueError('Return one bounded Markdown section body')
    text = value['text']
    if re.search(r'\b[mp]\d{3,}\b|alfworld:|trial_T|game\.tw-pddl', text, flags=re.I):
        raise ValueError('Remove internal identifiers; write reusable instructions')
    body = re.sub(r'^\s*#{1,6}[^\n]*(?:\n|$)', '', text, flags=re.M)
    if len(body.strip()) < 40:
        raise ValueError('Write section instructions, not only a document title or heading')
    if re.search(r'^\s*#{1,2}\s', text, flags=re.M):
        raise ValueError('Return section body only; subheadings must use ### or deeper')


def section_text(value, limit):
    if set(value) != {'paragraphs'} or not isinstance(value['paragraphs'], list) or not 1 <= len(value['paragraphs']) <= 12:
        raise ValueError('Return 1..12 instruction paragraphs only')
    if any(not isinstance(text, str) or not text.strip() for text in value['paragraphs']):
        raise ValueError('Every paragraph must contain instructions')
    text = '\n\n'.join(value['paragraphs'])
    validate_body({'text': text}, limit)
    return text


def apply_catalog(original, patch, known, fresh):
    if set(patch) != {'add', 'modify', 'delete'} or not all(isinstance(v, list) for v in patch.values()):
        raise ValueError('Return add, modify, delete lists')
    rows = {row['id']: deepcopy(row) for row in original}
    next_id = max((int(key[1:]) for key in rows), default=0) + 1
    touched = set()
    fields = {'goal', 'conditions', 'steps', 'completion', 'recovery', 'evidence'}
    for operation in ('delete', 'modify', 'add'):
        for change in patch[operation]:
            required = fields if operation == 'add' else fields | {'id'}
            if operation == 'delete': required = {'id', 'evidence', 'reason'}
            if not isinstance(change, dict) or set(change) != required:
                raise ValueError('Malformed procedure change; additions have no ID')
            refs = change['evidence']
            if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in known for ref in refs):
                raise ValueError('Cite actual training memory')
            if operation == 'add':
                key = f'p{next_id:03d}'
                next_id += 1
            else:
                key = change['id']
                if not isinstance(key, str) or key not in {row['id'] for row in original} or key in touched:
                    raise ValueError('Modify/delete must choose one existing catalog ID once')
                touched.add(key)
            if operation == 'delete':
                if not isinstance(change['reason'], str) or not change['reason'].strip() or not set(refs) & fresh:
                    raise ValueError('Deletion needs a reason and new evidence')
                del rows[key]
                continue
            for name in fields - {'steps', 'evidence'}:
                if not isinstance(change[name], str) or not change[name].strip():
                    raise ValueError('Procedure fields must be nonempty text')
            if not isinstance(change['steps'], list) or not 1 <= len(change['steps']) <= 12 or any(not isinstance(v, str) or not v.strip() for v in change['steps']):
                raise ValueError('Use 1..12 ordered subgoals')
            row = {**deepcopy(change), 'id': key}
            if operation == 'modify': row['evidence'] = sorted(set(rows[key]['evidence']) | set(refs))
            rows[key] = row
    result = list(rows.values())
    if len(result) > 12 or len(json.dumps(result, ensure_ascii=False)) > 18000:
        raise ValueError('Keep at most 12 concise procedures within 18000 metadata characters')
    return result


def catalog_format(original=(), known=()):
    text = {'type': 'string', 'minLength': 1}
    ids = [row['id'] for row in original]
    target = {'type': 'string', 'enum': ids} if ids else {'type': 'null'}
    reference = {'type': 'string', 'enum': sorted(known)} if known else text
    refs = {'type': 'array', 'minItems': 1, 'maxItems': 12, 'items': reference}
    def obj(fields):
        return {'type': 'object', 'additionalProperties': False, 'required': list(fields), 'properties': fields}
    fields = {**{key: text for key in ['goal', 'conditions', 'completion', 'recovery']},
              'steps': {'type': 'array', 'minItems': 1, 'maxItems': 12, 'items': text}, 'evidence': refs}
    schema = obj({'add': {'type': 'array', 'maxItems': 6, 'items': obj(fields)},
        'modify': {'type': 'array', 'maxItems': min(12, len(ids)), 'items': obj({'id': target, **fields})},
        'delete': {'type': 'array', 'maxItems': min(12, len(ids)),
                   'items': obj({'id': target, 'evidence': refs, 'reason': text})}})
    return {'type': 'json_schema', 'json_schema': {'name': 'procedure_patch', 'strict': True, 'schema': schema}}


def render(parts):
    return '# Task Operation Guide\n\n' + '\n\n'.join(f'## {title}\n\n{parts[key]}' for key, title in PARTS.items())
