# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT

from copy import deepcopy
import re

PAPER_URL = 'https://arxiv.org/html/2608.27454v1'

MAINTAINER = '''Compile training execution experience into a persistent wiki. Compare
successful procedures and failed action sequences, diagnose causes, and inspect whether
active skills helped or caused problems. Preserve historical evidence, refine existing
patterns, and add meaningful new ones. A pattern describes applicability, cause, observed
action sequences, completion checks, recovery and uncertainty. Cite supplied trace IDs
in evidence metadata. Treat unverified fixes as hypotheses. Keep pages concise.
Return {"create_patterns":[{"name":"pattern-name.md","content":"markdown page",
"evidence":["e01:t0001"]}],"update_patterns":[{"name":"existing.md",
"edits":[{"op":"append","content":"new evidence"}],"evidence":["e01:t0002"]}],
"update_index":"complete markdown catalog","append_log":"iteration findings"}.
The index links every pattern as [name](wiki/patterns/name.md), describing its issue,
cause and bounded remedy. Edits use append (content), replace or insert_after (target
and content). Targets must match exactly once. Keep the complete wiki within 32000
characters by consolidating existing pages. All observations are from training tasks.'''

PROPOSER = '''Develop one skill update using the persistent wiki and immutable training
traces. The supplied index and impact tracker describe existing patterns and previous
interventions. Read relevant pattern pages and inspect at least four complete trace views
before proposing a change. Views retain all action steps with bounded observation and
model-output excerpts. Full raw traces are available separately. Use read_file with character offset and length to page
through long files. Tool responses report file length and continuation offset. Briefly
record useful findings in reason so they remain available when old read text leaves
context. Read every motivating pattern page. Prefer refining a partially correct skill.
Return one JSON tool request per turn, either
{"tool":"read_file","path":"wiki/patterns/name.md","offset":0,"length":12000,
"reason":"what to investigate"}, or {"tool":"finish","proposal":{...}}.
A proposal has one of these schemas
{"action":"create","name":"general_skill","skill_md":"complete markdown skill",
"purpose_md":"origin, motivating patterns and change history",
"patterns":["pattern-name.md"]}
{"action":"patch","name":"existing_skill","edits":[{"op":"replace",
"target":"exact unique span","content":"replacement"}],"purpose_md":"updated rationale",
"patterns":["pattern-name.md"]}
{"action":"no_action","reason":"why current skills suffice"}.
Propose an atomic change targeting a single skill. Use observed preconditions and
completion feedback. Abstract instance names into roles. Put trace references in
PURPOSE and wiki metadata. Runtime skills should contain executable reusable guidance.
Skills start with YAML frontmatter delimited by --- lines, containing name and description.
The unquoted frontmatter name must match the proposal name. Use Applicability, Exclusions,
Instructions sections. The complete active skill library is limited to 12000 characters.
Training outcome changes describe sampled associations. No held-out feedback is supplied.'''


def patch_text(text, edits):
    if not isinstance(edits, list) or not edits:
        raise ValueError('Supply nonempty document edits')
    for edit in edits:
        if not isinstance(edit, dict) or edit.get('op') not in {'append', 'replace', 'insert_after'}:
            raise ValueError('Supported edits are append, replace and insert_after')
        op = edit['op']
        expected = {'op', 'content'} if op == 'append' else {'op', 'target', 'content'}
        if set(edit) != expected or not isinstance(edit['content'], str) or not edit['content'].strip():
            raise ValueError('Provide the exact edit schema and substantive content')
        if op == 'append':
            text = text.rstrip() + '\n\n' + edit['content']
        else:
            target = edit['target']
            if not isinstance(target, str) or not target or text.count(target) != 1:
                raise ValueError('Patch target must match exactly once')
            replacement = edit['content'] if op == 'replace' else target + '\n' + edit['content']
            text = text.replace(target, replacement, 1)
    return text


def empty_wiki():
    return {'epoch': 0, 'patterns': {}, 'index': '', 'logs': [], 'impacts': [], 'skills': {}}


def apply_wiki_update(previous, value, epoch, allowed):
    if not isinstance(value, dict) or set(value) != {'create_patterns', 'update_patterns', 'update_index', 'append_log'}:
        raise ValueError('Return pattern creation, patches, complete index and iteration log')
    if any(not isinstance(value[k], str) for k in ['update_index', 'append_log']) or not value['append_log'].strip():
        raise ValueError('Index and iteration findings must be text')
    state = deepcopy(previous)
    touched = set()
    for key in ['create_patterns', 'update_patterns']:
        if not isinstance(value[key], list):
            raise ValueError('Pattern operations must be lists')
        for row in value[key]:
            expected = {'name', 'content', 'evidence'} if key == 'create_patterns' else {'name', 'edits', 'evidence'}
            if not isinstance(row, dict) or set(row) != expected:
                raise ValueError('Each pattern operation needs its exact schema and evidence')
            name = row['name']
            if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,79}\.md', name) or name in touched:
                raise ValueError('Use a unique safe pattern filename')
            touched.add(name)
            refs = row['evidence']
            if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in allowed for ref in refs):
                raise ValueError('Pattern changes require actual supplied training trace IDs')
            if key == 'create_patterns':
                if name in state['patterns'] or not isinstance(row['content'], str) or not row['content'].strip():
                    raise ValueError('Create a substantive new pattern, patch existing ones')
                state['patterns'][name] = {'content': row['content'], 'evidence': list(dict.fromkeys(refs))}
            else:
                if name not in state['patterns']:
                    raise ValueError('Patch an existing pattern')
                page = state['patterns'][name]
                page['content'] = patch_text(page['content'], row['edits'])
                page['evidence'] = list(dict.fromkeys(page['evidence'] + refs))
    links = re.findall(r'\]\(wiki/patterns/([^()]+)\)', value['update_index'])
    if set(links) != set(state['patterns']):
        raise ValueError('The complete index must link every actual pattern')
    state['index'] = value['update_index']
    state['logs'].append({'epoch': epoch, 'findings': value['append_log']})
    state['epoch'] = epoch
    if len(state['index']) + sum(len(page['content']) for page in state['patterns'].values()) > 32000:
        raise ValueError('Consolidate wiki pages within the context budget')
    return state


def render_skills(skills):
    return '\n\n'.join(row['skill_md'] for _, row in sorted(skills.items()))


def apply_skill_proposal(skills, proposal, patterns):
    if not isinstance(proposal, dict):
        raise ValueError('Skill proposal must be an object')
    action = proposal.get('action')
    if action == 'no_action':
        if set(proposal) != {'action', 'reason'} or not isinstance(proposal['reason'], str) or not proposal['reason'].strip():
            raise ValueError('Explain no_action')
        return deepcopy(skills)
    expected = {'action', 'name', 'purpose_md', 'patterns', 'skill_md' if action == 'create' else 'edits'}
    if action not in {'create', 'patch'} or set(proposal) != expected:
        raise ValueError('Return one atomic create, patch or no_action proposal')
    name, refs = proposal['name'], proposal['patterns']
    if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,79}', name):
        raise ValueError('Use a safe snake_case skill name')
    if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in patterns for ref in refs):
        raise ValueError('Skills must cite actual wiki patterns')
    if not isinstance(proposal['purpose_md'], str) or not proposal['purpose_md'].strip():
        raise ValueError('Document the origin and rationale in PURPOSE')
    if action == 'create':
        if name in skills:
            raise ValueError('Patch an existing skill instead of overwriting it')
        text = proposal['skill_md']
    else:
        if name not in skills:
            raise ValueError('Cannot patch an absent skill')
        text = patch_text(skills[name]['skill_md'], proposal['edits'])
    if not isinstance(text, str) or not text.startswith('---\n'):
        raise ValueError('SKILL.md needs YAML frontmatter')
    pieces = text.split('---', 2)
    if len(pieces) != 3 or not re.search(r'^name:\s*' + re.escape(name) + r'\s*$', pieces[1], re.M) or not re.search(r'^description:\s*\S', pieces[1], re.M):
        raise ValueError('Frontmatter must declare the actual name and description')
    if any(not re.search(r'^##\s+' + heading + r'\s*$', pieces[2], re.M | re.I) for heading in ['Applicability', 'Exclusions', 'Instructions']):
        raise ValueError('Include applicability, exclusions and operating instructions')
    if re.search(r'\be\d{2}:t\d{4}\b', text):
        raise ValueError('Trace IDs belong in provenance metadata')
    candidate = deepcopy(skills)
    candidate[name] = {'skill_md': text, 'purpose_md': proposal['purpose_md'], 'patterns': list(refs)}
    if len(render_skills(candidate)) > 12000:
        raise ValueError('Active skill library exceeds 12000 characters')
    return candidate
