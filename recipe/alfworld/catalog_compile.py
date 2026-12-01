"""Ground catalog guide writing and repairs in the original training feedback."""

import json
from pathlib import Path

from layerevo.evolution import procedure_guide as catalog
from recipe.alfworld import arms, memory_l1
from recipe.alfworld.online_l1 import checked_record
from recipe.agent_benchmarks.run_suite import read, write


def raw_context(guide, records):
    evidence = []
    for row in records:
        raw = guide.raw_evidence(row, 1200)
        for attempt in raw['attempts']:
            folder = Path(row['source_phase']) / 'tasks' / row['source_task_id'].replace(':', '_') / f"sample{attempt['sample']:02d}"
            result = folder / 'result.json'
            attempt['environment_success'] = read(result)['passed'] if result.exists() else None
            proc = row['successful_procedure']
            cited = set(proc['evidence']['steps']) if proc and proc['evidence']['sample'] == attempt['sample'] else set()
            for index, step in enumerate(attempt['steps'], 1):
                # Retain every action and terminal feedback, with shorter incidental observations.
                if index not in cited and index < len(attempt['steps']) - 1:
                    step['observation'] = step['observation'][:120]
        evidence.append(catalog.without_identifiers(raw))
    return evidence


AUDIT_SCOPE = '''Only flag a concrete defect actually present in the quoted guide.
Quote its wording and explain the contradiction with raw task/action/feedback. Do not
invent a defect or require this guide to solve every task in the evidence batch.
Incidental detours in a successful trajectory are not prerequisites. A failed action
does not prove an action impossible. No evidence IDs or source metadata are required.'''


async def compile_guide(model, procedures, records, current, output, guide, ask):
    parts = {key: '' for key in catalog.PARTS}
    parts.update({row['id']: row['text'] for row in current['skill_entries']})
    contract = arms.system_prompt(include_initial_skill=False)
    refs = {ref for row in procedures for ref in row['evidence']}
    evidence = raw_context(guide, [row for row in records if row['task_id'] in refs])
    visible_catalog = catalog.without_identifiers(catalog.runtime_catalog(procedures))
    issues = []
    for repair in range(guide.MAX_REPAIRS + 1):
        folder = output / f'compile{repair:02d}'
        checked_record(folder / 'input.json', {'parts': parts, 'issues': issues, 'catalog': procedures})
        for key in catalog.PARTS:
            pending = list(evidence)
            batch_index = 0
            while pending or batch_index == 0:
                context = {'part': key, 'catalog': visible_catalog,
                    'current_guide': catalog.without_identifiers(catalog.render(parts)),
                    'character_budget': guide.PART_BUDGET,
                    'issues': catalog.without_identifiers(issues), 'base_protocol': contract}
                prefix = catalog.GUIDE_PROMPT + '\n' + json.dumps(context)
                batch = memory_l1.organization_batches(pending, prefix)[0] if pending else []
                context['raw_evidence'] = batch
                prompt = catalog.GUIDE_PROMPT + '\n' + json.dumps(context)
                if len(arms.tokenizer().encode(prompt)) > 24000:
                    raise ValueError('Guide writing context exceeds budget')
                writer = guide.constrained(model, guide.schema('guide_part', {'paragraphs': {
                    'type': 'array', 'minItems': 1, 'maxItems': 12,
                    'items': {'type': 'string', 'minLength': 1}}}))
                writer.reflection_system_prompt = 'Write the requested section as complete actionable instruction paragraphs in JSON. No headings or metadata.'
                writer.max_tokens = 8192
                path = folder / (f'{key}.json' if batch_index == 0 else f'{key}_batch{batch_index + 1:02d}.json')
                value = await ask(writer, prompt, path, lambda v: catalog.section_text(v, guide.PART_BUDGET))
                parts[key] = catalog.section_text(value, guide.PART_BUDGET)
                pending = pending[len(batch):]
                batch_index += 1
        text = catalog.render(parts)
        if len(text) > guide.MAX_CHARACTERS:
            raise ValueError('Whole guide exceeds character budget')
        prefix = guide.AUDIT + '\n' + AUDIT_SCOPE + '\n' + json.dumps({'guide': text,
            'previous_accepted_guide': current['skills'], 'base_protocol': contract})
        batches = memory_l1.organization_batches(evidence, prefix) or [[]]
        reviewer = guide.constrained(model, guide.schema('guide_review', {'consistent': {'type': 'boolean'},
            'issues': {'type': 'array', 'maxItems': 6, 'items': {'type': 'string', 'minLength': 1, 'maxLength': 500}}}))
        reviews = [await ask(reviewer, prefix + '\nRaw evidence:\n' + json.dumps(batch),
            folder / f'review{index:02d}.json', guide.validate_review) for index, batch in enumerate(batches, 1)]
        issues = list(dict.fromkeys(issue for review in reviews for issue in review['issues']))[:12]
        write(output / 'guide_progress.json', {'repair': repair, 'consistent': not issues, 'issues': issues})
        if not issues:
            (output / 'SKILL.md').write_text(text + '\n')
            return text, [{'id': key, 'text': parts[key]} for key in catalog.PARTS]
    return None
