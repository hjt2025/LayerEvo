import asyncio
import json

from layerevo.evolution.skill_documents import DOCUMENT_PROMPT, render_document, validate_document
from layerevo.evolution.skill_memory import REFLECTION
from recipe.alfworld import arms, memory_l1
from recipe.alfworld.memory_l1 import evolve, reflector
from recipe.agent_benchmarks.run_suite import ask, read


def validate_document_reflection(value, document, records):
    memory_l1.validate_reflection(value, records)
    visible = {row['sample']: set(row['key_steps']) for row in document['attempts']}
    for pair in value['comparisons']:
        for kind in ['success', 'failure']:
            sample, step = pair[kind + '_sample'], pair[kind + '_step']
            if sample is not None and step not in visible[sample]:
                raise ValueError('Reflection must cite evidence visible in the intermediate document')
    procedure = value['procedure']
    if procedure['success_sample'] is not None and any(i not in visible[procedure['success_sample']] for i in procedure['evidence_steps']):
        raise ValueError('Successful procedure must cite document-visible evidence')


async def analyses(model, phase, output, task_ids=None):
    groups = arms.training_evidence(phase) if task_ids is None else arms.training_evidence(phase, task_ids=task_ids)
    semaphore = asyncio.Semaphore(8)

    async def one(task_id, records):
        initial = read(phase / 'tasks' / task_id.replace(':', '_') / 'sample01/initial_observation.json')['observation']
        limit = 360
        while True:
            evidence = [{**row, 'steps': [{'step': i, 'action': step['action'],
                          'observation': step['observation'][:limit]} for i, step in enumerate(row['steps'], 1)]}
                        for row in records]
            prompt = DOCUMENT_PROMPT + '\n' + json.dumps({'initial_observation': initial, 'attempts': evidence})
            if len(arms.tokenizer().encode(prompt)) <= 23500:
                break
            limit //= 2
            if limit < 24:
                raise ValueError('Intermediate explanation input exceeds context budget')
        name = task_id.replace(':', '_')
        folder = output / 'intermediate_documents'
        async with semaphore:
            def validate(value):
                validate_document(value, records)
                if len(arms.tokenizer().encode(render_document(value, initial, records))) > 22000:
                    raise ValueError('Use fewer key steps and concise explanations within the document budget')
            document = await ask(model, prompt, folder / f'{name}.json', validate)
            markdown = render_document(document, initial, records)
            path = folder / f'{name}.md'
            temporary = path.with_suffix('.tmp')
            temporary.write_text(markdown)
            temporary.replace(path)
            prompt = (REFLECTION + '\nComparison schema\n'
                '{"success_sample":1,"failure_sample":2,"success_step":5,"failure_step":4,'
                '"difference":"observed divergence","lesson":"bounded reusable procedure"}\n'
                'Reflect on the intermediate explanation below. Preserve the cited sample and step '
                'indices. Distinguish verified procedures from unverified recovery.\n' + markdown)
            if len(arms.tokenizer().encode(prompt)) > 23500:
                raise ValueError('Intermediate explanation exceeds reflection context budget')
            value = await ask(memory_l1.evidence_reflector(model, records), prompt, output / f'{name}.json',
                              lambda v: validate_document_reflection(v, document, records))
        return {'task_id': task_id, **value, 'intermediate_document_path': str(path.resolve())}

    return await asyncio.gather(*(one(task, records) for task, records in groups.items()))
