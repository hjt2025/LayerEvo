"""Three-field reflection used by online v1 and its document-based v4 variant."""

import asyncio
from copy import copy
import json

from layerevo.evolution import skill_reflection_compact as compact
from layerevo.evolution.skill_documents import DOCUMENT_PROMPT, render_document, validate_document
from recipe.alfworld import arms, memory_l1
from recipe.agent_benchmarks.run_suite import ask, read
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted


def reflector(**kwargs):
    model = memory_l1.reflector(**kwargs)
    model.structured_skill_edits = True
    return model


async def analyses(model, phase, output, task_ids=None, intermediate_documents=False):
    groups = arms.training_evidence(phase, task_ids=task_ids)
    semaphore = asyncio.Semaphore(8)

    async def one(task_id, records):
        name = task_id.replace(':', '_')
        initial = read(phase / 'tasks' / name / 'sample01/initial_observation.json')['observation']
        limit = 360
        instruction = DOCUMENT_PROMPT if intermediate_documents else compact.PROMPT
        while True:
            evidence = [{**row, 'steps': [{'step': i, 'action': step['action'][:limit],
                'observation': step['observation'][:limit]} for i, step in enumerate(row['steps'], 1)]} for row in records]
            prompt = instruction + '\nPublic task context and attempts:\n' + json.dumps({
                'initial_observation': initial, 'attempts': evidence})
            if len(arms.tokenizer().encode(prompt)) <= 23500:
                break
            limit //= 2
            if limit < 24:
                raise ValueError('Compact reflection input exceeds the context budget')
        visible = None
        async with semaphore:
            if intermediate_documents:
                folder = output / 'intermediate_documents'
                def validate(value):
                    validate_document(value, records)
                    if len(arms.tokenizer().encode(render_document(value, initial, records))) > 22000:
                        raise ValueError('Intermediate document must fit the reflection context budget')
                document = await ask(model, prompt, folder / f'{name}.json', validate)
                markdown = render_document(document, initial, records)
                path = folder / f'{name}.md'
                path.write_text(markdown)
                visible = {row['sample']: set(row['key_steps']) for row in document['attempts']}
                prompt = compact.PROMPT + '\nReflect only on the document-visible evidence below:\n' + markdown
                if len(arms.tokenizer().encode(prompt)) > 23500:
                    raise ValueError('Intermediate document exceeds compact reflection context budget')
            constrained = copy(model)
            constrained.response_format = compact.reflection_format(records)
            value = await ask(constrained, prompt, output / f'{name}.json',
                              lambda v: compact.validate(v, records, visible=visible))
        result = {'task_id': task_id, **value}
        if intermediate_documents:
            result['intermediate_document_path'] = str(path.resolve())
        return result

    async def guarded(task, records):
        try:
            return await one(task, records)
        except ModelAttemptsExhausted as error:
            return {'task_id': task, '_reflection_failure': error.details}

    return await asyncio.gather(*(guarded(task, records) for task, records in groups.items()))


async def evolve(layer, model, insights, output, current=None, experience_epoch=None):
    return await memory_l1.evolve(layer, model, [compact.to_memory(row) for row in insights], output,
                                   current=current, experience_epoch=experience_epoch)
