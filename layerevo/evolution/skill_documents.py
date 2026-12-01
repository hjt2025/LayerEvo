# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT

DOCUMENT_PROMPT = '''Organize repeated attempts at one training task into an intermediate
explanation document before skill reflection. Preserve all sample outcomes. Explain the
goal, successful end-to-end operating procedure, observed prerequisites, divergent failure
causes and recovery evidence. Ground every attempt summary in actual one-based step IDs.
Separate successful observations from unverified remedies. A failed action is evidence
about a precondition, not proof of impossibility. Abstract entity instances into roles.
Return {"task_summary":"...","attempts":[{"sample":1,"passed":true,
"key_steps":[1,2],"explanation":"what happened and why"}],
"successful_procedure":["ordered subgoal with prerequisite and observable result"],
"failure_causes":[{"samples":[2],"cause":"...","correction":"...",
"verified_success_sample":1}],"invariants":["observed operating condition"],
"uncertainties":["evidence limit or unverified recovery"]}.
Include every supplied sample exactly once. If no sample succeeds, successful_procedure
must be empty and every verified_success_sample must be null. A correction can cite a
successful sample only when that sample actually demonstrates it. Preserve complete
procedures rather than replacing them with generic advice.'''


def validate_document(value, records):
    fields = {'task_summary', 'attempts', 'successful_procedure', 'failure_causes', 'invariants', 'uncertainties'}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError('Return the complete intermediate document schema')
    if not isinstance(value['task_summary'], str) or not value['task_summary'].strip():
        raise ValueError('Explain the task goal')
    by_sample = {row['sample']: row for row in records}
    attempts = value['attempts']
    if not isinstance(attempts, list) or len(attempts) != len(records):
        raise ValueError('Account for every supplied attempt')
    seen = set()
    for attempt in attempts:
        if not isinstance(attempt, dict) or set(attempt) != {'sample', 'passed', 'key_steps', 'explanation'}:
            raise ValueError('Each attempt needs sample, passed, key_steps and explanation')
        sample = attempt['sample']
        if type(sample) is not int or sample not in by_sample or sample in seen:
            raise ValueError('Cite each actual sample exactly once')
        seen.add(sample)
        if type(attempt['passed']) is not bool or attempt['passed'] != by_sample[sample]['passed']:
            raise ValueError('Attempt outcome must match environment feedback')
        steps = attempt['key_steps']
        if not isinstance(steps, list) or len(steps) > 8 or any(type(i) is not int or not 1 <= i <= len(by_sample[sample]['steps']) for i in steps):
            raise ValueError('Key steps must exist in the cited sample')
        if by_sample[sample]['steps'] and not steps:
            raise ValueError('Explain each nonempty attempt using observed steps')
        if not isinstance(attempt['explanation'], str) or not attempt['explanation'].strip():
            raise ValueError('Explain every attempt')
    for key in ['successful_procedure', 'invariants', 'uncertainties']:
        if not isinstance(value[key], list) or any(not isinstance(item, str) or not item.strip() for item in value[key]):
            raise ValueError('Document procedures, conditions and uncertainty as text lists')
    successes = {row['sample'] for row in records if row['passed']}
    if bool(value['successful_procedure']) != bool(successes):
        raise ValueError('Successful procedure must agree with observed success availability')
    if not isinstance(value['failure_causes'], list):
        raise ValueError('failure_causes must be a list')
    for failure in value['failure_causes']:
        if not isinstance(failure, dict) or set(failure) != {'samples', 'cause', 'correction', 'verified_success_sample'}:
            raise ValueError('Explain failure cause, correction and verification status')
        samples = failure['samples']
        if not isinstance(samples, list) or not samples or any(type(i) is not int or i not in by_sample or by_sample[i]['passed'] for i in samples):
            raise ValueError('Failure causes must cite actual failed samples')
        verified = failure['verified_success_sample']
        if verified is not None and (type(verified) is not int or verified not in successes):
            raise ValueError('Verified correction must cite an actual successful sample')
        if any(not isinstance(failure[k], str) or not failure[k].strip() for k in ['cause', 'correction']):
            raise ValueError('Describe the cause and bounded correction')


def render_document(value, initial_observation, records):
    by_sample = {row['sample']: row for row in records}
    lines = ['# Training experience explanation', '', '## Public task context', initial_observation,
             '', '## Goal', value['task_summary'], '', '## Attempts']
    for row in value['attempts']:
        outcome = 'success' if row['passed'] else 'failure'
        lines += [f"### Sample {row['sample']} ({outcome})", f"Evidence steps {row['key_steps']}", row['explanation']]
        for number in row['key_steps']:
            step = by_sample[row['sample']]['steps'][number - 1]
            lines += [f"Step {number} action {step['action']}",
                      'Native feedback excerpt ' + step['observation'][:360]]
    lines += ['', '## Successful procedure']
    lines += [f'{i}. {step}' for i, step in enumerate(value['successful_procedure'], 1)]
    lines += ['', '## Failure causes and corrections']
    for row in value['failure_causes']:
        lines += [f"### Samples {row['samples']}", row['cause'], row['correction'],
                  f"Verification sample {row['verified_success_sample']}"]
    lines += ['', '## Operating conditions', *['- ' + item for item in value['invariants']],
              '', '## Uncertainties', *['- ' + item for item in value['uncertainties']]]
    return '\n'.join(lines) + '\n'
