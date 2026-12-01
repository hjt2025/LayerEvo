from copy import deepcopy
import hashlib

from layerevo.evolution.skill_contract import bind_contract


VERSION = 'scoped-skills-with-training-replay-v26'
POLICY = '''Learn a small, conditional procedure rather than a collection of warnings.
For each edit, identify the recurring task structure, the observation that activates
the procedure, the operation, and a check tied to the user's goal. If the activation
condition is absent, leave the ordinary workflow unchanged. Prefer modifying an
overlapping rule over adding another one. Preserve unrelated useful procedures.

Do not turn one task's entities, numbers, paths or accidental actions into universal
requirements. Preserve real interface syntax and necessary mathematical relationships;
parameterize instance values. Do not reinterpret a runtime error as a domain law.
Do not insert guessed APIs, speculative repairs or placeholder instructions. A failure
may narrow or correct a rule but cannot prove a replacement procedure works.

Distinguish operation success, artifact creation, and verified task success. A file,
nonempty response, clean execution or plausible explanation alone is not completion.
Before an irreversible action or final submission, check the required goal, operands,
conditions, units, boundaries and output representation using available observations.
Prefer cheap checks targeted at the actual requirement; do not require exhaustive
scans, extra tools, or checks the interface cannot perform. Verification must occur
before the interface's terminal action. Submit promptly once the goal is supported.
Propose exactly one add, modify or delete operation per update.
Keep applicability explicit and steps concise. Do not copy this entire policy into
the runtime skill. Edit only the most important supported defect or missing procedure.'''

REVIEW = '''Additionally compare changed rules with the previous library. Reject:
instance-specific constants generalized into instructions; invented APIs; changed
mathematical conditions; missing applicability; unrelated behavior changes; checks
that only establish execution rather than goal completion; unverified repairs made
mandatory; and conflicts between overlapping rules. A longer rule is not evidence
of improvement. Preserve working behavior and use the existing review format.'''


def bind_policy(model, contract):
    previous = getattr(model, 'generalization_contract', None)
    if previous is not None:
        if previous != contract:
            raise ValueError('Cannot change the v2.6 environment contract')
        return
    bind_contract(model, contract)
    model.base_protocol += '\n' + POLICY
    model.l1_method_instructions += '\n' + POLICY
    model.skill_review_instructions += '\n' + REVIEW
    model.max_skill_actions = 1
    model.generalization_contract = deepcopy(contract)


def select_anchors(rows, task_ids, maximum=16):
    ids = set(task_ids)
    if not ids or maximum < 2:
        raise ValueError('Replay requires training tasks and at least two anchors')
    groups = {task: [] for task in ids}
    for row in rows:
        if row['task_id'] not in ids:
            raise ValueError('Replay evidence must contain training tasks only')
        if type(row['passed']) is not bool:
            raise ValueError('Replay evidence requires Boolean environment outcomes')
        groups[row['task_id']].append(row['passed'])
    if any(not outcomes for outcomes in groups.values()):
        raise ValueError('Missing training outcomes for replay selection')
    def rank(task):
        return (-sum(groups[task])/len(groups[task]),
                hashlib.sha256(task.encode()).hexdigest())
    supported = sorted((task for task in ids if any(groups[task])), key=rank)
    unresolved = sorted((task for task in ids if not any(groups[task])), key=rank)
    chosen = supported[:maximum//2] + unresolved[:maximum//2]
    remaining = sorted(ids - set(chosen), key=rank)
    chosen += remaining[:maximum-len(chosen)]
    return {task: 'observed_success' if any(groups[task]) else 'unresolved' for task in chosen}


def compare_replay(anchors, parent, candidate, samples=2):
    expected = {(task, sample) for task in anchors for sample in range(1, samples+1)}
    def index(rows):
        result = {}
        for row in rows:
            key = (row['task_id'], row['sample'])
            if key in result or type(row['passed']) is not bool:
                raise ValueError('Duplicate or invalid replay outcome')
            result[key] = row['passed']
        if set(result) != expected:
            raise ValueError('Replay must evaluate both policies on identical tasks and samples')
        return result
    old, new = index(parent), index(candidate)
    strata = {}
    for group in sorted(set(anchors.values())):
        keys = [key for key in expected if anchors[key[0]] == group]
        strata[group] = {'total': len(keys), 'parent_passed': sum(old[key] for key in keys),
                         'candidate_passed': sum(new[key] for key in keys)}
    return {'accepted': all(row['candidate_passed'] >= row['parent_passed'] for row in strata.values()),
            'strata': strata, 'parent_passed': sum(old.values()),
            'candidate_passed': sum(new.values()), 'total': len(expected),
            'gained': sum(new[key] and not old[key] for key in expected),
            'lost': sum(old[key] and not new[key] for key in expected),
            'selection_data': 'training only; stochastic replay is not a proof of generalization'}
