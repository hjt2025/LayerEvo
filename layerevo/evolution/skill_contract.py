import json


FAILURE_POLICY = '''Use the environment contract as the authority for available operations,
arguments, feedback limits and completion. Tool names do not imply familiar external
semantics. Do not add tools, flags or capabilities absent from the contract.

Separate observations, conclusions and untested repairs. An empty, truncated or failed
observation describes that operation, not the whole environment. Failed attempts alone
cannot establish missing resources, impossible goals or new mandatory prerequisites.
Use them to correct a specific invocation or choose a bounded next check supported by
the contract. Keep an untested repair hypothetical, not a required runtime instruction.
Do not replace the task's completion condition with abandonment, uncertainty or absence.
Stopping requires the goal, an explicit environment terminal condition or the runtime
budget; one failed operation is not such a condition. Preserve successful procedures.
Prefer direct use of already supplied resources over repeated discovery or global scans.
Write concise steps that can be executed under the declared interaction budget.'''

REVIEW_POLICY = '''Check each changed instruction against the environment contract:
1. Can the exact operation be expressed by the provided interface and arguments?
2. Does it respect matching semantics, access scope and partial/truncated feedback?
3. Does its prerequisite or stopping condition follow from an observed result or an
explicit contract condition, rather than from failure to find or execute something?
4. Does completion mean the actual task goal and required submission, rather than an
intermediate check, a declaration of absence or a refusal?
Completion describes the final state; it does not prohibit retrieval or recovery
before that state. A no-tool-call final answer restriction applies only to the final
message, not to earlier messages. Ordinary reasoning and arithmetic in a response do
not require a calculator tool. Reject concrete contradictions, not these valid steps.
Reject a rule that fails any check. A caution is not justified merely because it is
conservative. Inspect applicability, steps, completion and recovery, not just the title.
Return the existing consistent/conflicts format; identify the exact offending rule and
instruction so it can be repaired. Do not request new citation or metadata fields.'''


def render_contract(contract):
    if not isinstance(contract, dict) or not contract.get('interface') or not contract.get('completion'):
        raise ValueError('Environment contract requires an interface and completion')
    return ('\nEnvironment contract (adapter-supplied runtime facts):\n'
            + json.dumps(contract, ensure_ascii=False, sort_keys=True) + '\n' + FAILURE_POLICY)


def bind_contract(model, contract):
    text = render_contract(contract)
    previous = getattr(model, 'l1_method_instructions', None)
    if previous is not None and previous != text:
        raise ValueError('Cannot change the environment contract during an experiment')
    if previous is None:
        model.base_protocol += text
    model.l1_method_instructions = text
    model.skill_review_instructions = REVIEW_POLICY
    model.skill_uses_failure_lessons = True
