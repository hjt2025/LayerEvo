"""Environment-contract validation, generalization policies, and skill size/deletion guards."""

from __future__ import annotations

from copy import deepcopy
import json
import re

from benchmarks.registry import native as native_adapter
from layerevo.protocol import MAX_CONTEXT_TOKENS

DEFAULT_MAX_SKILL_CHARACTERS = 8000
DEFAULT_MAX_SINGLE_SKILL_CHARACTERS = 1200
DEFAULT_MAX_FIELD_CHARACTERS = 400
DEFAULT_MAX_SKILL_STEPS = 8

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

PLAN_POLICY = (
    'Prioritize missing supported capabilities and corrections to contradicted content. '
    'Add a new skill when a recurring capability family or precondition is not covered by existing rules; '
    'modify an existing rule only when its applicability scope matches. '
    'Multiple skills can be added, with each materialized in a separate model call. '
    'Preserve unrelated useful procedures. '
    'Never delete an existing rule solely because it failed review; repair it instead unless another '
    'remaining rule explicitly covers the same capability family.'
)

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
instruction so it can be repaired. Do not request new citation or metadata fields.
Do not recommend deleting an existing skill solely to clear a review conflict;
request a targeted repair unless a surviving rule already covers that capability family.'''


def render_contract(contract: dict) -> str:
    if not isinstance(contract, dict) or not contract.get('interface') or not contract.get('completion'):
        raise ValueError('Environment contract requires an interface and completion')
    return (
        '\nEnvironment contract (adapter-supplied runtime facts):\n'
        + json.dumps(contract, ensure_ascii=False, sort_keys=True)
        + '\n'
        + FAILURE_POLICY
    )


def contract_for(benchmark: str, *, adapter=None, context_tokens: int = MAX_CONTEXT_TOKENS) -> dict:
    module = adapter if adapter is not None else native_adapter(benchmark)
    if not hasattr(module, 'l1_contract'):
        raise ValueError(f'Benchmark adapter {benchmark} must define l1_contract()')
    contract = deepcopy(module.l1_contract())
    if not isinstance(contract, dict) or not contract.get('interface') or not contract.get('completion'):
        raise ValueError(f'Invalid l1_contract() returned by {benchmark}')
    budget = contract.get('budget')
    if isinstance(budget, dict) and 'context_tokens' in budget:
        budget['context_tokens'] = int(context_tokens)
    return contract


def _allowed_tool_names(contract: dict) -> set[str] | None:
    if not isinstance(contract, dict) or not isinstance(contract.get('tool_schemas'), list):
        return None
    names = set()
    for schema in contract['tool_schemas']:
        fn = schema.get('function') if isinstance(schema, dict) else None
        if isinstance(fn, dict) and fn.get('name'):
            names.add(str(fn['name']).lower())
    return names or None


def validate_contract_strict(value: dict, contract: dict, *, is_success: bool, benchmark: str | None = None) -> None:
    """Validate reflected workflows or skill entries against the adapter's environment contract."""
    if not isinstance(contract, dict):
        raise ValueError('Explicit environment contract is required for validation')

    allowed = _allowed_tool_names(contract)
    unavailable = str(contract.get('unavailable') or '').lower()
    if is_success:
        comp = str(value.get('completion') or '').lower()
        if re.search(
            r'\b(data does not exist|data is absent|verify absence|impossible task|no data available)\b',
            comp,
        ):
            raise ValueError('Success completion must not declare absence or an impossible task')
        body_texts = list(value.get('steps') or []) + [
            str(value.get('completion') or ''),
            str(value.get('recovery') or ''),
        ]
    else:
        body_texts = list(value.get('observed_problems') or []) + list(
            value.get('unverified_suggestions') or []
        )

    joined = '\n'.join(t for t in body_texts if t)

    if allowed is not None:
        invented = set()
        for match in re.finditer(r'\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\s*\(', joined):
            name = match.group(1).lower()
            if name not in allowed:
                invented.add(name)
        for match in re.finditer(
            r'["\']?(?:action|tool|function)["\']?\s*[:=]\s*["\']?([a-z][a-z0-9]*(?:_[a-z0-9]+)+)',
            joined,
            re.I,
        ):
            name = match.group(1).lower()
            if name not in allowed:
                invented.add(name)
        if invented:
            raise ValueError(
                f'Hallucinated non-contract tool/function names: {sorted(invented)}; allowed tools: {sorted(allowed)}'
            )

    has_function_tools = isinstance(contract.get('tool_schemas'), list) and bool(contract['tool_schemas'])
    allows_python = (
        'python' in str(contract.get('interface') or '').lower()
        or 'python' in str(contract.get('operations') or '').lower()
    )
    if not has_function_tools and not allows_python:
        invented = sorted(
            {
                m.group(1).lower()
                for m in re.finditer(r'\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\s*\(', joined)
            }
        )
        if invented:
            raise ValueError(
                f'Hallucinated non-contract function calls in {benchmark or "environment"}: {invented}'
            )

    if is_success:
        low_steps = [str(s).lower() for s in (value.get('steps') or [])]
        if any(tok in unavailable for tok in ('no tools', 'no external tools', 'no function calling')):
            for step in low_steps:
                if re.search(
                    r'\b(use|call|run|invoke|execute)\s+(a\s+|the\s+)?(python|bash|shell|calculator|ocr|web\s+search)\b',
                    step,
                ):
                    raise ValueError(
                        'Success step references an unavailable tool forbidden by environment contract'
                    )
        if 'no web search' in unavailable and 'calculator' in unavailable:
            for step in low_steps:
                if re.search(r'\b(use|call|run|invoke)\s+(a\s+)?(python|calculator|shell|bash)\b', step):
                    raise ValueError(
                        'Success step references unavailable tool forbidden by environment contract'
                    )
        leaked = re.findall(
            r'\bUID\d{4}\b|treasury_bulletin_\d{4}_\d{2}\.txt|/(?:mnt|home|Users)/[A-Za-z0-9_.-]+/|alfworld:(?:train|val|test):',
            joined,
        )
        if leaked:
            raise ValueError(f'Task-specific identifier leaked into reusable skill: {sorted(set(leaked))}')


def validate_skill_entry(
    skill: dict,
    contract: dict,
    *,
    benchmark: str | None = None,
    max_single_chars: int = DEFAULT_MAX_SINGLE_SKILL_CHARACTERS,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARACTERS,
    max_steps: int = DEFAULT_MAX_SKILL_STEPS,
) -> None:
    """Enforce per-skill length limits and strict environment contract compliance."""
    if not isinstance(skill, dict):
        raise ValueError('Skill entry must be a dict')
    for field in ('title', 'applicability', 'completion', 'recovery'):
        text = str(skill.get(field) or '')
        if len(text) > max_field_chars:
            raise ValueError(
                f'Skill field {field!r} is {len(text)} chars (limit {max_field_chars}); keep concise'
            )
    steps = skill.get('steps') or []
    if not isinstance(steps, list) or not 1 <= len(steps) <= max_steps:
        raise ValueError(f'Skill must contain 1..{max_steps} concise steps (got {len(steps)})')
    serialized = json.dumps(skill, ensure_ascii=False)
    if len(serialized) > max_single_chars:
        raise ValueError(
            f'Single skill JSON is {len(serialized)} chars (limit {max_single_chars}); '
            'compress wording and remove task-specific details'
        )
    validate_contract_strict(skill, contract, is_success=True, benchmark=benchmark)


def check_delete_guard(original: list[dict], plan: dict) -> None:
    """Require deletions from a >=2-rule library to cite a surviving rNNN rule covering the capability."""
    original_ids = {entry['id'] for entry in original}
    if len(original_ids) < 2:
        return
    deleted_ids = {a['rule_id'] for a in plan.get('actions', []) if a.get('action') == 'delete'}
    if not deleted_ids:
        return
    surviving_ids = original_ids - deleted_ids
    for action in plan.get('actions', []):
        if action.get('action') != 'delete':
            continue
        reason = str(action.get('reason') or '')
        cited = set(re.findall(r'\br\d{3}\b', reason))
        if not (cited & surviving_ids):
            raise ValueError(
                f"Cannot delete {action['rule_id']} without naming a surviving replacement/covering rule "
                f"from {sorted(surviving_ids)}. Repair {action['rule_id']} with modify instead, "
                "or cite the surviving rNNN ID that covers the same capability family."
            )
