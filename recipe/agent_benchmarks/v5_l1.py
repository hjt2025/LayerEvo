"""Unified v5 L1 reflection & evolution with full six-benchmark contract guards.

All six benchmarks enable:
- Clean non-thinking sampling (presence_penalty=0.0, no top_k=40)
- repair_outline_coverage=True (prevents silent skip_update freezes)
- Explicit adapter l1_contract() + REVIEW_POLICY + skill_generalization policy
- Mandatory validate_against_contract enforcement during BOTH reflection and skill evolution
- Tightened single-skill (<=1200 chars) and library (<=6000 chars) length budgets
"""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
import json
import os
from pathlib import Path
import re
import threading

from layerevo.evolution import skill_generalization
from layerevo.evolution.skill_contract import REVIEW_POLICY, render_contract
from recipe.agent_benchmarks import isolated_l1, skillopt_v21
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted, POLICY, skip_update
from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld.reflector import StructuredReflector

DEFAULT_MAX_SKILL_CHARACTERS = 6000
DEFAULT_MAX_SINGLE_SKILL_CHARACTERS = 1200
DEFAULT_MAX_FIELD_CHARACTERS = 400
DEFAULT_MAX_SKILL_STEPS = 6

_APPLY_LOCK = threading.Lock()
_V5_GUARD = ContextVar('v5_l1_guard', default=None)
_HOOKS_INSTALLED = False
_ORIG_VALIDATE_AGAINST_CONTRACT = isolated_l1.validate_against_contract


class V5StructuredReflector(StructuredReflector):
    """Structured reflection client with clean v5 decoding (no presence_penalty=2.0 / top_k=40)."""

    def _ask_text_once(self, prompt):
        response = self._client().chat.completions.create(
            model=self.model,
            messages=[
                {
                    'role': 'system',
                    'content': 'Summarize recorded evidence in plain text. Do not output JSON or invent facts.',
                },
                {'role': 'user', 'content': prompt},
            ],
            temperature=self.temperature,
            top_p=1.0,
            presence_penalty=0.0,
            max_tokens=self.max_tokens,
            extra_body={'chat_template_kwargs': {'enable_thinking': False}},
        )
        content = response.choices[0].message.content or ''
        if response.choices[0].finish_reason == 'length' or not content.strip():
            raise ValueError('Evidence summary was empty or reached the output cap')
        return content.strip(), response

    def _ask_json_once(self, prompt):
        response = self._client().chat.completions.create(
            model=self.model,
            messages=[
                {
                    'role': 'system',
                    'content': getattr(
                        self,
                        'reflection_system_prompt',
                        'Reply with one concise JSON object only. Keep strings short.',
                    ),
                },
                {'role': 'user', 'content': prompt},
            ],
            temperature=self.temperature,
            top_p=1.0,
            presence_penalty=0.0,
            max_tokens=self.max_tokens,
            response_format=getattr(self, 'response_format', {'type': 'json_object'}),
            extra_body={'chat_template_kwargs': {'enable_thinking': False}},
        )
        if response.choices[0].finish_reason == 'length':
            raise ValueError('Structured reflection reached the output cap; no partial JSON accepted')
        content = response.choices[0].message.content or ''
        payload = json.loads(content)
        if not isinstance(payload, dict):
            raise ValueError('Structured reflection must return a JSON object')
        return payload, content, response


def _adapter_for(benchmark, adapter=None):
    if adapter is not None:
        return adapter
    if benchmark in skillopt_v21.ADAPTERS:
        return skillopt_v21.ADAPTERS[benchmark]
    import importlib
    modules = {
        'alfworld': 'recipe.alfworld.v21_adapter',
        'spreadsheetbench': 'recipe.spreadsheet_evolution.v17',
        'officeqa': 'recipe.officeqa.v17',
        'docvqa': 'recipe.docvqa.v17',
        'livemathematicianbench': 'recipe.livemathematicianbench.v17',
        'searchqa': 'recipe.searchqa.v17',
    }
    if benchmark not in modules:
        raise KeyError(f'Unknown v5 benchmark: {benchmark}')
    return importlib.import_module(modules[benchmark])


def _contract_for(benchmark, adapter=None):
    module = _adapter_for(benchmark, adapter=adapter)
    if not hasattr(module, 'l1_contract'):
        raise ValueError(f'Benchmark adapter {benchmark} must define l1_contract() for v5')
    contract = deepcopy(module.l1_contract())
    if not isinstance(contract, dict) or not contract.get('interface') or not contract.get('completion'):
        raise ValueError(f'Invalid l1_contract() returned by {benchmark}')
    return contract


def validate_contract_strict(value, contract, *, is_success, benchmark=None):
    """Run isolated_l1.validate_against_contract plus strict v5 non-tool and length guards."""
    if not isinstance(contract, dict):
        raise ValueError('v5 requires an explicit environment contract for validation')

    # Always run the canonical contract validator first.
    _ORIG_VALIDATE_AGAINST_CONTRACT(value, contract, is_success=is_success)

    if is_success:
        body_texts = list(value.get('steps') or []) + [
            str(value.get('completion') or ''),
            str(value.get('recovery') or ''),
        ]
    else:
        body_texts = list(value.get('observed_problems') or []) + list(
            value.get('unverified_suggestions') or []
        )
    joined = '\n'.join(t for t in body_texts if t)
    unavailable = str(contract.get('unavailable') or '').lower()
    has_function_tools = isinstance(contract.get('tool_schemas'), list) and bool(contract['tool_schemas'])
    allows_python = 'python' in str(contract.get('interface') or '').lower() or (
        'python' in str(contract.get('operations') or '').lower()
    )

    # For non-Python, non-function-calling environments (e.g. ALFWorld, DocVQA, LiveMath, SearchQA),
    # reject hallucinated snake_case function invocations such as verify_temperature(sensor).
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
        # Reject leaked concrete task/file identifiers in generalized workflows.
        leaked = re.findall(
            r'\bUID\d{4}\b|treasury_bulletin_\d{4}_\d{2}\.txt|/mnt/bn/|alfworld:(?:train|val|test):',
            joined,
        )
        if leaked:
            raise ValueError(f'Task-specific identifier leaked into reusable skill: {sorted(set(leaked))}')


def validate_skill_entry(skill, contract, *, benchmark=None,
                         max_single_chars=DEFAULT_MAX_SINGLE_SKILL_CHARACTERS,
                         max_field_chars=DEFAULT_MAX_FIELD_CHARACTERS,
                         max_steps=DEFAULT_MAX_SKILL_STEPS):
    """Enforce v5 per-skill length limits and strict environment contract compliance."""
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
            f'Single skill JSON is {len(serialized)} chars (v5 limit {max_single_chars}); '
            'compress wording and remove task-specific details'
        )
    validate_contract_strict(skill, contract, is_success=True, benchmark=benchmark)


def reflector(benchmark, base_url, *, adapter=None,
              max_skill_characters=DEFAULT_MAX_SKILL_CHARACTERS,
              max_single_skill_characters=DEFAULT_MAX_SINGLE_SKILL_CHARACTERS):
    """Build a v5 L1 reflector with all six-benchmark guards enabled."""
    module = _adapter_for(benchmark, adapter=adapter)
    contract = _contract_for(benchmark, adapter=module)

    model = V5StructuredReflector(
        base_url=base_url,
        model='qwen35-raw',
        api_key='EMPTY',
        temperature=1.0,
        max_tokens=4096,
        timeout=1200,
    )
    model.reflection_system_prompt = (
        'Reply with one valid, concise JSON object. Preserve evidence-backed '
        'procedures, contract-valid operations, explicit applicability, and short steps.'
    )
    model.benchmark_name = benchmark
    model.base_protocol = module.PROTOCOL
    model.allow_no_op = False
    model.max_evolution_attempts = POLICY['max_attempts']
    model.max_skill_characters = int(max_skill_characters)
    model.max_single_skill_characters = int(max_single_skill_characters)
    model.reflection_concurrency = 8
    model.repair_outline_coverage = True
    model.l1_environment_contract = deepcopy(contract)
    model.generalization_contract = deepcopy(contract)
    model.max_skill_actions = 1

    contract_text = render_contract(contract)
    generalization_text = (
        contract_text
        + '\n'
        + skill_generalization.POLICY
        + f'\nStrict size limits: each individual skill JSON must be <= {max_single_skill_characters} characters '
        f'(<= {DEFAULT_MAX_SKILL_STEPS} concise steps), and the entire skill library must be '
        f'<= {max_skill_characters} characters. Generalize across tasks; never copy specific theorem '
        'parameters, document phrases, dates, or trivia entities.'
    )
    model.base_protocol += '\n' + generalization_text
    model.l1_method_instructions = generalization_text
    model.skill_review_instructions = REVIEW_POLICY + '\n' + skill_generalization.REVIEW
    # Preserve v4/v5 success-only formal skill generation (failures go to L2 pitfall cards).
    model.skill_uses_failure_lessons = False
    return model


def _ensure_hooks_installed():
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    from recipe.alfworld import structured_l1

    with _APPLY_LOCK:
        if _HOOKS_INSTALLED:
            return
        orig_validate = isolated_l1.validate_against_contract
        orig_apply = structured_l1.apply_entries

        def v5_validate_against_contract(value, c, *, is_success):
            guard = _V5_GUARD.get()
            if guard is None:
                return orig_validate(value, c, is_success=is_success)
            active_contract = c if isinstance(c, dict) else guard['contract']
            return validate_contract_strict(
                value, active_contract, is_success=is_success, benchmark=guard['benchmark']
            )

        def v5_apply_entries(original, plan, payload, insights, generic=False,
                             check_library=True, max_characters=12000):
            guard = _V5_GUARD.get()
            if guard is None:
                return orig_apply(
                    original, plan, payload, insights,
                    generic=generic, check_library=check_library, max_characters=max_characters,
                )
            bounded = min(int(max_characters), int(guard['max_lib']))
            entries = orig_apply(
                original, plan, payload, insights,
                generic=generic, check_library=check_library, max_characters=bounded,
            )
            if check_library and original and not entries:
                raise ValueError('Keep at least one learned skill. Revise the last rule instead of deleting it.')
            contract = guard['contract']
            if isinstance(contract, dict):
                for edit in payload.get('edits', []):
                    validate_skill_entry(
                        edit['skill'],
                        contract,
                        benchmark=guard['benchmark'],
                        max_single_chars=guard['max_single'],
                        max_steps=guard.get('max_steps', DEFAULT_MAX_SKILL_STEPS),
                    )
            return entries

        isolated_l1.validate_against_contract = v5_validate_against_contract
        structured_l1.apply_entries = v5_apply_entries
        _HOOKS_INSTALLED = True


@contextmanager
def _scoped_strict_contract_and_size(model):
    """Async-safe ContextVar guard enforcing v5 contract & per-skill size limits."""
    _ensure_hooks_installed()
    guard = {
        'contract': getattr(model, 'l1_environment_contract', None),
        'benchmark': getattr(model, 'benchmark_name', None),
        'max_single': getattr(model, 'max_single_skill_characters', DEFAULT_MAX_SINGLE_SKILL_CHARACTERS),
        'max_lib': getattr(model, 'max_skill_characters', DEFAULT_MAX_SKILL_CHARACTERS),
        'max_steps': getattr(model, 'max_skill_steps', DEFAULT_MAX_SKILL_STEPS),
    }
    token = _V5_GUARD.set(guard)
    try:
        yield
    finally:
        _V5_GUARD.reset(token)

async def reflect(model, phase, ids, output):
    """Run v5 per-trajectory reflection with guaranteed validate_against_contract enforcement."""
    if not isinstance(getattr(model, 'l1_environment_contract', None), dict):
        raise ValueError('v5_l1.reflect requires model.l1_environment_contract to be bound')
    with _scoped_strict_contract_and_size(model):
        rows = await isolated_l1.reflect_per_trajectory(model, phase, ids, output)
    write(
        Path(output) / 'v5_contract_audit.json',
        {
            'version': 'v5',
            'benchmark': getattr(model, 'benchmark_name', None),
            'contract_validation_called': True,
            'repair_outline_coverage': bool(getattr(model, 'repair_outline_coverage', False)),
            'max_skill_characters': getattr(model, 'max_skill_characters', DEFAULT_MAX_SKILL_CHARACTERS),
            'max_single_skill_characters': getattr(
                model, 'max_single_skill_characters', DEFAULT_MAX_SINGLE_SKILL_CHARACTERS
            ),
            'tasks_reflected': len(rows),
        },
    )
    return rows


async def evolve(layer, model, insights, output, current=None, experience_epoch=None):
    """Run v5 L1 skill evolution with outline coverage repair, contract checks, and size caps."""
    if not getattr(model, 'repair_outline_coverage', False):
        raise ValueError('v5_l1.evolve requires repair_outline_coverage=True')
    if not isinstance(getattr(model, 'l1_environment_contract', None), dict):
        raise ValueError('v5_l1.evolve requires model.l1_environment_contract')
    with _scoped_strict_contract_and_size(model):
        return await isolated_l1.evolve(
            layer,
            model,
            insights,
            output,
            current=current,
            experience_epoch=experience_epoch,
        )


async def update_l1(root, epoch, train, current, model, status):
    """Serial train-only L1 update for v5 (preserves L2 experience on skipped L1 updates)."""
    out = Path(root) / f'epoch{epoch:02d}'
    status(stage='reflection', epoch=epoch)
    insights = await reflect(model, out / 'train', train, out / 'analyses')
    for index, insight in enumerate(insights, 1):
        step = out / f'task{index:03d}'
        path = step / 'update.json'
        status(stage='serial_skill_update', epoch=epoch, task_index=index, total=len(train))
        if path.exists():
            current = read(path)
            continue
        try:
            if insight.get('_reflection_failure'):
                raise ModelAttemptsExhausted(insight['_reflection_failure'])
            enriched = {
                **insight,
                'source_phase': str((out / 'train').resolve()),
                'training_epoch': epoch,
            }
            current = await evolve(
                'L1',
                model,
                [enriched],
                step,
                current=current,
                experience_epoch=epoch,
            )
        except ModelAttemptsExhausted as error:
            infrastructure_errors = (
                'InternalServerError',
                'APIConnectionError',
                'APITimeoutError',
                'RateLimitError',
                'TimeoutError',
                'ConnectionError',
            )
            if (
                os.environ.get('LAYEREVO_API_ONLY') == '1'
                and any(name in error.details.get('last_error', '') for name in infrastructure_errors)
            ):
                raise RuntimeError(
                    f'API infrastructure failure at {step}; update remains pending'
                ) from error
            current, _ = skip_update(current, step, error)
            bank = step / 'experience_memory.json'
            if bank.exists():
                current['skill_memory_path'] = str(bank.resolve())
                write(
                    step / 'experience_retained.json',
                    {
                        'l1_update_skipped': True,
                        'l2_experience_preserved': True,
                        'skill_memory_path': str(bank.resolve()),
                    },
                )
        write(path, current)
    return current
