"""Minimal LayerEvo v6 L1 reflection & skill evolution layer (additive over v5).

Changes from v5 (all v5 modules left untouched so active v5 jobs are unaffected):
1. Expanded library budget: max_skill_characters 6000 -> 8000 (single skill stays <= 1200, <= 6 steps).
2. Neutralized plan policy: replaces "Prefer modifying an overlapping rule over adding another one."
   with capability-family add-vs-modify guidance while keeping max_skill_actions = 1.
3. Anti-deletion guard: deleting a rule from a library with >= 2 rules requires naming a surviving
   rNNN rule that covers the same capability; failed review triggers repair via modify, not deletion.
4. Domain-neutral SUCCESS / SUCCESS_MERGE reflection prompts (removes filenames/dates/sheet names/years
   leakage that caused cross-benchmark hallucinations on ALFWorld).
5. Syncs contract budget context_tokens to 49152.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import threading

from layerevo.evolution import skill_generalization
from layerevo.evolution.skill_contract import REVIEW_POLICY, render_contract
from recipe.agent_benchmarks import isolated_l1, v5_l1
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted, POLICY, skip_update
from recipe.agent_benchmarks.run_suite import read, write

VERSION = 'v6-minimal-l1'
DEFAULT_MAX_SKILL_CHARACTERS = 8000
DEFAULT_MAX_SINGLE_SKILL_CHARACTERS = v5_l1.DEFAULT_MAX_SINGLE_SKILL_CHARACTERS
DEFAULT_MAX_FIELD_CHARACTERS = v5_l1.DEFAULT_MAX_FIELD_CHARACTERS
DEFAULT_MAX_SKILL_STEPS = 10
DEFAULT_CONTEXT_TOKENS = 49152

V6_POLICY = (
    'Prioritize missing supported capabilities and corrections to contradicted content. '
    'Add a new skill when a recurring capability family or precondition is not covered by existing rules; '
    'modify an existing rule only when its applicability scope matches. '
    'Multiple skills can be added, with each materialized in a separate model call. '
    'Preserve unrelated useful procedures. '
    'Never delete an existing rule solely because it failed review; repair it instead unless another '
    'remaining rule explicitly covers the same capability family.'
)

V6_REVIEW_POLICY = (
    REVIEW_POLICY
    + '\nDo not recommend deleting an existing skill solely to clear a review conflict; '
      'request a targeted repair unless a surviving rule already covers that capability family.'
)

V6_SUCCESS = '''Summarize a reusable workflow using ONLY the supplied operations from
successful training attempts. Explicitly failed operations and model commentary have
been removed. A successful attempt does not prove that every remaining action was
necessary. Keep supported operations, their prerequisites and observed completion;
do not invent missing steps, APIs, searches or repairs to make the workflow complete.
Obey the supplied environment protocol. Generalize instance-specific names, identifiers,
and literal values into roles; preserve valid operation names and required relationships.
Return only {"applicability":"when this workflow applies","steps":["observed operation"],
"completion":"observed completion condition"}. Do not output citations or evidence IDs.'''

V6_SUCCESS_MERGE = (
    V6_SUCCESS
    + '\nCombine these independently reflected single-trajectory successful workflows from the same task. '
      'Keep only recurring, contract-valid operations supported across trajectories; generalize task-specific '
      'names, identifiers, and literal values into roles; never invent new operations or tool names.'
)

_APPLY_LOCK = threading.Lock()
_PROMPT_LOCK = threading.Lock()
_PROMPT_REFCOUNT = 0
_ORIG_SUCCESS = isolated_l1.SUCCESS
_ORIG_SUCCESS_MERGE = isolated_l1.SUCCESS_MERGE
_V6_GUARD = ContextVar('v6_l1_guard', default=None)
_HOOK_INSTALLED = False


class V6Reflector(v5_l1.V5StructuredReflector):
    """Clean v6 reflector supporting both local vLLM and SiliconFlow OpenAI-compatible APIs."""

    def _extra_body(self):
        if getattr(self, 'use_siliconflow_thinking_flag', False):
            # SiliconFlow uses top-level enable_thinking=False (no top_k, clean v6 decoding).
            return {'enable_thinking': False}
        return {'chat_template_kwargs': {'enable_thinking': False}}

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
            extra_body=self._extra_body(),
        )
        if getattr(response.choices[0].message, 'reasoning_content', None):
            raise ValueError('API unexpectedly returned reasoning_content with enable_thinking=False')
        content = response.choices[0].message.content or ''
        if response.choices[0].finish_reason == 'length' or not content.strip():
            raise ValueError('Evidence summary was empty or reached the output cap')
        return content.strip(), response

    def _ask_json_once(self, prompt):
        response_format = getattr(self, 'response_format', {'type': 'json_object'})
        # SiliconFlow's OpenAI-compatible endpoint uses json_object reliably without strict json_schema.
        if getattr(self, 'force_json_object', False):
            response_format = {'type': 'json_object'}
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
            response_format=response_format,
            extra_body=self._extra_body(),
        )
        if getattr(response.choices[0].message, 'reasoning_content', None):
            raise ValueError('API unexpectedly returned reasoning_content with enable_thinking=False')
        if response.choices[0].finish_reason == 'length':
            raise ValueError('Structured reflection reached the output cap; no partial JSON accepted')
        content = response.choices[0].message.content or ''
        payload = json.loads(content)
        if not isinstance(payload, dict):
            raise ValueError('Structured reflection must return a JSON object')
        return payload, content, response


def load_siliconflow_config(path=None):
    cfg_path = Path(path) if path else Path.home() / '.config/layerevo/siliconflow_supplement.json'
    cfg = json.loads(cfg_path.read_text())
    if not cfg.get('api_key') or not cfg.get('base_url') or not cfg.get('target_model'):
        raise ValueError(f'Incomplete SiliconFlow config at {cfg_path}')
    return cfg


def _contract_for(benchmark, adapter=None, context_tokens=DEFAULT_CONTEXT_TOKENS):
    contract = v5_l1._contract_for(benchmark, adapter=adapter)
    budget = contract.get('budget')
    if isinstance(budget, dict) and 'context_tokens' in budget:
        budget['context_tokens'] = int(context_tokens)
    return contract


def check_delete_guard(original, plan):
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


def _ensure_v6_hook_installed():
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    v5_l1._ensure_hooks_installed()
    from recipe.alfworld import structured_l1

    with _APPLY_LOCK:
        if _HOOK_INSTALLED:
            return
        prev_apply = structured_l1.apply_entries

        def v6_apply_entries(original, plan, payload, insights, generic=False,
                             check_library=True, max_characters=DEFAULT_MAX_SKILL_CHARACTERS):
            if _V6_GUARD.get() is not None and check_library:
                check_delete_guard(original, plan)
            return prev_apply(
                original, plan, payload, insights,
                generic=generic, check_library=check_library, max_characters=max_characters,
            )

        structured_l1.apply_entries = v6_apply_entries
        _HOOK_INSTALLED = True


@contextmanager
def _scoped_v6_prompts():
    global _PROMPT_REFCOUNT
    with _PROMPT_LOCK:
        _PROMPT_REFCOUNT += 1
        isolated_l1.SUCCESS = V6_SUCCESS
        isolated_l1.SUCCESS_MERGE = V6_SUCCESS_MERGE
    try:
        yield
    finally:
        with _PROMPT_LOCK:
            _PROMPT_REFCOUNT -= 1
            if _PROMPT_REFCOUNT == 0:
                isolated_l1.SUCCESS = _ORIG_SUCCESS
                isolated_l1.SUCCESS_MERGE = _ORIG_SUCCESS_MERGE


@contextmanager
def _scoped_v6_guards(model):
    _ensure_v6_hook_installed()
    token = _V6_GUARD.set({'benchmark': getattr(model, 'benchmark_name', None)})
    try:
        with v5_l1._scoped_strict_contract_and_size(model):
            yield
    finally:
        _V6_GUARD.reset(token)


def reflector(benchmark, base_url=None, *, adapter=None, model_name='qwen35-raw', api_key='EMPTY',
              max_skill_characters=DEFAULT_MAX_SKILL_CHARACTERS,
              max_single_skill_characters=DEFAULT_MAX_SINGLE_SKILL_CHARACTERS,
              context_tokens=DEFAULT_CONTEXT_TOKENS,
              siliconflow=False,
              siliconflow_config_path=None,
              timeout=180,
              reflection_concurrency=4):
    """Build a minimal v6 L1 reflector."""
    if siliconflow:
        cfg = load_siliconflow_config(siliconflow_config_path)
        base_url = cfg['base_url']
        model_name = cfg['target_model']
        api_key = cfg['api_key']
        timeout = int(cfg.get('request_timeout_seconds', timeout))
    if not base_url:
        raise ValueError('Provide base_url or set siliconflow=True')

    module = v5_l1._adapter_for(benchmark, adapter=adapter)
    contract = _contract_for(benchmark, adapter=module, context_tokens=context_tokens)

    model = V6Reflector(
        base_url=base_url,
        model=model_name,
        api_key=api_key,
        temperature=1.0,
        max_tokens=4096,
        timeout=timeout,
    )
    model.force_json_object = bool(siliconflow)
    model.use_siliconflow_thinking_flag = bool(siliconflow)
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
    model.max_skill_steps = DEFAULT_MAX_SKILL_STEPS
    model.reflection_concurrency = int(reflection_concurrency)
    model.repair_outline_coverage = True
    model.l1_environment_contract = deepcopy(contract)
    model.generalization_contract = deepcopy(contract)

    contract_text = render_contract(contract)
    generalization_text = (
        contract_text
        + '\n'
        + V6_POLICY
        + f'\nStrict size limits: each individual skill JSON must be <= {max_single_skill_characters} characters '
        f'(<= {DEFAULT_MAX_SKILL_STEPS} concise steps), and the entire skill library must be '
        f'<= {max_skill_characters} characters. Generalize across tasks; never copy task-specific '
        'identifiers, entity numbers, or literal answer constants.'
    )
    model.base_protocol += '\n' + generalization_text
    model.l1_method_instructions = generalization_text
    model.skill_review_instructions = V6_REVIEW_POLICY
    model.skill_uses_failure_lessons = False
    return model


async def reflect(model, phase, ids, output):
    if not isinstance(getattr(model, 'l1_environment_contract', None), dict):
        raise ValueError('v6_l1.reflect requires model.l1_environment_contract to be bound')
    with _scoped_v6_prompts(), _scoped_v6_guards(model):
        rows = await isolated_l1.reflect_per_trajectory(model, phase, ids, output)
    write(
        Path(output) / 'v6_contract_audit.json',
        {
            'version': VERSION,
            'benchmark': getattr(model, 'benchmark_name', None),
            'contract_validation_called': True,
            'repair_outline_coverage': bool(getattr(model, 'repair_outline_coverage', False)),
            'max_skill_characters': getattr(model, 'max_skill_characters', DEFAULT_MAX_SKILL_CHARACTERS),
            'max_single_skill_characters': getattr(
                model, 'max_single_skill_characters', DEFAULT_MAX_SINGLE_SKILL_CHARACTERS
            ),
            'context_tokens': model.l1_environment_contract.get('budget', {}).get('context_tokens'),
            'tasks_reflected': len(rows),
        },
    )
    return rows


async def evolve(layer, model, insights, output, current=None, experience_epoch=None):
    if not getattr(model, 'repair_outline_coverage', False):
        raise ValueError('v6_l1.evolve requires repair_outline_coverage=True')
    if not isinstance(getattr(model, 'l1_environment_contract', None), dict):
        raise ValueError('v6_l1.evolve requires model.l1_environment_contract')
    with _scoped_v6_guards(model):
        return await isolated_l1.evolve(
            layer,
            model,
            insights,
            output,
            current=current,
            experience_epoch=experience_epoch,
        )


async def update_l1(root, epoch, train, current, model, status, *, precomputed_insights=None):
    """Serial train-only L1 update for v6."""
    out = Path(root) / f'epoch{epoch:02d}'
    if precomputed_insights is None:
        status(stage='reflection', epoch=epoch)
        insights = await reflect(model, out / 'train', train, out / 'analyses')
    else:
        insights = precomputed_insights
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
                'source_phase': str(insight.get('source_phase') or (out / 'train').resolve()),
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
