"""L1 Skill Evolution: epoch-level global outline + parallel per-section skill materialization."""

from __future__ import annotations

import asyncio
from copy import copy, deepcopy
import json
import os
from pathlib import Path
import re
import time

from benchmarks.registry import native as native_adapter
from layerevo.bounded_retry import POLICY, ModelAttemptsExhausted, ask, skip_update
from layerevo.io import read_json, write_json
from layerevo.l1.contract import (
    DEFAULT_MAX_SINGLE_SKILL_CHARACTERS,
    DEFAULT_MAX_SKILL_CHARACTERS,
    DEFAULT_MAX_SKILL_STEPS,
    PLAN_POLICY,
    REVIEW_POLICY,
    contract_for,
    render_contract,
    validate_skill_entry,
)
from layerevo.l1.memory import (
    evolve_serial_step,
    merge_experiences,
    organize_memory,
    render_entries,
)
from layerevo.l1.reflection import MATERIALIZATION, reflect_per_trajectory
from layerevo.l1.reflector import StructuredReflector
from layerevo.l1.schema import success_view
from layerevo.protocol import MAX_CONTEXT_TOKENS, active_profile, optimizer_sampling_spec
from layerevo.provider import tokenizer

DEFAULT_SECTION_CONCURRENCY = 6
DEFAULT_OUTLINE_MAX_TOKENS = 16384
DEFAULT_OUTLINE_MAX_BATCH_ITEMS = 40


def _normalize_key(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', str(text or '').lower()).strip()


def _next_rule_id(entries: list[dict]) -> str:
    nums = []
    for entry in entries:
        m = re.fullmatch(r'r(\d+)', str(entry.get('id', '')))
        if m:
            nums.append(int(m.group(1)))
    return f'r{(max(nums) + 1 if nums else 1):03d}'


def merge_section_entries(
    existing: list[dict],
    new_entries: list[dict],
    *,
    max_characters: int = DEFAULT_MAX_SKILL_CHARACTERS,
) -> list[dict]:
    """Merge parallel section skills into existing library without blind deletion."""
    merged = [deepcopy(e) for e in existing]
    by_title = {_normalize_key(e.get('skill', {}).get('title')): i for i, e in enumerate(merged)}
    added_indices = []
    for entry in new_entries:
        skill = entry['skill']
        key = _normalize_key(skill.get('title'))
        if key and key in by_title:
            idx = by_title[key]
            merged[idx] = {
                'id': merged[idx]['id'],
                'skill': deepcopy(skill),
                'evidence': deepcopy(entry.get('evidence', [])),
            }
        else:
            rule_id = _next_rule_id(merged)
            merged.append({
                'id': rule_id,
                'skill': deepcopy(skill),
                'evidence': deepcopy(entry.get('evidence', [])),
            })
            if key:
                by_title[key] = len(merged) - 1
            added_indices.append(len(merged) - 1)

    while merged and len(render_entries(merged)) > max_characters:
        if added_indices:
            drop_idx = min(added_indices, key=lambda i: (len(merged[i].get('evidence', [])), -i))
            merged.pop(drop_idx)
            added_indices = [i - 1 if i > drop_idx else i for i in added_indices if i != drop_idx]
        elif len(merged) > 1:
            merged.pop()
        else:
            break
    return merged


def _validate_materialized_section(payload: dict, model) -> None:
    if not isinstance(payload, dict) or not isinstance(payload.get('edits'), list) or len(payload['edits']) != 1:
        raise ValueError('Return exactly one edit for this capability section')
    edit = payload['edits'][0]
    if not isinstance(edit, dict) or set(edit) != {'rule_id', 'skill'}:
        raise ValueError('Each edit must contain rule_id and skill only (no evidence field)')
    skill = edit['skill']
    if not isinstance(skill, dict) or set(skill) != {
        'category', 'title', 'applicability', 'steps', 'completion', 'recovery'
    }:
        raise ValueError('Skill must contain category, title, applicability, steps, completion, recovery')
    validate_skill_entry(
        skill,
        getattr(model, 'l1_environment_contract', None),
        benchmark=getattr(model, 'benchmark_name', None),
        max_single_chars=getattr(model, 'max_single_skill_characters', DEFAULT_MAX_SINGLE_SKILL_CHARACTERS),
        max_steps=getattr(model, 'max_skill_steps', DEFAULT_MAX_SKILL_STEPS),
    )


def reflector(
    benchmark: str,
    base_url: str,
    *,
    adapter=None,
    model_name: str = 'qwen35-raw',
    api_key: str = 'EMPTY',
    max_skill_characters: int = DEFAULT_MAX_SKILL_CHARACTERS,
    max_single_skill_characters: int = DEFAULT_MAX_SINGLE_SKILL_CHARACTERS,
    context_tokens: int = MAX_CONTEXT_TOKENS,
    timeout: int = 1800,
    reflection_concurrency: int | None = None,
) -> StructuredReflector:
    """Build an L1 reflector bound to the benchmark's environment contract and unified decoding."""
    module = adapter if adapter is not None else native_adapter(benchmark)
    contract = contract_for(benchmark, adapter=module, context_tokens=context_tokens)

    env_conc = os.environ.get('LAYEREVO_REFLECTION_CONCURRENCY', '').strip()
    default_conc = int(env_conc) if env_conc.isdigit() else DEFAULT_SECTION_CONCURRENCY
    conc = int(reflection_concurrency if reflection_concurrency is not None else default_conc)

    opt_cfg = optimizer_sampling_spec()
    model = StructuredReflector(
        base_url=base_url,
        model=model_name,
        api_key=api_key,
        temperature=opt_cfg['temperature'] if opt_cfg else 1.0,
        top_p=opt_cfg['top_p'] if opt_cfg else 1.0,
        presence_penalty=opt_cfg['presence_penalty'] if opt_cfg else 0.0,
        max_tokens=opt_cfg['max_tokens'] if opt_cfg else 4096,
        timeout=opt_cfg['timeout'] if opt_cfg else timeout,
    )
    if opt_cfg is not None:
        model.top_k = opt_cfg['top_k']
        model.min_p = opt_cfg['min_p']
        model.repetition_penalty = opt_cfg['repetition_penalty']
        model.enable_thinking = opt_cfg['enable_thinking']
        model.profile_timeout_locked = True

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
    model.max_skill_actions = 1
    model.reflection_concurrency = conc
    model.section_concurrency = conc
    model.repair_outline_coverage = True
    model.l1_environment_contract = deepcopy(contract)
    model.generalization_contract = deepcopy(contract)

    profile = active_profile()
    if profile and isinstance(profile.get('evolution'), dict) and profile['evolution'].get('merge_batch_size'):
        model.max_outline_batch_items = int(profile['evolution']['merge_batch_size'])

    contract_text = render_contract(contract)
    generalization_text = (
        contract_text
        + '\n'
        + PLAN_POLICY
        + f'\nStrict size limits: each individual skill JSON must be <= {max_single_skill_characters} characters '
        f'(<= {DEFAULT_MAX_SKILL_STEPS} concise steps), and the entire skill library must be '
        f'<= {max_skill_characters} characters. Generalize across tasks; never copy task-specific '
        'identifiers, entity numbers, or literal answer constants.'
    )
    model.base_protocol += '\n' + generalization_text
    model.l1_method_instructions = generalization_text
    model.skill_review_instructions = REVIEW_POLICY
    model.skill_uses_failure_lessons = False
    return model


async def reflect(model, phase_dir: Path, ids: list[str], output: Path) -> list[dict]:
    if not isinstance(getattr(model, 'l1_environment_contract', None), dict):
        raise ValueError('reflect() requires model.l1_environment_contract to be bound')
    rows = await reflect_per_trajectory(model, Path(phase_dir), ids, Path(output))
    write_json(
        Path(output) / 'contract_audit.json',
        {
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


async def _materialize_section(idx: int, section: dict, by_id: dict, model, folder: Path, semaphore: asyncio.Semaphore) -> dict:
    rec_ids = [rid for rid in section.get('record_ids', []) if rid in by_id]
    success_records = [by_id[rid] for rid in rec_ids if by_id[rid].get('successful_procedure')]
    if not success_records:
        return {'status': 'skipped', 'reason': 'no_observed_success', 'section': section.get('name')}
    target_id = f'sec{idx:02d}'
    prefix = (
        MATERIALIZATION
        + '\nGeneralize ONE reusable capability-family skill covering the supplied successful records. '
        + f'Use strict limits: <= {getattr(model, "max_single_skill_characters", DEFAULT_MAX_SINGLE_SKILL_CHARACTERS)} chars, '
        + f'<= {getattr(model, "max_skill_steps", DEFAULT_MAX_SKILL_STEPS)} concise steps.\n'
        + getattr(model, 'l1_method_instructions', '')
        + '\n'
    )
    ctx_budget = int(
        (getattr(model, 'l1_environment_contract', None) or {})
        .get('budget', {})
        .get('context_tokens', MAX_CONTEXT_TOKENS)
    )
    max_input_tokens = max(8192, ctx_budget - int(getattr(model, 'max_tokens', None) or 4096) - 1536)
    selected = list(success_records)

    def _build_prompt(rows):
        views = [success_view(row) for row in rows]
        rids = [row['task_id'] for row in rows]
        ctx = {
            'target_rule_id': target_id,
            'section': {
                'name': section.get('name', ''),
                'scope': section.get('scope', ''),
                'gaps': section.get('gaps', ''),
            },
            'records': views,
            'evidence_reference_indices': {rid: [0] for rid in rids},
        }
        return prefix + json.dumps(ctx, ensure_ascii=False), rids

    prompt, valid_ids = _build_prompt(selected)
    if len(prompt) > max_input_tokens * 2:
        tok = tokenizer()
        while len(selected) > 1 and len(tok.encode(prompt)) > max_input_tokens:
            keep = max(1, len(selected) * 3 // 4)
            step_size = len(selected) / keep
            selected = [selected[min(len(selected) - 1, int(i * step_size))] for i in range(keep)]
            prompt, valid_ids = _build_prompt(selected)
    out_path = folder / f'section_{idx:02d}.json'
    async with semaphore:
        try:
            payload = await ask(
                model,
                prompt,
                out_path,
                lambda v: _validate_materialized_section(v, model),
            )
        except (ModelAttemptsExhausted, ValueError) as exc:
            detail = getattr(exc, 'details', {'last_error': str(exc)})
            write_json(folder / f'section_{idx:02d}_skipped.json', {'section': section.get('name'), 'error': detail})
            return {'status': 'failed', 'reason': str(detail.get('last_error', exc)), 'section': section.get('name')}
    edit = payload['edits'][0]
    return {
        'status': 'ok',
        'section': section.get('name'),
        'entry': {
            'id': target_id,
            'skill': edit['skill'],
            'evidence': [{'task_id': rid, 'comparison_index': 0} for rid in valid_ids],
        },
    }


async def update_l1_parallel(root, epoch: int, train: list[str], current: dict, model, status, *, precomputed_insights=None) -> dict:
    """Epoch-level parallel L1 update: global outline -> parallel per-section materialization -> merge."""
    t0 = time.time()
    out = Path(root) / f'epoch{epoch:02d}'
    if precomputed_insights is None:
        status(stage='reflection', epoch=epoch)
        insights = await reflect(model, out / 'train', train, out / 'analyses')
    else:
        insights = precomputed_insights

    step = out / 'parallel_update'
    step.mkdir(parents=True, exist_ok=True)
    update_path = step / 'update.json'
    if update_path.exists():
        return read_json(update_path)

    previous_memory = []
    if current.get('skill_memory_path') and Path(current['skill_memory_path']).is_file():
        previous_memory = read_json(Path(current['skill_memory_path']))

    valid_insights = [
        {
            **row,
            'source_phase': str(row.get('source_phase') or (out / 'train').resolve()),
            'training_epoch': epoch,
        }
        for row in insights
        if not row.get('_reflection_failure')
    ]
    merged_records = merge_experiences(previous_memory, valid_insights, epoch)
    bank_path = step / 'experience_memory.json'
    write_json(bank_path, merged_records)

    org_dir = step / 'organization'
    if org_dir.is_dir() and not (org_dir / 'memory_organization.json').exists():
        has_exhausted = any(
            read_json(bf).get('status') == 'exhausted'
            for bf in org_dir.glob('*_attempt_budget.json')
        )
        if has_exhausted:
            org_dir.rename(step / f'organization.exhausted_{int(time.time())}')

    outline_model = copy(model)
    ctx_tokens = int(
        (getattr(model, 'l1_environment_contract', None) or {})
        .get('budget', {})
        .get('context_tokens', MAX_CONTEXT_TOKENS)
    )
    base_max_tokens = getattr(model, 'max_tokens', None)
    if base_max_tokens is not None:
        outline_max_tokens = min(DEFAULT_OUTLINE_MAX_TOKENS, max(int(base_max_tokens), ctx_tokens - 25000))
        outline_model.max_tokens = max(int(base_max_tokens), outline_max_tokens)
    outline_model.max_outline_batch_items = int(
        getattr(model, 'max_outline_batch_items', DEFAULT_OUTLINE_MAX_BATCH_ITEMS)
    )

    status(stage='parallel_skill_outline', epoch=epoch, records=len(merged_records))
    outline = await organize_memory(outline_model, merged_records, org_dir)

    sections = outline.get('sections', [])
    by_id = {row['task_id']: row for row in merged_records}
    conc = max(1, int(getattr(model, 'section_concurrency', DEFAULT_SECTION_CONCURRENCY)))
    semaphore = asyncio.Semaphore(conc)
    status(stage='parallel_skill_materialize', epoch=epoch, sections=len(sections), concurrency=conc)
    results = await asyncio.gather(*(
        _materialize_section(i, sec, by_id, model, step / 'sections', semaphore)
        for i, sec in enumerate(sections, 1)
    ))

    new_entries = [res['entry'] for res in results if res['status'] == 'ok']
    existing_entries = list(current.get('skill_entries') or [])
    max_chars = int(getattr(model, 'max_skill_characters', DEFAULT_MAX_SKILL_CHARACTERS))
    merged_entries = merge_section_entries(existing_entries, new_entries, max_characters=max_chars)
    runtime_text = render_entries(merged_entries)

    summary = {
        'mode': 'parallel',
        'epoch': epoch,
        'elapsed_seconds': round(time.time() - t0, 2),
        'total_records': len(merged_records),
        'new_insights': len(valid_insights),
        'sections_total': len(sections),
        'sections_materialized': len(new_entries),
        'sections_skipped': sum(1 for r in results if r['status'] == 'skipped'),
        'sections_failed': sum(1 for r in results if r['status'] == 'failed'),
        'existing_entries': len(existing_entries),
        'final_entries': len(merged_entries),
        'final_chars': len(runtime_text),
        'section_results': [{k: v for k, v in r.items() if k != 'entry'} for r in results],
    }
    write_json(step / 'parallel_summary.json', summary)

    updated = {
        **current,
        'skills': runtime_text,
        'skill_entries': merged_entries,
        'skill_memory_path': str(bank_path.resolve()),
    }
    write_json(update_path, updated)
    return updated


async def update_l1_serial(root, epoch: int, train: list[str], current: dict, model, status, *, precomputed_insights=None) -> dict:
    """Serial per-task L1 skill update."""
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
            current = read_json(path)
            continue
        try:
            if insight.get('_reflection_failure'):
                raise ModelAttemptsExhausted(insight['_reflection_failure'])
            enriched = {
                **insight,
                'source_phase': str(insight.get('source_phase') or (out / 'train').resolve()),
                'training_epoch': epoch,
            }
            current = await evolve_serial_step(model, [enriched], step, current, epoch)
        except ModelAttemptsExhausted as error:
            current, _ = skip_update(current, step, error)
            bank = step / 'experience_memory.json'
            if bank.exists():
                current['skill_memory_path'] = str(bank.resolve())
                write_json(
                    step / 'experience_retained.json',
                    {
                        'l1_update_skipped': True,
                        'l2_experience_preserved': True,
                        'skill_memory_path': str(bank.resolve()),
                    },
                )
        write_json(path, current)
    return current


async def update_l1(root, epoch: int, train: list[str], current: dict, model, status, *, mode: str = 'parallel', precomputed_insights=None) -> dict:
    if mode == 'parallel':
        return await update_l1_parallel(
            root, epoch, train, current, model, status, precomputed_insights=precomputed_insights
        )
    if mode == 'serial':
        return await update_l1_serial(
            root, epoch, train, current, model, status, precomputed_insights=precomputed_insights
        )
    raise ValueError(f'Unsupported L1 update mode: {mode!r} (expected parallel or serial)')
