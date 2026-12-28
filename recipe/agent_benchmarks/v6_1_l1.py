"""LayerEvo v6.1 L1: epoch-level global outline + parallel per-section skill materialization.

Built additively on top of v6_l1 so running v6 jobs remain completely unaffected:
- Stage 1 (reflection): identical parallel per-trajectory reflection (v6_l1.reflect).
- Stage 2 (parallel_skill_update):
  1. Accumulate all valid training insights into one experience_memory.json (preserving mNNNN IDs).
  2. Run memory_l1.organize_memory ONCE for the entire epoch (global view, up to 12 capability sections).
  3. Materialize each section with observed successful procedures IN PARALLEL (bounded semaphore).
  4. Merge materialized skills into the existing library without blindly deleting prior rules,
     enforce v6 strict size/contract/step limits (<=1200/skill, <=8 steps, <=8000 total library),
     and emit the exact same state schema expected by v5_backend.seal().
"""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import re
import time

from layerevo.evolution import skill_memory
from recipe.agent_benchmarks import isolated_l1, v5_l1, v6_l1
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import ask, read, write

VERSION = 'v6.1-parallel-l1'
DEFAULT_MAX_SKILL_CHARACTERS = v6_l1.DEFAULT_MAX_SKILL_CHARACTERS
DEFAULT_MAX_SINGLE_SKILL_CHARACTERS = v6_l1.DEFAULT_MAX_SINGLE_SKILL_CHARACTERS
DEFAULT_MAX_SKILL_STEPS = v6_l1.DEFAULT_MAX_SKILL_STEPS
DEFAULT_CONTEXT_TOKENS = v6_l1.DEFAULT_CONTEXT_TOKENS
DEFAULT_SECTION_CONCURRENCY = 6


def _render_library(entries):
    return '\n'.join(
        json.dumps({'id': entry['id'], **entry['skill']}, ensure_ascii=False)
        for entry in entries
    )


def _normalize_key(text):
    return re.sub(r'[^a-z0-9]+', ' ', str(text or '').lower()).strip()


def _next_rule_id(entries):
    nums = []
    for entry in entries:
        m = re.fullmatch(r'r(\d+)', str(entry.get('id', '')))
        if m:
            nums.append(int(m.group(1)))
    return f'r{(max(nums) + 1 if nums else 1):03d}'


def _merge_section_entries(existing, new_entries, *, max_characters=DEFAULT_MAX_SKILL_CHARACTERS):
    """Merge parallel section skills into existing library without blind deletion.

    - Matching normalized title replaces/refines the existing rule in place (keeps its rNNN ID).
    - New distinct capability families are appended with fresh sequential rNNN IDs.
    - If total serialized length exceeds max_characters, drop lowest-evidence newly-added entries first
      so previously validated rules are preserved.
    """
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

    # Enforce library character budget deterministically.
    while merged and len(_render_library(merged)) > max_characters:
        if added_indices:
            drop_idx = min(added_indices, key=lambda i: (len(merged[i].get('evidence', [])), -i))
            merged.pop(drop_idx)
            added_indices = [i - 1 if i > drop_idx else i for i in added_indices if i != drop_idx]
        elif len(merged) > 1:
            merged.pop()
        else:
            break
    return merged


def _validate_materialized_section(payload, model):
    if not isinstance(payload, dict) or not isinstance(payload.get('edits'), list) or len(payload['edits']) != 1:
        raise ValueError('Return exactly one edit for this capability section')
    edit = payload['edits'][0]
    if not isinstance(edit, dict) or set(edit) != {'rule_id', 'skill'}:
        raise ValueError('Each edit must contain rule_id and skill only (no evidence field)')
    skill = edit['skill']
    if not isinstance(skill, dict) or set(skill) != {'category', 'title', 'applicability', 'steps', 'completion', 'recovery'}:
        raise ValueError('Skill must contain category, title, applicability, steps, completion, recovery')
    v5_l1.validate_skill_entry(
        skill,
        getattr(model, 'l1_environment_contract', None),
        benchmark=getattr(model, 'benchmark_name', None),
        max_single_chars=getattr(model, 'max_single_skill_characters', DEFAULT_MAX_SINGLE_SKILL_CHARACTERS),
        max_steps=getattr(model, 'max_skill_steps', DEFAULT_MAX_SKILL_STEPS),
    )


def reflector(benchmark, base_url=None, **kwargs):
    """Build a v6.1 reflector (identical prompts, contract, and guards to v6_l1)."""
    kwargs.setdefault('reflection_concurrency', DEFAULT_SECTION_CONCURRENCY)
    model = v6_l1.reflector(benchmark, base_url, **kwargs)
    model.section_concurrency = int(kwargs.get('reflection_concurrency', DEFAULT_SECTION_CONCURRENCY))
    return model


reflect = v6_l1.reflect
_contract_for = v6_l1._contract_for


async def _materialize_section(idx, section, by_id, model, folder, semaphore):
    rec_ids = [rid for rid in section.get('record_ids', []) if rid in by_id]
    success_records = [by_id[rid] for rid in rec_ids if by_id[rid].get('successful_procedure')]
    if not success_records:
        return {'status': 'skipped', 'reason': 'no_observed_success', 'section': section.get('name')}
    target_id = f'sec{idx:02d}'
    views = [isolated_l1.success_view(row) for row in success_records]
    valid_ids = [row['task_id'] for row in success_records]
    material_context = {
        'target_rule_id': target_id,
        'section': {
            'name': section.get('name', ''),
            'scope': section.get('scope', ''),
            'gaps': section.get('gaps', ''),
        },
        'records': views,
        'evidence_reference_indices': {rid: [0] for rid in valid_ids},
    }
    prompt = (
        isolated_l1.MATERIALIZATION
        + '\nGeneralize ONE reusable capability-family skill covering the supplied successful records. '
        + f'Use strict limits: <= {getattr(model, "max_single_skill_characters", DEFAULT_MAX_SINGLE_SKILL_CHARACTERS)} chars, '
        + f'<= {getattr(model, "max_skill_steps", DEFAULT_MAX_SKILL_STEPS)} concise steps.\n'
        + getattr(model, 'l1_method_instructions', '')
        + '\n'
        + json.dumps(material_context, ensure_ascii=False)
    )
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
            write(folder / f'section_{idx:02d}_skipped.json', {'section': section.get('name'), 'error': detail})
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


async def update_l1(root, epoch, train, current, model, status, *, precomputed_insights=None):
    """Epoch-level parallel L1 update: global outline -> parallel per-section materialization -> merge."""
    from recipe.alfworld import memory_l1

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
        return read(update_path)

    # Preserve backward compatibility with v5_backend.seal() scanning epochXX/taskNNN/experience_memory.json.
    compat_step = out / f'task{len(train):03d}'
    compat_step.mkdir(parents=True, exist_ok=True)

    previous_memory = []
    if current.get('skill_memory_path') and Path(current['skill_memory_path']).is_file():
        previous_memory = read(Path(current['skill_memory_path']))

    valid_insights = [
        {
            **row,
            'source_phase': str(row.get('source_phase') or (out / 'train').resolve()),
            'training_epoch': epoch,
        }
        for row in insights
        if not row.get('_reflection_failure')
    ]
    merged_records = skill_memory.merge_experiences(previous_memory, valid_insights, epoch)
    bank_path = step / 'experience_memory.json'
    write(bank_path, merged_records)
    write(compat_step / 'experience_memory.json', merged_records)

    status(stage='parallel_skill_outline', epoch=epoch, records=len(merged_records))
    with v6_l1._scoped_v6_guards(model):
        outline = await memory_l1.organize_memory(model, merged_records, step / 'organization')

    sections = outline.get('sections', [])
    by_id = {row['task_id']: row for row in merged_records}
    conc = max(1, int(getattr(model, 'section_concurrency', DEFAULT_SECTION_CONCURRENCY)))
    semaphore = asyncio.Semaphore(conc)
    status(stage='parallel_skill_materialize', epoch=epoch, sections=len(sections), concurrency=conc)
    with v6_l1._scoped_v6_guards(model):
        results = await asyncio.gather(*(
            _materialize_section(i, sec, by_id, model, step / 'sections', semaphore)
            for i, sec in enumerate(sections, 1)
        ))

    new_entries = [res['entry'] for res in results if res['status'] == 'ok']
    existing_entries = list(current.get('skill_entries') or [])
    max_chars = int(getattr(model, 'max_skill_characters', DEFAULT_MAX_SKILL_CHARACTERS))
    merged_entries = _merge_section_entries(existing_entries, new_entries, max_characters=max_chars)
    runtime_text = _render_library(merged_entries)

    summary = {
        'version': VERSION,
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
        'section_results': [
            {k: v for k, v in r.items() if k != 'entry'} for r in results
        ],
    }
    write(step / 'parallel_summary.json', summary)

    updated = {
        **current,
        'skills': runtime_text,
        'skill_entries': merged_entries,
        'skill_memory_path': str(bank_path.resolve()),
    }
    write(update_path, updated)
    write(compat_step / 'update.json', updated)
    return updated
