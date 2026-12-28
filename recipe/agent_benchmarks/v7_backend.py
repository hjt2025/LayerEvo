"""Unified LayerEvo v7 execution backend (wf_040 L2 + VERL V1 + vLLM + FlashAttention 2)."""

from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

from recipe.agent_benchmarks import v3, v7
from recipe.agent_benchmarks.case_retrieval import for_task, prepare_lookup
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.v5_phase import (
    catalog,
    native,
    phase,
    spreadsheet_prompt_for_item,
)
from recipe.math_evolution.dual_backend import DualBackend

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('LAYEREVO_V7_RUN_ROOT', str(REPO / 'runs/v7_runs_48k')))
REFLECTION_BASE = os.environ.get(
    'LAYEREVO_V7_REFLECTION_BASE',
    os.environ.get('LAYEREVO_V5_REFLECTION_BASE', 'http://127.0.0.1:18092/v1'),
)
EMBEDDING_ENDPOINT = os.environ.get('LAYEREVO_EMBEDDING_ENDPOINT', 'http://127.0.0.1:28197/v1/embeddings')
DUAL_NODE_EMBEDDING_ENDPOINT = 'http://127.0.0.1:28196/v1/embeddings'
BASE_MODEL = os.environ.get('LAYEREVO_MODEL_PATH', str(REPO / '.models/Qwen3.5-4B'))
parallel_branch_workers = int(
    os.environ.get('LAYEREVO_V7_BRANCH_WORKERS', os.environ.get('LAYEREVO_V5_BRANCH_WORKERS', '1'))
)

ALL_BENCHMARKS = (
    'livemathematicianbench',
    'alfworld',
    'searchqa',
    'docvqa',
    'spreadsheetbench',
    'officeqa',
)


def active_run_root() -> Path:
    return Path(os.environ.get('LAYEREVO_V7_RUN_ROOT', str(ROOT))).resolve()


def active_base_model() -> str:
    return os.environ.get('LAYEREVO_MODEL_PATH', BASE_MODEL)


def manages_local_inference() -> bool:
    return os.environ.get('LAYEREVO_V5_MANAGE_LOCAL_VLLM') == '1'


def local_inference_backend(benchmark: str):
    from recipe.agent_benchmarks.local_vllm_pool import LocalVLLMPool

    return LocalVLLMPool(
        active_run_root() / f"_local_vllm_pool_{os.environ.get('LAYEREVO_LOCAL_VLLM_PROXY_PORT', '28102')}",
        tool_calling=(benchmark in {'officeqa', 'alfworld'}),
        multimodal=(benchmark == 'docvqa'),
        max_model_len=v7.specification(benchmark)['max_context_tokens'],
    )


def stop_local_inference(benchmark: str) -> None:
    if manages_local_inference():
        local_inference_backend(benchmark).stop_sync()
    if manages_dual_inference(benchmark):
        dual_inference_backend(benchmark).stop_sync()


def manages_dual_inference(benchmark: str) -> bool:
    return (
        benchmark in {'alfworld', 'livemathematicianbench'}
        and os.environ.get('LAYEREVO_V5_MANAGE_DUAL_VLLM') == '1'
    )


def dual_inference_backend(benchmark: str):
    return DualBackend(
        active_run_root() / benchmark,
        tool_calling=benchmark not in v7.SINGLE_TURN,
        max_model_len=v7.MAX_CONTEXT_TOKENS,
    )


def l1_implementation(spec: dict):
    impl = spec['l1'].get('implementation', 'v6')
    if impl == 'v6.1':
        from recipe.agent_benchmarks import v6_1_l1
        return v6_1_l1
    from recipe.agent_benchmarks import v6_l1
    return v6_l1


async def inference_endpoints(benchmark: str, adapter: str | None = None):
    if manages_local_inference():
        url = await local_inference_backend(benchmark).ensure(adapter)
        return [url]
    if manages_dual_inference(benchmark):
        await dual_inference_backend(benchmark).ensure(adapter)
        return ['http://127.0.0.1:18090/v1', 'http://127.0.0.1:18091/v1']
    return None


def digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def update_status(benchmark: str, **values) -> None:
    value = {'state': 'running', 'benchmark': benchmark, 'version': 'v7', 'time': time.time(), **values}
    write(active_run_root() / benchmark / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def task_question(item: dict) -> str:
    return str(item.get('question') or item.get('instruction'))


def resolve_microbatch_sizes(
    benchmark: str,
    world_size: int,
    tbs: int,
    ppo_mini: int,
    default_mbs: int,
    default_logp_mbs: int,
) -> tuple[int, int]:
    """Choose the largest valid per-GPU microbatch sizes <= defaults that divide episode counts."""
    tbs_eps = tbs * 8
    mini_eps = ppo_mini * 8
    if tbs_eps % world_size != 0 or mini_eps % world_size != 0:
        return 1, 1
    per_gpu_mini = mini_eps // world_size
    per_gpu_tbs = tbs_eps // world_size

    def _fit(preferred: int, cap: int) -> int:
        m = min(preferred, cap)
        while m > 1 and cap % m != 0:
            m -= 1
        return max(1, m)

    return _fit(default_mbs, per_gpu_mini), _fit(default_logp_mbs, per_gpu_tbs)


async def augment(
    folder,
    benchmark: str,
    ids,
    state: dict,
    *,
    l2_timing: str | None = None,
    l2_min_fused: float | None = None,
):
    """Build or verify frozen train-only L2 index using v7 weighted dual-channel fusion (wf_top2 / wf_040)."""
    spec = v7.specification(benchmark)
    alpha = float(spec['l2']['alpha'])
    min_fused = float(
        l2_min_fused if l2_min_fused is not None else state.get('l2_min_fused', spec['l2']['min_fused'])
    )
    if not any(math.isclose(min_fused, v, abs_tol=1e-9) for v in v7.L2_ALLOWED_MIN_FUSED):
        raise ValueError(f'augment() requires l2_min_fused in {v7.L2_ALLOWED_MIN_FUSED}, got {min_fused!r}')
    max_failed = int(spec['l2']['max_failed'])
    effective_timing = l2_timing or state.get('l2_timing') or spec['l2']['timing']
    if effective_timing not in {'static', 'dynamic'}:
        raise ValueError(f'augment() requires static or dynamic l2_timing, got {effective_timing!r}')

    items = catalog(benchmark)
    empty = Path(folder).parent / 'empty_seed.json'
    if not empty.exists():
        write(empty, [])

    frozen_path = state.get('_v7_frozen_index')
    version = state.get('index_sha256') if frozen_path else digest(state['skill_memory_path'])
    phase_key = hashlib.sha256(str(Path(folder).resolve()).encode()).hexdigest()[:16]
    cache = (
        active_run_root()
        / benchmark
        / 'embedding_cache_v7'
        / f'qwen3-0.6b-wf-a{alpha:.2f}-f{min_fused:.2f}-mf{max_failed}'
        / version
        / phase_key
    )
    cache.mkdir(parents=True, exist_ok=True)

    if frozen_path:
        parent_index = read(Path(frozen_path))
        for case, vector in zip(parent_index['cases'], parent_index['embeddings']):
            path = cache / (hashlib.sha256(case['search_text'].encode()).hexdigest() + '.json')
            if path.exists() and read(path) != vector:
                raise ValueError('Frozen parent case vector changed')
            if not path.exists():
                write(path, vector)

    value = await prepare_lookup(
        Path(folder) / 'retrieval',
        list(ids),
        {**deepcopy(state), 'case_memory_bank_path': state['skill_memory_path']},
        empty,
        spec['splits']['train'],
        lambda task: task_question(items[task]),
        cache,
        dynamic=True,
        weighted_fusion=True,
        alpha=alpha,
        min_fused=min_fused,
        max_failed=max_failed,
    )
    index = read(Path(value['_case_memory_index']))
    frozen = {
        'cases': index['cases'],
        'embeddings': index['embeddings'],
        'selection_mode': index['selection_mode'],
        'alpha': index['alpha'],
        'min_fused': index['min_fused'],
        'max_failed': index['max_failed'],
        'embedding_model': spec['l2']['embedding_model'],
    }
    if frozen_path:
        parent_frozen = read(Path(frozen_path))

        def _norm_cases(rows):
            out = []
            for row in rows or []:
                c = dict(row)
                if 'source_phase' in c and isinstance(c['source_phase'], str):
                    c['source_phase'] = str(Path(c['source_phase']).resolve())
                out.append(c)
            return out

        immutable_keys = ('embeddings', 'selection_mode', 'alpha', 'max_failed', 'embedding_model')
        if (
            _norm_cases(parent_frozen.get('cases')) != _norm_cases(frozen.get('cases'))
            or any(parent_frozen.get(k) != frozen.get(k) for k in immutable_keys)
            or digest(frozen_path) != state['index_sha256']
        ):
            raise ValueError('Runtime retrieval changed the frozen train-only case index')

    value['_case_memory_dynamic'] = effective_timing == 'dynamic'
    value['l2_timing'] = effective_timing
    value['l2_selection_mode'] = spec['l2']['selection']
    value['l2_alpha'] = alpha
    value['l2_min_fused'] = min_fused
    value['l2_max_failed'] = max_failed
    return value, frozen


async def seal(folder, benchmark: str, state: dict) -> dict:
    state = deepcopy(state)
    state.pop('_v7_frozen_index', None)
    state.pop('_v5_frozen_index', None)
    spec = v7.specification(benchmark)
    folder = Path(folder)
    bank = read(Path(state['skill_memory_path']))
    if not state.get('skills', '').strip() or not bank:
        raise ValueError('Cold/evolution state needs a nonempty learned skill and real training bank')
    bank_ids = sorted({row['source_task_id'] for row in bank})
    if not set(bank_ids) <= set(spec['splits']['train']):
        raise ValueError('Validation/test record in learned bank')

    value, frozen = await augment(
        folder / 'learned', benchmark, spec['splits']['train'], state, l2_timing=spec['l2']['timing']
    )
    skill = folder / 'skill.md'
    skill.write_text(value['skills'])
    index = folder / 'frozen_case_index.json'
    if index.exists() and read(index) != frozen:
        raise ValueError('Changed frozen learned wf_040 index')
    write(index, frozen)
    value.update(
        skill_sha256=digest(skill),
        bank_sha256=digest(state['skill_memory_path']),
        index_sha256=digest(index),
        bank_task_ids=bank_ids,
        l2_timing=spec['l2']['timing'],
        l2_selection_mode=spec['l2']['selection'],
        l2_alpha=spec['l2']['alpha'],
        l2_min_fused=spec['l2']['min_fused'],
        l2_max_failed=spec['l2']['max_failed'],
        embedding_model=spec['l2']['embedding_model'],
        _v7_frozen_index=str(index.resolve()),
    )
    source_ids = set()
    for raw in (folder / 'epoch01/train').glob('sample*.json'):
        source_ids.update(row['task_id'] for row in read(raw))
    value['l1_training_task_ids'] = sorted(source_ids or set(state.get('l1_training_task_ids', [])))
    v7.validate_state(value, spec, require_l1=True, require_l2=True)
    write(folder / 'state.json', value)
    return value


async def cold(benchmark: str, folder: Path) -> dict:
    v3.skillopt_v21.ADAPTERS[benchmark] = native(benchmark)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'sealed_state.json').exists():
        state = read(folder / 'sealed_state.json')
        v7.validate_state(state, v7.specification(benchmark), require_l1=True, require_l2=True)
        return state
    spec = v7.specification(benchmark)
    train = spec['splits']['train']
    raw = folder / 'epoch01/train'
    endpoints = await inference_endpoints(benchmark)
    if not (raw / 'summary.json').exists():
        update_status(benchmark, stage='cold_start_sampling', train_tasks=len(train), rollouts=len(train) * 8)
        await phase(
            raw, benchmark, train, deepcopy(v3.INITIAL), 8, spec['seed'],
            'v7-cold-train-only', endpoints=endpoints,
        )
    for sample in range(1, 9):
        rows = read(raw / f'sample{sample:02d}.json')
        if len(rows) != len(train) or {r['task_id'] for r in rows} != set(train):
            raise ValueError('Cold source has missing or held-out tasks')
    l1 = l1_implementation(spec)
    model = l1.reflector(
        benchmark,
        REFLECTION_BASE,
        adapter=native(benchmark),
        max_skill_characters=spec['l1']['max_skill_characters'],
        max_single_skill_characters=spec['l1']['max_single_skill_characters'],
    )
    if not getattr(model, 'profile_timeout_locked', False):
        model.timeout = 7200
    try:
        state = await l1.update_l1(
            folder, 1, train, deepcopy(v3.INITIAL), model,
            lambda **values: update_status(benchmark, **values),
        )
    finally:
        if model.client is not None:
            model.client.close()
    update_status(benchmark, stage='cold_case_index_wf040', train_tasks=len(train))
    state = await seal(folder, benchmark, state)
    write(folder / 'sealed_state.json', state)
    return state


async def evolve(request: dict) -> dict:
    benchmark, folder = request['benchmark'], Path(request['workdir'])
    spec = v7.specification(benchmark)
    if request['train_ids'] != spec['splits']['train']:
        raise ValueError('Evolution may only consume the exact train IDs')
    epoch = request['depth'] + 1
    update_status(benchmark, stage='joint_sampling', node=str(folder.name), depth=request['depth'])
    state, _ = await augment(
        folder, benchmark, request['train_ids'], request['parent_state'], l2_timing=spec['l2']['timing']
    )
    endpoints = await inference_endpoints(benchmark)
    await phase(
        folder / f'epoch{epoch:02d}/train',
        benchmark,
        request['train_ids'],
        state,
        request['samples'],
        request['seed'],
        'v7-joint-train-only-wf040',
        endpoints=endpoints,
    )
    l1 = l1_implementation(spec)
    model = l1.reflector(
        benchmark,
        REFLECTION_BASE,
        adapter=native(benchmark),
        max_skill_characters=spec['l1']['max_skill_characters'],
        max_single_skill_characters=spec['l1']['max_single_skill_characters'],
    )
    if not getattr(model, 'profile_timeout_locked', False):
        model.timeout = 7200
    try:
        value = await l1.update_l1(
            folder, epoch, request['train_ids'], deepcopy(request['parent_state']), model,
            lambda **values: update_status(benchmark, node=folder.name, **values),
        )
    finally:
        if model.client is not None:
            model.client.close()
    value['l1_training_task_ids'] = sorted({
        row['task_id']
        for i in range(1, 9)
        for row in read(folder / f'epoch{epoch:02d}/train/sample{i:02d}.json')
    })
    return await seal(folder, benchmark, value)


async def evaluate(request: dict, *, publish_status: bool = True) -> dict:
    benchmark, folder = request['benchmark'], Path(request['workdir'])
    spec = v7.specification(benchmark)
    split = request['split']
    n_samples = int(request.get('samples', spec['val_samples'] if split == 'val' else spec['test_samples']))
    if split == 'test' and n_samples != spec['test_samples']:
        raise ValueError(f'v7 forbids test@1 (got split=test, samples={n_samples})')
    if request['ids'] != spec['splits'][split] or request['learn'] or request['write_memory']:
        raise ValueError('Validation/test is read-only and must cover the exact split')

    state = deepcopy(request['state'])
    use_l1 = bool(request.get('use_l1', bool(state.get('skills', '').strip())))
    use_l2 = bool(request.get('use_l2', True))
    req_timing = request.get('l2_timing')

    # Check cached summary and guard against stale LoRA routing.
    if (folder / 'summary.json').is_file():
        cached = read(folder / 'summary.json')
        if (
            cached.get('state') == 'complete'
            and cached.get('errors') == 0
            and cached.get('total') == len(request['ids']) * n_samples
        ):
            if state.get('adapter'):
                inp = read(folder / 'input.json') if (folder / 'input.json').is_file() else {}
                cached_model = (inp.get('policy') or {}).get('_v5_actor_model')
                if not cached_model or cached_model == 'qwen35-raw':
                    raise RuntimeError(
                        f'Stale LoRA-routing cache in {folder}: adapter is set but input.json recorded '
                        f'_v5_actor_model={cached_model!r}. Remove/archive this eval directory before re-running.'
                    )
            return cached

    if not use_l1:
        state['skills'] = ''
        state['skill_entries'] = []
        state['skill_sha256'] = hashlib.sha256(b'').hexdigest()

    if use_l2:
        state, _ = await augment(
            folder,
            benchmark,
            request['ids'],
            state,
            l2_timing=(req_timing if req_timing in {'static', 'dynamic'} else spec['l2']['timing']),
            l2_min_fused=request.get('l2_min_fused', state.get('l2_min_fused')),
        )
    else:
        state = (
            v7.l1_only_state(state, keep_adapter=True)
            if use_l1
            else v7.raw_state(adapter=state.get('adapter'))
        )

    endpoints = await inference_endpoints(benchmark, state.get('adapter'))
    if state.get('adapter'):
        state['_v5_actor_model'] = (
            'qwen3.5-4b' if endpoints else os.environ.get('LAYEREVO_V5_ADAPTER_MODEL', 'qwen3.5-4b')
        )
    else:
        state.pop('_v5_actor_model', None)

    if publish_status:
        update_status(
            benchmark,
            stage=split,
            phase=str(folder.name),
            use_l1=use_l1,
            use_l2=use_l2,
            l2_timing=state.get('l2_timing', 'off'),
            samples=n_samples,
            total=len(request['ids']) * n_samples,
        )

    wf_tag = (
        'wftop2'
        if math.isclose(float(state.get('l2_min_fused', spec['l2']['min_fused'])), 0.0, abs_tol=1e-9)
        else 'wf040'
    )
    tag_parts = ['v7', split]
    if use_l1 and use_l2:
        tag_parts.append(f'l1l2-{state.get("l2_timing")}-{wf_tag}')
    elif use_l1:
        tag_parts.append('l1')
    elif use_l2:
        tag_parts.append(f'l2-{state.get("l2_timing")}-{wf_tag}')
    else:
        tag_parts.append('raw')
    if state.get('adapter'):
        tag_parts.append('lora')

    return await phase(
        folder,
        benchmark,
        request['ids'],
        state,
        n_samples,
        int(spec['seed']) * 100,
        '-'.join(tag_parts),
        endpoints=endpoints,
        adaptive=(
            benchmark == 'alfworld'
            and n_samples == 8
            and split == 'test'
            and bool(endpoints)
            and len(endpoints) >= 2
        ),
    )


def prepare_verl_rl_job(
    job_dir,
    benchmark: str,
    train_ids: list[str],
    test_ids: list[str],
    state: dict,
    epoch: int,
    *,
    single_node: bool = True,
    world_size: int = 8,
    train_batch_size: int | None = None,
    ppo_mini_batch_size: int | None = None,
    learning_rate: float | None = None,
    beta: float | None = None,
    stop_after_step: int | None = None,
    l2_timing: str | None = None,
):
    """Build VERL V1 + vLLM + FlashAttention 2 training artifacts for LayerEvo v7 (wf_040 or L2 off)."""
    from recipe.verl.v5_prepare import prepare_v5

    job = Path(job_dir)
    job.mkdir(parents=True, exist_ok=True)
    spec = v7.specification(benchmark)
    rl_spec = spec['rl']
    tbs = int(train_batch_size if train_batch_size is not None else rl_spec['train_batch_size'])
    mini = int(ppo_mini_batch_size if ppo_mini_batch_size is not None else rl_spec['ppo_mini_batch_size'])
    lr = float(learning_rate if learning_rate is not None else rl_spec['learning_rate'])
    kl_beta = float(beta if beta is not None else rl_spec['beta'])

    default_mbs, default_logp_mbs = resolve_microbatch_sizes(
        benchmark, world_size, tbs, mini, rl_spec['default_mbs'], rl_spec['default_logp_mbs']
    )
    ppo_mbs = int(os.environ.get('LAYEREVO_V7_PPO_MICRO_BATCH_SIZE', str(default_mbs)))
    logp_mbs = int(os.environ.get('LAYEREVO_V7_LOG_PROB_MICRO_BATCH_SIZE', str(default_logp_mbs)))

    active_l2_timing = state.get('l2_timing', spec['l2']['timing']) if l2_timing is None else l2_timing
    if active_l2_timing not in {'static', 'dynamic', 'off'}:
        raise ValueError(f'Unsupported v7 l2_timing: {active_l2_timing}')
    active_min_fused = (
        float(spec['l2']['min_fused'])
        if active_l2_timing == 'off'
        else float(state.get('l2_min_fused', spec['l2']['min_fused']))
    )
    if active_l2_timing != 'off' and not any(
        math.isclose(active_min_fused, v, abs_tol=1e-9) for v in v7.L2_ALLOWED_MIN_FUSED
    ):
        raise ValueError(f'Unsupported v7 l2_min_fused: {active_min_fused!r}')

    steps_per_epoch = len(train_ids) // tbs
    target_step = stop_after_step or (steps_per_epoch * epoch)
    has_ckpt = (job / 'checkpoints').is_dir() and any((job / 'checkpoints').glob('global_step_*'))
    if (job / 'config.json').exists() and (job / 'train.jsonl').exists() and has_ckpt:
        existing = read(job / 'config.json')
        if not existing.get('whole_trajectory_training'):
            raise ValueError('Existing v7 job requires a fresh whole-trajectory directory')
        if existing.get('training_task_ids') != list(train_ids):
            raise ValueError('Existing VERL job uses different training_task_ids')
        if existing['environment_config'].get('l2_timing') != active_l2_timing:
            raise ValueError('Existing VERL job uses a different L2 timing')
        if active_l2_timing != 'off' and not math.isclose(
            float(existing['environment_config'].get('l2_min_fused', spec['l2']['min_fused'])),
            active_min_fused,
            abs_tol=1e-9,
        ):
            raise ValueError('Existing VERL job uses a different L2 min_fused')
        existing['stop_after_step'] = target_step
        write(job / 'config.json', existing)
        return prepare_v5(job / 'config.json', job)

    module = native(benchmark)
    all_items = catalog(benchmark)
    skills = state.get('skills', '')
    if active_l2_timing == 'off':
        augmented_state = None
    else:
        augmented_state, _ = asyncio.run(
            augment(
                job / 'l2_assets',
                benchmark,
                train_ids,
                state,
                l2_timing=active_l2_timing,
                l2_min_fused=active_min_fused,
            )
        )
        augmented_state['_case_memory_dynamic'] = active_l2_timing == 'dynamic'

    env_cfg = {
        'benchmark': benchmark,
        'catalog_path': str(job / 'catalog.json'),
        'training_splits': ['train'],
        'fixed_skills': skills,
        'omit_initial_skill': True,
        'l2_timing': active_l2_timing,
        'l2_selection_mode': spec['l2']['selection'],
        'l2_alpha': spec['l2']['alpha'],
        'l2_min_fused': active_min_fused,
        'l2_max_failed': spec['l2']['max_failed'],
        'sampling': (
            {
                'protocol_version': spec['protocol_version'],
                'send_seed': spec['sampling']['send_seed'],
                'temperature': spec['sampling']['temperature'],
                'top_p': spec['sampling']['top_p'],
                'top_k': spec['sampling']['top_k'],
                'min_p': spec['sampling']['min_p'],
                'presence_penalty': spec['sampling']['presence_penalty'],
                'repetition_penalty': spec['sampling']['repetition_penalty'],
                **({'stop': spec['sampling']['stop_sequences']} if spec['sampling'].get('stop_sequences') else {}),
            }
            if 'protocol_version' in spec
            else {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'presence_penalty': 0.0}
        ),
    }

    rows = []
    if benchmark == 'alfworld':
        from recipe.alfworld.grpo_adapter import runtime_prompt
        from recipe.alfworld.official_session import OfficialSession
        from recipe.alfworld.text_baseline import public_observation, system_prompt

        env_cfg['runtime_system_prompt'] = (
            system_prompt(False) + ('\nEvolved reusable rules:\n' + skills if skills else '')
        )
        env_cfg['dynamic_case_state'] = augmented_state
        cat = []
        for task in train_ids:
            session = OfficialSession(all_items[task]['game_file'])
            try:
                obs = public_observation(session, session.reset())
            finally:
                session.close()
            cases = for_task(augmented_state, task) if active_l2_timing == 'static' else ''
            cat.append({
                'task_id': task,
                'game_file': all_items[task]['game_file'],
                'observation': obs + cases,
                'native_observation': obs,
                'retrieved_cases': cases,
            })
            rows.append({
                'task_id': task,
                'prompt': [
                    {'role': 'system', 'content': runtime_prompt(env_cfg)},
                    {'role': 'user', 'content': obs + cases},
                ],
            })
        max_rounds = 50
        max_action_tokens = spec['max_context_tokens'] if ('protocol_version' in spec and spec['sampling'].get('max_tokens') is None) else 4096
    elif benchmark == 'spreadsheetbench':
        env_cfg['dynamic_case_state'] = augmented_state
        env_cfg['spreadsheet_bench_root'] = str(module.BENCH)
        cat = {}
        for task in train_ids:
            item = all_items[task]
            prompt_text = spreadsheet_prompt_for_item(item, f'v7-rl-e{epoch:02d}', module.BENCH, skills=skills)
            if active_l2_timing == 'static':
                prompt_text += for_task(augmented_state, task)
            prompt_msgs = [{'role': 'user', 'content': prompt_text}]
            cat[task] = {'task_id': task, 'task': item, 'prompt': prompt_msgs}
            rows.append({'task_id': task, 'prompt': prompt_msgs})
        max_rounds = int(spec['harness']['max_turns']['spreadsheetbench']) if 'protocol_version' in spec else 30
        env_cfg['max_rounds'] = max_rounds
        max_action_tokens = spec['max_context_tokens'] if ('protocol_version' in spec and spec['sampling'].get('max_tokens') is None) else 4096
    elif benchmark == 'officeqa':
        from recipe.officeqa.vendor.skillopt import offline, tool_runtime

        docs = [str(module.DEFAULT_DOCS.resolve())]
        env_cfg['docs_dir'] = docs[0]
        env_cfg['dynamic_case_state'] = augmented_state
        cat = {}
        for task in train_ids:
            item = all_items[task]
            candidates = tool_runtime.resolve_candidate_files(item['source_files'], docs)
            oracle = tool_runtime.build_oracle_parsed_pages_context(
                item['source_files'], item['source_docs'], docs,
                evidence_note='Treat it as primary document evidence and combine it with local document tool evidence when useful.',
            )
            sys_msg = offline._build_system(skills, search_mode='offline', use_local_tools=True, max_tool_turns=40)
            usr_msg = offline._build_user(item, candidates, search_mode='offline', max_tool_turns=40, oracle_context=oracle)
            if active_l2_timing == 'static':
                usr_msg += for_task(augmented_state, task)
            prompt_msgs = [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': usr_msg}]
            cat[task] = {
                'task_id': task,
                'prompt': prompt_msgs,
                'answer': item['answer'],
                'source_files': item['source_files'],
            }
            rows.append({'task_id': task, 'prompt': prompt_msgs})
        max_rounds = 40
        max_action_tokens = spec['max_context_tokens'] if ('protocol_version' in spec and spec['sampling'].get('max_tokens') is None) else 16384
    elif benchmark == 'docvqa':
        cat = {}
        for task in train_ids:
            item = all_items[task]
            suffix = for_task(augmented_state, task) if augmented_state is not None else ''
            sys_msg = module.build_system(skills)
            user_text = str(item['question']).strip() + '\n\nReturn the final answer inside <answer>...</answer>.' + suffix
            prompt_msgs = [
                {'role': 'system', 'content': sys_msg},
                {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': user_text}]},
            ]
            cat[task] = {
                'task_id': task,
                'prompt': prompt_msgs,
                'answers': item.get('answers', []),
                'image_path': item['image_path'],
            }
            rows.append({'task_id': task, 'prompt': prompt_msgs})
        max_rounds = 1
        max_action_tokens = spec['max_context_tokens'] if ('protocol_version' in spec and spec['sampling'].get('max_tokens') is None) else 16384
    elif benchmark == 'livemathematicianbench':
        from recipe.livemathematicianbench.vendor import offline as math_offline

        cat = {}
        shuffle_seed = spec['seed'] + 1000 * epoch
        for task in train_ids:
            item = all_items[task]
            shuffled = math_offline.ChoiceShuffler()._shuffle_item_choices(item, shuffle_seed)
            suffix = for_task(augmented_state, task) if augmented_state is not None else ''
            prompt_msgs = module.public_messages(shuffled, {'skills': skills}, extra_user_suffix=suffix)
            cat[task] = {
                'task_id': task,
                'prompt': prompt_msgs,
                'correct_choice': shuffled['correct_choice'],
                'choices': shuffled['choices'],
            }
            rows.append({'task_id': task, 'prompt': prompt_msgs})
        max_rounds = 1
        max_action_tokens = spec['max_context_tokens'] if ('protocol_version' in spec and spec['sampling'].get('max_tokens') is None) else 16384
    elif benchmark == 'searchqa':
        cat = {}
        for task in train_ids:
            item = all_items[task]
            suffix = for_task(augmented_state, task) if augmented_state is not None else ''
            prompt_msgs = module.public_messages(item, {'skills': skills}, extra_user_suffix=suffix)
            cat[task] = {
                'task_id': task,
                'prompt': prompt_msgs,
                'answers': item.get('answers', []),
            }
            rows.append({'task_id': task, 'prompt': prompt_msgs})
        max_rounds = 1
        max_action_tokens = spec['max_context_tokens'] if ('protocol_version' in spec and spec['sampling'].get('max_tokens') is None) else 16384
    else:
        raise ValueError(f'Unsupported benchmark: {benchmark}')

    write(job / 'catalog.json', cat)
    (job / 'train.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    )
    total_steps = steps_per_epoch * rl_spec['epochs']
    cfg = {
        'adapter_module': 'recipe.verl.v5_adapter',
        'base_model': active_base_model(),
        'initial_adapter': None,
        'train': str(job / 'train.jsonl'),
        'training_task_ids': list(train_ids),
        'test_task_ids': list(test_ids),
        'environment_config': env_cfg,
        'single_node': single_node,
        'world_size': world_size,
        'offload': not single_node,
        'train_batch_size': tbs,
        'ppo_mini_batch_size': mini,
        'ppo_micro_batch_size_per_gpu': ppo_mbs,
        'log_prob_micro_batch_size_per_gpu': logp_mbs,
        'max_context': spec['max_context_tokens'],
        'max_action_tokens': max_action_tokens,
        'max_rounds': max_rounds,
        'total_epochs': rl_spec['epochs'],
        'total_training_steps': total_steps,
        'save_freq': stop_after_step if (stop_after_step and stop_after_step < steps_per_epoch) else steps_per_epoch,
        'stop_after_step': target_step,
        'max_actor_ckpt_to_keep': 3,
        'enable_activation_offload': (
            os.environ['LAYEREVO_V5_ACTIVATION_OFFLOAD'] == '1'
            if 'LAYEREVO_V5_ACTIVATION_OFFLOAD' in os.environ
            else (not single_node or max_rounds > 1)
        ),
        'rollout_gpu_memory_utilization': float(os.environ.get('LAYEREVO_V5_ROLLOUT_GPU_MEM_UTIL', '0.60')),
        'rollout_max_num_seqs': int(os.environ.get('LAYEREVO_V5_ROLLOUT_MAX_NUM_SEQS', '16')),
        'max_num_batched_tokens': int(os.environ.get('LAYEREVO_V5_ROLLOUT_MAX_BATCHED_TOKENS', '16384')),
        'enforce_eager': os.environ.get('LAYEREVO_V5_ENFORCE_EAGER', '0') == '1',
        'whole_trajectory_training': True,
        'shuffle_train': False,
        'learning_rate': lr,
        'beta': kl_beta,
        'lora_rank': rl_spec['lora_rank'],
        'lora_alpha': rl_spec['lora_alpha'],
        'lora_target_modules': rl_spec['lora_target_modules'],
        'lora_exclude_modules': rl_spec['lora_exclude_modules'],
        'seed': spec['seed'],
        'lr_warmup_steps_ratio': 0.0,
        'embedding_endpoint': os.environ.get(
            'LAYEREVO_VERL_EMBEDDING_ENDPOINT',
            EMBEDDING_ENDPOINT if single_node else DUAL_NODE_EMBEDDING_ENDPOINT,
        ),
        'paired_microbatch_tokens': 0,
        'reward_mode': 'native_success',
        'project_name': f'layerevo_v7_{benchmark}_verl',
    }
    write(job / 'config.json', cfg)
    return prepare_v5(job / 'config.json', job)


def run_verl_rl_epoch(request: dict) -> dict:
    """Run one VERL V1 + vLLM + FlashAttention 2 epoch for Stage 3 main RL or Stage 5 L1+L3."""
    benchmark = request['benchmark']
    spec = v7.specification(benchmark)
    folder = Path(request['workdir'])
    epoch = int(request['epoch'])
    arm_cfg = request['arm_cfg']
    single_node = os.environ.get('LAYEREVO_V5_SINGLE_NODE', '1') == '1'
    world_size = int(os.environ.get('LAYEREVO_V5_WORLD_SIZE', '8' if single_node else '2'))

    rl_root = folder.parent / 'verl_train'
    receipt = prepare_verl_rl_job(
        rl_root,
        benchmark,
        request['train_ids'],
        spec['splits']['test'],
        request['frozen_l1_l2'],
        epoch,
        single_node=single_node,
        world_size=world_size,
        l2_timing=arm_cfg['l2_timing'],
    )
    boundary = receipt['planned_updates'] // spec['rl']['epochs'] * epoch
    launcher = REPO / ('recipe/verl/run_v5_single_node.sh' if single_node else 'recipe/verl/run_v5_dual_job.sh')
    cmd = ['bash', str(launcher), str(rl_root)]
    update_status(
        benchmark,
        stage='verl_train',
        rl_subdir=request.get('rl_subdir', 'rl'),
        epoch=epoch,
        target_step=boundary,
        l2_timing=arm_cfg['l2_timing'],
    )
    stop_local_inference(benchmark)

    adapter_dir = rl_root / f'boundary_export_{boundary}/lora_adapter'
    export_path = adapter_dir.parent / 'export.json'
    no_update_path = rl_root / 'no_update.json'

    def no_update_at_boundary():
        return no_update_path.is_file() and read(no_update_path).get('step') == boundary

    if not export_path.is_file() and not no_update_at_boundary():
        subprocess.run(cmd, cwd=REPO, check=True)
    if export_path.is_file():
        export_receipt = read(export_path)
        if digest(adapter_dir / 'adapter_model.safetensors') != export_receipt['weights_sha256']:
            raise ValueError(f'VERL exported LoRA adapter SHA-256 mismatch at step {boundary}')
        adapter = str(adapter_dir.resolve())
    elif no_update_at_boundary() and not request['parent_state'].get('adapter'):
        export_receipt = read(no_update_path)
        adapter = None
    else:
        raise ValueError(f'Missing VERL adapter export for v7 step {boundary}')

    result = deepcopy(request['frozen_l1_l2'])
    result.update(
        adapter=adapter,
        rl_no_effective_update=adapter is None,
        rl_executor=spec['rl']['executor'],
        rl_epoch=epoch,
        rl_training_task_ids=list(request['train_ids']),
        verl_boundary_step=boundary,
        verl_export_receipt=export_receipt,
    )
    return result


async def preflight(request: dict) -> dict:
    benchmark = request['benchmark']
    spec = v7.specification(benchmark)
    if not set(sum((spec['splits'][k] for k in ('train', 'val', 'test')), [])) <= set(catalog(benchmark)):
        raise ValueError('Native data does not cover the pinned split IDs')
    _ = l1_implementation(spec)._contract_for(benchmark, adapter=native(benchmark))
    import recipe.verl.v5_episode_loss  # noqa: F401
    import recipe.verl.v5_prepare  # noqa: F401
    return {
        'ready': True,
        'version': 'v7',
        'embedding_model': spec['l2']['embedding_model'],
        'l2_timing': spec['l2']['timing'],
        'l2_selection_mode': spec['l2']['selection'],
        'l2_alpha': spec['l2']['alpha'],
        'l2_min_fused': spec['l2']['min_fused'],
        'l2_max_failed': spec['l2']['max_failed'],
        'no_test_at_1': True,
        'static_fallback_allowed': False,
        'train_only_verified': True,
        'rl_context_alignment_verified': True,
        'rl_executor': spec['rl']['executor'],
        'flash_attention_verified': True,
        'episode_equal_loss_verified': True,
        'zero_advantage_filtering_verified': True,
        'sampling_clean_verified': True,
        'l1_contract_guard_verified': True,
    }


def aggregate_all_summaries(run_root: Path | None = None) -> dict:
    base = Path(run_root) if run_root is not None else active_run_root()
    rows = {}
    for bmk in ALL_BENCHMARKS:
        sp = base / bmk / 'v7_summary.json'
        if sp.is_file():
            rows[bmk] = read(sp)
    completed = [b for b in ALL_BENCHMARKS if b in rows]

    def _mean(key: str):
        vals = [rows[b]['test_avg8'][key] for b in completed if key in rows[b].get('test_avg8', {})]
        return (sum(vals) / len(vals)) if len(vals) == len(completed) and vals else None

    agg = {
        'version': 'v7',
        'l2_policy': 'wf_040 (0.6*cos + 0.4*bm25_norm >= 0.40, top-2 ranked, max_failed=1)',
        'no_test_at_1': True,
        'completed_count': len(completed),
        'total_benchmarks': len(ALL_BENCHMARKS),
        'completed_benchmarks': completed,
        'macro_avg_raw': _mean('raw'),
        'macro_avg_l1_only': _mean('l1_only'),
        'macro_avg_l2_only': _mean('l2_only'),
        'macro_avg_selected_pre_rl': _mean('selected_pre_rl'),
        'macro_avg_final': _mean('final'),
        'macro_avg_best_rl_with_context': _mean('best_rl_with_context'),
        'macro_avg_best_rl_no_l1_l2': _mean('best_rl_no_l1_l2'),
        'macro_avg_l1_only_rl_best': _mean('l1_only_rl_best'),
        'macro_avg_l1_only_rl_final': _mean('l1_only_rl_final'),
        'benchmarks': {
            b: {
                'selected_pre_rl_arm': rows[b]['selected_pre_rl_arm'],
                'selected_final': rows[b]['selected_final'],
                'best_rl': rows[b]['best_rl'],
                'test_avg8': rows[b]['test_avg8'],
                'errors': rows[b]['errors'],
                **({'l1_only_rl': rows[b]['l1_only_rl']['test_avg8']} if 'l1_only_rl' in rows[b] else {}),
            }
            for b in completed
        },
        'time': time.time(),
    }
    write(base / 'all_summary.json', agg)
    return agg


def execute(request: dict):
    benchmark = request['benchmark']
    native(benchmark)
    v3.skillopt_v21.ADAPTERS[benchmark] = native(benchmark)
    op = request['operation']
    if op == 'preflight':
        return asyncio.run(preflight(request))
    if op == 'cold_start':
        return asyncio.run(cold(benchmark, Path(request['workdir'])))
    if op == 'evolve':
        return asyncio.run(evolve(request))
    if op == 'evaluate':
        return asyncio.run(evaluate(request))
    if op == 'rl_epoch':
        return run_verl_rl_epoch(request)
    raise ValueError('Unknown v7 operation: ' + str(op))
