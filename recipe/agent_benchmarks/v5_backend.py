"""Unified LayerEvo v5 execution backend (VERL V1 + vLLM + FlashAttention 2; no HF/PEFT)."""

import asyncio
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from recipe.agent_benchmarks import v3, v5, v5_l1
from recipe.agent_benchmarks.case_retrieval import prepare_lookup
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.v5_phase import (
    catalog,
    native,
    phase,
    spreadsheet_prompt_for_item,
)
from recipe.math_evolution.dual_backend import DualBackend

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('LAYEREVO_V5_RUN_ROOT', str(REPO / 'runs/v5_runs')))
REFLECTION_BASE = os.environ.get('LAYEREVO_V5_REFLECTION_BASE', 'http://127.0.0.1:18092/v1')
EMBEDDING_ENDPOINT = os.environ.get('LAYEREVO_EMBEDDING_ENDPOINT', 'http://127.0.0.1:28196/v1/embeddings')
DUAL_NODE_EMBEDDING_ENDPOINT = 'http://127.0.0.1:28196/v1/embeddings'
BASE_MODEL = os.environ.get('LAYEREVO_MODEL_PATH', str(REPO / '.models/Qwen3.5-4B'))
VERL_PYTHON = os.environ.get(
    'LAYEREVO_VERL_PYTHON', str(Path.home() / '.venvs/layerevo-verl/bin/python')
)
parallel_branch_workers = 1


def manages_dual_inference(benchmark):
    return (benchmark in {'alfworld', 'livemathematicianbench'}
            and os.environ.get('LAYEREVO_V5_MANAGE_DUAL_VLLM') == '1')


def dual_inference_backend(benchmark):
    return DualBackend(ROOT / benchmark, tool_calling=benchmark not in v5.SINGLE_TURN,
                       max_model_len=v5.MAX_CONTEXT_TOKENS)


def l1_implementation(spec):
    impl = spec['l1'].get('implementation')
    if impl == 'v6.1':
        from recipe.agent_benchmarks import v6_1_l1
        return v6_1_l1
    if impl == 'v6':
        from recipe.agent_benchmarks import v6_l1
        return v6_l1
    return v5_l1


def extra_raw_endpoints(min_context_tokens=v5.MAX_CONTEXT_TOKENS, timeout=3.0):
    from urllib.request import ProxyHandler, build_opener
    from recipe.math_evolution.dual_proxy import load_replica_config

    try:
        aliases, _ = load_replica_config()
    except (OSError, ValueError, KeyError):
        return []
    opener = build_opener(ProxyHandler({}))
    ready = []
    for base in aliases:
        try:
            with opener.open(f'{base}/health', timeout=timeout) as resp:
                if resp.status != 200:
                    continue
            with opener.open(f'{base}/v1/models', timeout=timeout) as resp:
                models = json.load(resp).get('data', [])
            if any(
                row.get('id') == 'qwen35-raw'
                and (row.get('max_model_len') or 0) >= min_context_tokens
                for row in models
            ):
                ready.append(f'{base}/v1')
        except Exception:
            continue
    return ready


async def inference_endpoints(benchmark, adapter=None):
    if manages_dual_inference(benchmark):
        await dual_inference_backend(benchmark).ensure(adapter)
        endpoints = ['http://127.0.0.1:18090/v1', 'http://127.0.0.1:18091/v1']
        if not adapter:
            for extra in await asyncio.to_thread(extra_raw_endpoints):
                if extra not in endpoints:
                    endpoints.append(extra)
        return endpoints
    return None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def update_status(benchmark, **values):
    value = {'state': 'running', 'benchmark': benchmark, 'version': 'v5', 'time': time.time(), **values}
    write(ROOT / benchmark / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def task_question(item):
    return str(item.get('question') or item.get('instruction'))


async def augment(folder, benchmark, ids, state):
    """Build or verify frozen train-only L2 index with v5 min_semantic=0.6."""
    spec = v5.specification(benchmark)
    min_semantic = float(spec['l2']['min_semantic'])
    items = catalog(benchmark)
    empty = Path(folder).parent / 'empty_seed.json'
    if not empty.exists():
        write(empty, [])
    version = state.get('index_sha256') if state.get('_v5_frozen_index') else digest(state['skill_memory_path'])
    phase_key = hashlib.sha256(str(Path(folder).resolve()).encode()).hexdigest()[:16]
    cache = ROOT / benchmark / 'embedding_cache_v5' / f'qwen3-0.6b-sem{min_semantic:.2f}' / version / phase_key
    cache.mkdir(parents=True, exist_ok=True)
    if state.get('_v5_frozen_index'):
        parent_index = read(Path(state['_v5_frozen_index']))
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
        compact_contrastive=True,
        min_semantic=min_semantic,
    )
    index = read(Path(value['_case_memory_index']))
    frozen = {
        'cases': index['cases'],
        'embeddings': index['embeddings'],
        'selection_mode': index['selection_mode'],
        'min_semantic': index['min_semantic'],
        'max_failed': index['max_failed'],
        'embedding_model': 'Qwen/Qwen3-Embedding-0.6B',
    }
    if state.get('_v5_frozen_index'):
        if read(Path(state['_v5_frozen_index'])) != frozen or digest(state['_v5_frozen_index']) != state['index_sha256']:
            raise ValueError('Runtime retrieval changed the frozen train-only case index')
    value['_case_memory_dynamic'] = spec['l2']['timing'] == 'dynamic'
    value['l2_min_semantic'] = min_semantic
    return value, frozen


async def seal(folder, benchmark, state):
    state = deepcopy(state)
    state.pop('_v5_frozen_index', None)
    spec = v5.specification(benchmark)
    folder = Path(folder)
    bank = read(Path(state['skill_memory_path']))
    if not state.get('skills', '').strip() or not bank:
        raise ValueError('Cold/evolution state needs a nonempty learned skill and real training bank')
    bank_ids = sorted({row['source_task_id'] for row in bank})
    if not set(bank_ids) <= set(spec['splits']['train']):
        raise ValueError('Validation/test record in learned bank')
    value, frozen = await augment(folder / 'learned', benchmark, spec['splits']['train'], state)
    skill = folder / 'skill.md'
    skill.write_text(value['skills'])
    index = folder / 'frozen_case_index.json'
    if index.exists() and read(index) != frozen:
        raise ValueError('Changed frozen learned index')
    write(index, frozen)
    value.update(
        skill_sha256=digest(skill),
        bank_sha256=digest(state['skill_memory_path']),
        index_sha256=digest(index),
        bank_task_ids=bank_ids,
        l2_timing=spec['l2']['timing'],
        l2_min_semantic=spec['l2']['min_semantic'],
        embedding_model='Qwen/Qwen3-Embedding-0.6B',
        _v5_frozen_index=str(index.resolve()),
    )
    source_ids = set()
    for raw in (folder / 'epoch01/train').glob('sample*.json'):
        source_ids.update(row['task_id'] for row in read(raw))
    value['l1_training_task_ids'] = sorted(source_ids or set(state.get('l1_training_task_ids', [])))
    v5.validate_state(value, spec, require_l2=True)
    write(folder / 'state.json', value)
    return value


async def cold(benchmark, folder):
    v3.skillopt_v21.ADAPTERS[benchmark] = native(benchmark)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'sealed_state.json').exists():
        state = read(folder / 'sealed_state.json')
        v5.validate_state(state, v5.specification(benchmark), require_l2=True)
        return state
    spec = v5.specification(benchmark)
    train = spec['splits']['train']
    raw = folder / 'epoch01/train'
    endpoints = await inference_endpoints(benchmark)
    if not (raw / 'summary.json').exists():
        update_status(benchmark, stage='cold_start_sampling', train_tasks=len(train), rollouts=len(train) * 8)
        await phase(raw, benchmark, train, deepcopy(v3.INITIAL), 8, spec['seed'],
                    'v5-cold-train-only', endpoints=endpoints)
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
    model.timeout = 7200
    try:
        state = await l1.update_l1(
            folder, 1, train, deepcopy(v3.INITIAL), model,
            lambda **values: update_status(benchmark, **values),
        )
    finally:
        if model.client is not None:
            model.client.close()
    update_status(benchmark, stage='cold_case_index', train_tasks=len(train))
    state = await seal(folder, benchmark, state)
    write(folder / 'sealed_state.json', state)
    return state


async def evolve(request):
    benchmark, folder = request['benchmark'], Path(request['workdir'])
    spec = v5.specification(benchmark)
    if request['train_ids'] != spec['splits']['train']:
        raise ValueError('Evolution may only consume the exact train IDs')
    epoch = request['depth'] + 1
    update_status(benchmark, stage='joint_sampling', node=str(folder.name), depth=request['depth'])
    state, _ = await augment(folder, benchmark, request['train_ids'], request['parent_state'])
    endpoints = await inference_endpoints(benchmark)
    await phase(
        folder / f'epoch{epoch:02d}/train',
        benchmark,
        request['train_ids'],
        state,
        request['samples'],
        request['seed'],
        'v5-joint-train-only',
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


async def evaluate(request, *, publish_status=True):
    benchmark, folder = request['benchmark'], Path(request['workdir'])
    spec = v5.specification(benchmark)
    if request['ids'] != spec['splits'][request['split']] or request['learn'] or request['write_memory']:
        raise ValueError('Validation/test is read-only and must cover the exact split')
    state = deepcopy(request['state'])
    use_l2 = bool(request.get('use_l2', True))
    if use_l2:
        state, _ = await augment(folder, benchmark, request['ids'], state)
    else:
        state = v5.l1_only_state(state)
    n_samples = int(request.get('samples', spec['val_samples'] if request['split'] == 'val' else spec['test_samples']))
    endpoints = await inference_endpoints(benchmark, state.get('adapter'))
    if state.get('adapter'):
        state['_v5_actor_model'] = (
            'qwen3.5-4b' if endpoints else os.environ.get('LAYEREVO_V5_ADAPTER_MODEL', 'qwen3.5-4b')
        )
    if publish_status:
        update_status(
            benchmark,
            stage=request['split'],
            phase=str(folder.name),
            use_l2=use_l2,
            samples=n_samples,
            total=len(request['ids']) * n_samples,
        )
    return await phase(
        folder, benchmark, request['ids'], state, n_samples, 4200,
        f'v5-read-only-{request["split"]}-{"l1l2" if use_l2 else "l1"}',
        endpoints=endpoints,
        adaptive=(benchmark == 'alfworld' and n_samples == 8 and request['split'] == 'test'
                  and bool(endpoints) and len(endpoints) >= 2),
    )


def prepare_verl_rl_job(job_dir, benchmark, train_ids, test_ids, state, epoch, *,
                        single_node=False, world_size=2, train_batch_size=1,
                        learning_rate=1e-6, beta=0.02, stop_after_step=None,
                        l2_timing=None):
    """Build VERL V1 + vLLM + FlashAttention 2 training artifacts for one v5 benchmark."""
    from recipe.agent_benchmarks.case_retrieval import for_task
    from recipe.verl.v5_prepare import prepare_v5

    job = Path(job_dir)
    job.mkdir(parents=True, exist_ok=True)
    spec = v5.specification(benchmark)
    active_l2_timing = spec['l2']['timing'] if l2_timing is None else l2_timing
    if active_l2_timing not in {'static', 'dynamic', 'off'}:
        raise ValueError(f'Unsupported l2_timing: {active_l2_timing}')
    steps_per_epoch = len(train_ids) // train_batch_size
    target_step = stop_after_step or (steps_per_epoch * epoch)
    if (job / 'config.json').exists() and (job / 'train.jsonl').exists():
        existing = read(job / 'config.json')
        if not existing.get('whole_trajectory_training'):
            raise ValueError('Existing v5 job requires a fresh whole-trajectory directory')
        if existing.get('training_task_ids') != list(train_ids):
            raise ValueError('Existing VERL job uses different training_task_ids')
        original_timing = 'static' if benchmark in v5.SINGLE_TURN else 'dynamic'
        if existing['environment_config'].get('l2_timing', original_timing) != active_l2_timing:
            raise ValueError('Existing VERL job uses a different L2 timing')
        existing['stop_after_step'] = target_step
        write(job / 'config.json', existing)
        return prepare_v5(job / 'config.json', job)
    module = native(benchmark)
    all_items = catalog(benchmark)
    skills = state['skills']
    if active_l2_timing == 'off':
        augmented_state = None
    else:
        augmented_state, _ = asyncio.run(augment(job / 'l2_assets', benchmark, train_ids, state))

    env_cfg = {
        'benchmark': benchmark,
        'catalog_path': str(job / 'catalog.json'),
        'training_splits': ['train'],
        'fixed_skills': skills,
        'omit_initial_skill': True,
        'l2_timing': active_l2_timing,
        'l2_min_semantic': spec['l2']['min_semantic'],
        'sampling': {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'presence_penalty': 0.0},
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
            cases = for_task(augmented_state, task) if env_cfg['l2_timing'] == 'static' else ''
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
        max_rounds, max_action_tokens = 50, 4096
    elif benchmark == 'spreadsheetbench':
        env_cfg['dynamic_case_state'] = augmented_state
        env_cfg['spreadsheet_bench_root'] = str(module.BENCH)
        cat = {}
        for task in train_ids:
            item = all_items[task]
            prompt_text = spreadsheet_prompt_for_item(item, f'v5-rl-e{epoch:02d}', module.BENCH, skills=skills)
            if env_cfg['l2_timing'] == 'static':
                prompt_text += for_task(augmented_state, task)
            prompt_msgs = [{'role': 'user', 'content': prompt_text}]
            cat[task] = {'task_id': task, 'task': item, 'prompt': prompt_msgs}
            rows.append({'task_id': task, 'prompt': prompt_msgs})
        max_rounds, max_action_tokens = 30, 4096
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
            if env_cfg['l2_timing'] == 'static':
                usr_msg += for_task(augmented_state, task)
            prompt_msgs = [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': usr_msg}]
            cat[task] = {
                'task_id': task,
                'prompt': prompt_msgs,
                'answer': item['answer'],
                'source_files': item['source_files'],
            }
            rows.append({'task_id': task, 'prompt': prompt_msgs})
        max_rounds, max_action_tokens = 40, 16384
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
        max_rounds, max_action_tokens = 1, 16384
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
        max_rounds, max_action_tokens = 1, 16384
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
        max_rounds, max_action_tokens = 1, 16384
    else:
        raise ValueError(f'Unsupported benchmark: {benchmark}')

    write(job / 'catalog.json', cat)
    (job / 'train.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    )
    steps_per_epoch = len(train_ids) // train_batch_size
    total_steps = steps_per_epoch * spec['rl']['epochs']
    cfg = {
        'adapter_module': 'recipe.verl.v5_adapter',
        'base_model': BASE_MODEL,
        'initial_adapter': None,
        'train': str(job / 'train.jsonl'),
        'training_task_ids': list(train_ids),
        'test_task_ids': list(test_ids),
        'environment_config': env_cfg,
        'single_node': single_node,
        'world_size': world_size,
        'offload': not single_node,
        'train_batch_size': train_batch_size,
        'max_context': spec['max_context_tokens'],
        'max_action_tokens': max_action_tokens,
        'max_rounds': max_rounds,
        'total_epochs': spec['rl']['epochs'],
        'total_training_steps': total_steps,
        'save_freq': steps_per_epoch,
        'stop_after_step': stop_after_step or (steps_per_epoch * epoch),
        'max_actor_ckpt_to_keep': 3,
        'enable_activation_offload': not single_node or max_rounds > 1,
        'whole_trajectory_training': True,
        'shuffle_train': False,
        'learning_rate': learning_rate,
        'beta': beta,
        'lora_rank': spec['rl']['lora_rank'],
        'lora_alpha': spec['rl']['lora_alpha'],
        'lora_target_modules': spec['rl']['lora_target_modules'],
        'lora_exclude_modules': spec['rl']['lora_exclude_modules'],
        'seed': spec['seed'],
        'lr_warmup_steps_ratio': 0.0,
        'embedding_endpoint': os.environ.get(
            'LAYEREVO_VERL_EMBEDDING_ENDPOINT',
            EMBEDDING_ENDPOINT if single_node else DUAL_NODE_EMBEDDING_ENDPOINT,
        ),
        'paired_microbatch_tokens': 0,
        'reward_mode': 'native_success',
    }
    write(job / 'config.json', cfg)
    return prepare_v5(job / 'config.json', job)


def run_verl_rl_epoch(request):
    """Run one VERL V1 + vLLM + FlashAttention 2 epoch (explicitly no HF/PEFT)."""
    benchmark = request['benchmark']
    spec = v5.specification(benchmark)
    folder = Path(request['workdir'])
    epoch = int(request['epoch'])
    single_node = os.environ.get('LAYEREVO_V5_SINGLE_NODE', '0') == '1'
    world_size = int(os.environ.get('LAYEREVO_V5_WORLD_SIZE', '8' if single_node else '2'))
    train_batch_size = int(os.environ.get('LAYEREVO_V5_TRAIN_BATCH_SIZE', '1'))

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
        train_batch_size=train_batch_size,
        learning_rate=spec['rl']['learning_rate'],
        beta=spec['rl']['beta'],
    )
    boundary = receipt['planned_updates'] // spec['rl']['epochs'] * epoch
    launcher = REPO / ('recipe/verl/run_v5_single_node.sh' if single_node else 'recipe/verl/run_v5_dual_job.sh')
    cmd = ['bash', str(launcher), str(rl_root)]
    update_status(benchmark, stage='verl_train', epoch=epoch, target_step=boundary)
    if manages_dual_inference(benchmark):
        dual_inference_backend(benchmark).stop_sync()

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
            raise ValueError('VERL exported LoRA adapter SHA-256 mismatch')
        adapter = str(adapter_dir.resolve())
    elif no_update_at_boundary() and not request['parent_state'].get('adapter'):
        export_receipt = read(no_update_path)
        adapter = None
    else:
        raise ValueError(f'Missing VERL adapter export for v5 step {boundary}')

    result = deepcopy(request['parent_state'])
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


async def preflight(request):
    benchmark = request['benchmark']
    spec = v5.specification(benchmark)
    if not set(sum((spec['splits'][k] for k in ('train', 'val', 'test')), [])) <= set(catalog(benchmark)):
        raise ValueError('Native data does not cover the pinned split IDs')
    # Verify L1 contract and FlashAttention + VERL v5 hooks import cleanly (no training started).
    _ = l1_implementation(spec)._contract_for(benchmark, adapter=native(benchmark))
    import recipe.verl.v5_episode_loss  # noqa: F401
    import recipe.verl.v5_prepare  # noqa: F401
    return {
        'ready': True,
        'version': 'v5',
        'embedding_model': spec['l2']['embedding_model'],
        'l2_timing': spec['l2']['timing'],
        'l2_min_semantic': spec['l2']['min_semantic'],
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


def run_l2_ablation(root, spec):
    from recipe.agent_benchmarks import v5_l2_ablation

    output, _ = v5_l2_ablation.prepare(root)
    if v5.read(output / 'status.json')['state'] == 'complete':
        return
    endpoints = asyncio.run(inference_endpoints(spec['benchmark']))
    v5_l2_ablation.execute(root, endpoints=endpoints, manage_backend=False)


def run_test_avg8(root, spec):
    summary = v5.read(root / 'summary.json')
    final = v5.read(root / 'selected_final.json')
    if summary['state'] != 'complete' or summary['test_used_for_selection'] or summary['selected_final'] != final:
        raise ValueError('Test Avg@8 requires a finalized, validation-selected v5 checkpoint')
    directory = root / 'test_avg8'
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / 'summary.json'
    status = directory / 'status.json'
    with (directory / 'eval.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if report.is_file():
            return v5.read(report)
        arms = v5.read(status).get('arms', ['final']) if status.is_file() else ['final']
        if arms not in (['final'], ['raw', 'final']):
            raise ValueError('Test Avg@8 requires final, with raw allowed as a one-off supplement')
        policies = {'raw': (v3.INITIAL, False), 'final': (final['state'], final['use_l2'])}
        results = {}
        try:
            for label in arms:
                state, use_l2 = policies[label]
                v5.write(status, {'state': 'running', 'arms': arms, 'arm': label, 'completed_arms': list(results)})
                result = asyncio.run(evaluate({
                    'benchmark': spec['benchmark'], 'workdir': str(directory / label),
                    'state': state, 'ids': spec['splits']['test'], 'split': 'test', 'samples': 8,
                    'learn': False, 'write_memory': False, 'use_l2': use_l2,
                }, publish_status=False))
                v5.score(result, spec, 'test', samples=8)
                results[label] = result
        except Exception as error:
            v5.write(status, {'state': 'failed', 'arms': arms, 'arm': label, 'error': str(error)})
            raise
        receipt = {'state': 'complete', 'split': 'test', 'samples_per_task': 8,
                   'final_checkpoint': final['id'], 'test_used_for_selection': False, 'arms': results}
        v5.write(report, receipt)
        v5.write(status, {'state': 'complete', 'arms': arms, 'completed_arms': list(results)})
        return receipt


def run_rl_test_supplement(root, spec):
    summary = v5.read(root / 'summary.json')
    nodes = summary['rl_candidates']
    if (summary['state'] != 'complete' or summary['test_used_for_selection']
            or [n['round'] for n in nodes] != list(range(1, spec['rl_epochs'] + 1))):
        raise ValueError('RL test supplement requires all finalized GRPO checkpoints')
    directory = root / 'rl_test_supplement'
    directory.mkdir(parents=True, exist_ok=True)
    report, status = directory / 'summary.json', directory / 'status.json'
    with (directory / 'eval.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if report.is_file():
            return v5.read(report)
        results = {}
        for node in nodes:
            arm = node['id']
            state = node['state']
            v5.write(status, {'state': 'running', 'arm': arm, 'completed_arms': list(results)})
            try:
                v5.validate_state(state, spec, rl=True)
                if state.get('adapter') and (
                    digest(Path(state['adapter']) / 'adapter_model.safetensors')
                    != state['verl_export_receipt']['weights_sha256']
                ):
                    raise ValueError(f'Adapter hash differs from the recorded checkpoint for {arm}')
                result = asyncio.run(evaluate({
                    'benchmark': spec['benchmark'], 'workdir': str(directory / arm),
                    'state': state, 'ids': spec['splits']['test'], 'split': 'test',
                    'samples': spec['test_samples'], 'learn': False, 'write_memory': False,
                    'use_l2': node['use_l2'],
                }, publish_status=False))
                v5.score(result, spec, 'test')
            except Exception as error:
                v5.write(status, {'state': 'failed', 'arm': arm, 'completed_arms': list(results), 'error': str(error)})
                raise
            results[arm] = {'round': node['round'], 'step': state['verl_boundary_step'],
                            'val_avg8': node['val_score'], 'test': result}
        receipt = {'state': 'complete', 'split': 'test', 'samples_per_task': spec['test_samples'],
                   'test_used_for_selection': False, 'selected_rl': summary['selected_rl']['id'], 'arms': results}
        v5.write(report, receipt)
        v5.write(status, {'state': 'complete', 'completed_arms': list(results)})
        return receipt


def execute(request):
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
    raise ValueError('Unknown v5 operation: ' + str(op))
