"""Unit tests for LayerEvo v5 (VERL V1 + vLLM + FlashAttention 2)."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from recipe.agent_benchmarks import v5, v5_l1, v5_phase
from recipe.verl import v5_agent_loop, v5_episode_loss, v5_prepare


def make_spec(benchmark='alfworld'):
    s = v5.specification(benchmark)
    s['splits'] = {'train': ['train'], 'val': ['val'], 'test': ['test']}
    return s


class MockV5Backend:
    def __init__(self, *, c0_l1=0.3, c0_l1l2=0.8, joint_delta=-0.1, rl_scores=(0.5, 0.3, 0.6)):
        self.calls = []
        self.c0_l1 = c0_l1
        self.c0_l1l2 = c0_l1l2
        self.joint_delta = joint_delta
        self.rl_scores = list(rl_scores)

    def execute(self, request):
        q = deepcopy(request)
        self.calls.append(q)
        op = q['operation']
        if op == 'preflight':
            return {
                'ready': True,
                'embedding_model': 'Qwen/Qwen3-Embedding-0.6B',
                'l2_timing': 'dynamic',
                'l2_min_semantic': 0.6,
                'static_fallback_allowed': False,
                'train_only_verified': True,
                'rl_context_alignment_verified': True,
                'rl_executor': 'verl_v1_vllm_fa2',
                'flash_attention_verified': True,
                'episode_equal_loss_verified': True,
                'zero_advantage_filtering_verified': True,
                'sampling_clean_verified': True,
                'l1_contract_guard_verified': True,
            }
        if op == 'cold_start':
            return {
                'skills': 'cold-skill',
                'skill_memory_path': 'cold-bank',
                'l1_training_task_ids': ['train'],
                'bank_task_ids': ['train'],
                'l2_timing': 'dynamic',
                'l2_min_semantic': 0.6,
                'embedding_model': 'Qwen/Qwen3-Embedding-0.6B',
                'skill_sha256': 'a' * 64,
                'bank_sha256': 'b' * 64,
                'index_sha256': 'c' * 64,
                'quality_l1': self.c0_l1,
                'quality_l1l2': self.c0_l1l2,
                'adapter': None,
            }
        if op == 'evolve':
            assert q['train_ids'] == ['train']
            state = deepcopy(q['parent_state'])
            state['skills'] += '/' + str(q['seed'])
            state['skill_sha256'] = v5.hashlib.sha256(state['skills'].encode()).hexdigest()
            state['quality_l1l2'] = max(0.0, min(1.0, state['quality_l1l2'] + self.joint_delta))
            state['quality_l1'] = max(0.0, min(1.0, state['quality_l1'] + self.joint_delta))
            return state
        if op == 'rl_epoch':
            assert q['train_ids'] == ['train']
            state = deepcopy(q['parent_state'])
            state['rl_training_task_ids'] = ['train']
            state['rl_executor'] = 'verl_v1_vllm_fa2'
            state['adapter'] = f'verl-adapter-{q["epoch"]}'
            state['quality_l1l2'] = self.rl_scores[q['epoch'] - 1]
            return state
        assert op == 'evaluate'
        assert q['ids'] == [q['split']]
        samples = q['samples']
        if q['split'] == 'val':
            assert samples == 8
        else:
            assert samples == 1
        use_l2 = q['use_l2']
        metric = q['state']['quality_l1l2'] if use_l2 else q['state']['quality_l1']
        return {
            'state': 'complete',
            'total': len(q['ids']) * samples,
            'passed': int(round(metric * len(q['ids']) * samples)),
            'errors': 0,
            'accuracy': metric,
        }


@pytest.mark.parametrize('benchmark', v5.COUNTS)
def test_v5_spec_all_six_benchmarks(benchmark):
    s = v5.specification(benchmark)
    assert s['max_context_tokens'] == 49152
    assert s['rl']['rollout_format'] == 'whole_trajectory'
    assert s['l2']['injection'] == ('initial' if benchmark in v5.SINGLE_TURN else 'append_to_feedback')
    assert s['version'] == 'v5'
    assert [len(s['splits'][k]) for k in ('train', 'val', 'test')] == v5.COUNTS[benchmark]
    assert s['val_samples'] == 8
    assert s['validation_aggregation'] == 'avg@8'
    assert s['sampling'] == {
        'temperature': 1.0,
        'top_p': 1.0,
        'presence_penalty': 0.0,
        'top_k': None,
        'enable_thinking': False,
    }
    assert s['l2']['min_semantic'] == 0.6
    assert s['l2']['static_fallback_allowed'] is False
    assert s['rl']['executor'] == 'verl_v1_vllm_fa2'
    assert s['rl']['hf_peft_forbidden'] is True
    assert s['rl']['attention_backend'] == 'flash_attention_2'
    assert s['rl']['loss_aggregation'] == 'episode_equal'
    assert s['rl']['filter_zero_advantage_groups'] is True
    assert s['l1']['repair_outline_coverage'] is True
    assert s['l1']['contract_validation'] is True
    assert s['l1']['generalization_policy'] is True
    assert 4000 <= s['l1']['max_skill_characters'] <= 8000
    assert s['l1']['max_single_skill_characters'] <= 1500


def test_sampling_hygiene_strips_presence_penalty_and_top_k():
    dirty = {
        'messages': [{'role': 'user', 'content': 'hi'}],
        'temperature': 1.0,
        'top_p': 0.9,
        'presence_penalty': 2.0,
        'extra_body': {'top_k': 40, 'chat_template_kwargs': {'enable_thinking': True}},
    }
    clean = v5_phase.sanitize_sampling_payload(dirty)
    assert clean['temperature'] == 1.0
    assert clean['top_p'] == 1.0
    assert clean['presence_penalty'] == 0.0
    assert 'top_k' not in clean['extra_body']
    assert clean['extra_body']['chat_template_kwargs']['enable_thinking'] is False

    verl_clean = v5_agent_loop.clean_v5_sampling_params(
        {'temperature': 1.0, 'top_k': 40, 'presence_penalty': 2.0},
        {'top_k': 40, 'presence_penalty': 2.0},
    )
    assert verl_clean['presence_penalty'] == 0.0
    assert verl_clean['top_k'] == -1
    assert verl_clean['temperature'] == 1.0
    assert verl_clean['top_p'] == 1.0


def test_final_selection_priority_and_no_skill_forbidden():
    st = {'skills': 'valid rule'}
    # Exact tie across RL, L1+L2, L1 -> RL wins.
    nodes = [
        {'id': 'cold-l1', 'tier': 'L1', 'round': 0, 'val_score': 0.70, 'state': st},
        {'id': 'joint-d1', 'tier': 'L1+L2', 'round': 1, 'val_score': 0.70, 'state': st},
        {'id': 'rl2', 'tier': 'RL', 'round': 2, 'val_score': 0.70, 'state': st},
    ]
    assert v5.choose_final(nodes)['id'] == 'rl2'

    # Exact tie between L1+L2 and L1 -> L1+L2 wins.
    assert v5.choose_final(nodes[:2])['id'] == 'joint-d1'

    # Strictly higher L1+L2 beats lower RL.
    nodes_l1l2_higher = [
        {'id': 'cold-l1', 'tier': 'L1', 'round': 0, 'val_score': 0.50, 'state': st},
        {'id': 'cold', 'tier': 'L1+L2', 'round': 0, 'val_score': 0.80, 'state': st},
        {'id': 'rl1', 'tier': 'RL', 'round': 1, 'val_score': 0.75, 'state': st},
    ]
    assert v5.choose_final(nodes_l1l2_higher)['id'] == 'cold'

    # Strictly higher L1 beats lower L1+L2 and RL.
    nodes_l1_higher = [
        {'id': 'cold-l1', 'tier': 'L1', 'round': 0, 'val_score': 0.85, 'state': st},
        {'id': 'cold', 'tier': 'L1+L2', 'round': 0, 'val_score': 0.80, 'state': st},
        {'id': 'rl1', 'tier': 'RL', 'round': 1, 'val_score': 0.75, 'state': st},
    ]
    assert v5.choose_final(nodes_l1_higher)['id'] == 'cold-l1'

    # no_skill tier or empty skills is forbidden.
    with pytest.raises(ValueError, match='forbidden'):
        v5.choose_final([{'id': 'raw', 'tier': 'no_skill', 'round': 0, 'val_score': 0.99, 'state': st}])
    with pytest.raises(ValueError, match='no_skill is forbidden'):
        v5.choose_final([{'id': 'bad', 'tier': 'L1', 'round': 0, 'val_score': 0.99, 'state': {'skills': '  '}}])


def test_v5_run_avg8_includes_c0_and_selects_across_all_tiers(tmp_path):
    # Case 1: C0 L1+L2 (0.80) beats J1..J3 (0.70..0.50) and beats RL (0.50, 0.30, 0.60).
    backend = MockV5Backend(c0_l1=0.4, c0_l1l2=0.8, joint_delta=-0.1, rl_scores=(0.5, 0.3, 0.6))
    res = v5.run(tmp_path / 'case1', make_spec(), backend)
    assert res['val_samples'] == 8
    assert res['selected_l1_l2']['id'] == 'cold'
    assert res['selected_final']['id'] == 'cold'
    assert res['selected_final']['tier'] == 'L1+L2'
    assert res['test_used_for_selection'] is False
    val_calls = [q for q in backend.calls if q['operation'] == 'evaluate' and q['split'] == 'val']
    assert all(q['samples'] == 8 for q in val_calls)

    # Case 2: RL ties C0 (0.80) -> RL wins via tie priority RL > L1+L2 > L1.
    backend2 = MockV5Backend(c0_l1=0.8, c0_l1l2=0.8, joint_delta=-0.1, rl_scores=(0.7, 0.8, 0.6))
    res2 = v5.run(tmp_path / 'case2', make_spec(), backend2)
    assert res2['selected_final']['id'] == 'rl2'
    assert res2['selected_final']['tier'] == 'RL'

    # Case 3: Pure L1 (0.90) beats everything else -> L1 wins and final test runs with use_l2=False.
    backend3 = MockV5Backend(c0_l1=0.9, c0_l1l2=0.6, joint_delta=-0.05, rl_scores=(0.5, 0.7, 0.65))
    res3 = v5.run(tmp_path / 'case3', make_spec(), backend3)
    assert res3['selected_final']['id'] == 'cold-l1'
    assert res3['selected_final']['tier'] == 'L1'
    final_test_calls = [q for q in backend3.calls if q['operation'] == 'evaluate' and q['split'] == 'test']
    assert final_test_calls[-1]['use_l2'] is False


def test_episode_equal_weights_and_zero_advantage_group_filtering():
    # Group g1 (active): ep0 passed (reward=1.0, 2 segments: 4 + 6 = 10 tokens),
    #                    ep1 failed (reward=0.0, 4 segments: 25 * 4 = 100 tokens).
    # Group g2 (all fail): ep0 & ep1 reward=0.0 -> must be filtered (0 mask, 0 weight, 0 grad).
    # Group g3 (all pass): ep0 & ep1 reward=1.0 -> must be filtered (0 mask, 0 weight, 0 grad).
    keys = [
        'g1_0_0', 'g1_0_1',
        'g1_1_0', 'g1_1_1', 'g1_1_2', 'g1_1_3',
        'g2_0_0', 'g2_1_0',
        'g3_0_0', 'g3_1_0',
    ]
    lengths = [4, 6, 25, 25, 25, 25, 12, 18, 8, 8]
    masks = [torch.ones(l, dtype=torch.long) for l in lengths]
    rewards = [
        torch.tensor([1.0]), torch.tensor([1.0]),
        torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]),
        torch.tensor([0.0]), torch.tensor([0.0]),
        torch.tensor([1.0]), torch.tensor([1.0]),
    ]

    fmasks, weights, stats = v5_episode_loss.compute_episode_token_weights(keys, masks, rewards)
    assert stats['active_groups'] == 1
    assert stats['filtered_zero_advantage_groups'] == 2
    assert stats['active_episodes'] == 2
    assert stats['filtered_zero_advantage_episodes'] == 4
    assert stats['active_action_tokens'] == 110
    assert stats['filtered_action_tokens'] == 46

    # Equal total episode weight: ep0 (10 tokens) == ep1 (100 tokens) == 0.5!
    w_ep0 = weights[0].sum().item() + weights[1].sum().item()
    w_ep1 = sum(weights[i].sum().item() for i in range(2, 6))
    assert pytest.approx(w_ep0, abs=1e-6) == 0.5
    assert pytest.approx(w_ep1, abs=1e-6) == 0.5
    # Zero-advantage groups receive exact 0 mask and 0 weight.
    for idx in range(6, 10):
        assert fmasks[idx].sum().item() == 0
        assert weights[idx].sum().item() == 0.0

    # Verify BOTH PG loss and KL loss give exact zero gradient on filtered groups!
    max_len = max(lengths)
    log_probs = torch.randn(len(keys), max_len, requires_grad=True)
    old_lp = log_probs.detach().clone()
    ref_lp = torch.zeros_like(log_probs)
    adv = torch.tensor([[1.0], [1.0], [-1.0], [-1.0], [-1.0], [-1.0], [0.0], [0.0], [0.0], [0.0]]).expand(-1, max_len)
    pad_mask = torch.nn.utils.rnn.pad_sequence(fmasks, batch_first=True)
    pad_w = torch.nn.utils.rnn.pad_sequence(weights, batch_first=True)
    ratio = torch.exp(log_probs - old_lp)
    pg_losses = -adv * ratio
    kld = torch.exp(ref_lp - log_probs) - (ref_lp - log_probs) - 1.0

    total_loss, pg_loss, kl_loss, _ = v5_episode_loss.episode_equal_ppo_loss(
        pg_losses, pad_mask, pad_w, dp_size=1, kld=kld, kl_loss_coef=0.02
    )
    # PG loss: -1.0 * 0.5 + (+1.0) * 0.5 == 0.0 (exact balance despite 10x length difference!)
    assert pytest.approx(pg_loss.item(), abs=1e-6) == 0.0
    total_loss.backward()
    # Filtered groups (rows 6..9) must have EXACT zero gradient (no KL pullback!).
    assert log_probs.grad[6:].abs().sum().item() == 0.0
    # Active short episode vs long episode have equal total PG gradient magnitude (both 0.5).
    assert log_probs.grad[:2].abs().sum().item() > 0.0
    assert log_probs.grad[2:6].abs().sum().item() > 0.0


def test_all_zero_advantage_batch_detected():
    keys = ['g1_0_0', 'g1_1_0', 'g2_0_0', 'g2_1_0']
    masks = [torch.ones(5), torch.ones(7), torch.ones(6), torch.ones(4)]
    rewards = [0.0, 0.0, 1.0, 1.0]
    _, weights, stats = v5_episode_loss.compute_episode_token_weights(keys, masks, rewards)
    assert stats['active_groups'] == 0
    assert stats['active_episodes'] == 0
    assert all(w.sum().item() == 0.0 for w in weights)


def test_spreadsheet_prompt_and_whole_trajectory_context_budget(tmp_path):
    bench = v5_phase.native('spreadsheetbench').BENCH
    dataset_file = bench / 'data/spreadsheetbench_verified_400/dataset.json'
    if dataset_file.is_file():
        item = json.loads(dataset_file.read_text())[0]
    else:
        bench = tmp_path / 'SpreadsheetBench'
        (bench / 'inference').mkdir(parents=True)
        (bench / 'inference/prompt_format.py').write_text(
            'PROMPT_NO_DF_RCT_FORMAT = """### instruction_type\n{instruction_type}\n'
            'Spreadsheet information acquisition\nQuestion solution generation\n'
            '### spreadsheet_path\n{spreadsheet_path}\n'
            '### output_path\n{output_path}\n{instruction}\n"""\n'
        )
        wb_dir = bench / 'data/spreadsheetbench_verified_400/spreadsheet/demo'
        wb_dir.mkdir(parents=True)
        (wb_dir / '1_demo_init.xlsx').write_bytes(b'PK')
        item = {
            'id': 'demo',
            'instruction': 'Sum column A',
            'instruction_type': 'Cell-Level Manipulation',
            'spreadsheet_path': 'spreadsheet/demo',
            'answer_position': 'Sheet1!B1',
        }
    prompt = v5_phase.spreadsheet_prompt_for_item(item, 'unit-test', bench, skills='Concise rule.')
    assert '### instruction_type' in prompt
    assert item['instruction_type'] in prompt
    assert 'Spreadsheet information acquisition' in prompt
    assert 'Question solution generation' in prompt
    assert '### Frozen execution strategy for this experiment' in prompt
    assert 'Skills must be reusable across workbooks' not in prompt  # no reflection meta-protocol leak

    messages = [
        {'role': 'user', 'content': 'A' * 10000},
        {'role': 'assistant', 'content': 'B' * 20000},
        {'role': 'user', 'content': 'C' * 10000},
        {'role': 'assistant', 'content': 'D' * 5000},
        {'role': 'user', 'content': 'E' * 5000},
    ]

    def token_counter(rows):
        return sum(len(row['content']) for row in rows)

    original = deepcopy(messages)
    assert v5_phase.spreadsheet_completion_budget(messages, token_counter) == 0
    assert messages == original
    messages[-1]['content'] = 'E' * 1000
    assert v5_phase.spreadsheet_completion_budget(messages, token_counter) == 2640


@pytest.mark.parametrize('benchmark', v5.COUNTS)
def test_v5_l1_guards_enabled_on_all_six_benchmarks(benchmark):
    model = v5_l1.reflector(benchmark, 'http://127.0.0.1:18092/v1')
    assert isinstance(model, v5_l1.V5StructuredReflector)
    assert model.repair_outline_coverage is True
    assert model.skill_uses_failure_lessons is False
    assert isinstance(model.l1_environment_contract, dict)
    assert model.generalization_contract == model.l1_environment_contract
    assert model.max_skill_characters == 6000
    assert model.max_single_skill_characters == 1200
    assert model.max_skill_actions == 1


def test_v5_l1_contract_and_size_enforcement():
    alf_contract = v5_l1._contract_for('alfworld')
    office_contract = v5_l1._contract_for('officeqa')
    math_contract = v5_l1._contract_for('livemathematicianbench')

    # Rejects hallucinated ALFWorld function calls like verify_temperature(sensor).
    with pytest.raises(ValueError, match='Hallucinated'):
        v5_l1.validate_contract_strict(
            {'steps': ['go to fridge 1', 'verify_temperature(sensor)'], 'completion': 'placed'},
            alf_contract, is_success=True, benchmark='alfworld',
        )

    # Rejects unavailable tools in single-turn math.
    with pytest.raises(ValueError, match='unavailable tool'):
        v5_l1.validate_contract_strict(
            {'steps': ['use python to factor the polynomial'], 'completion': 'return answer'},
            math_contract, is_success=True, benchmark='livemathematicianbench',
        )

    # Rejects invented tool and leaked UID/filename in OfficeQA.
    with pytest.raises(ValueError, match='Hallucinated'):
        v5_l1.validate_contract_strict(
            {'steps': ['read_instrument(path)'], 'completion': 'return answer'},
            office_contract, is_success=True, benchmark='officeqa',
        )
    with pytest.raises(ValueError, match='leaked'):
        v5_l1.validate_contract_strict(
            {'steps': ['read treasury_bulletin_1988_09.txt for UID0046'], 'completion': 'done'},
            office_contract, is_success=True, benchmark='officeqa',
        )

    # Rejects oversized single skill (>1200 chars).
    oversized = {
        'category': 'general',
        'title': 'Too long',
        'applicability': 'when needed',
        'steps': ['step ' + 'x' * 260] * 5,
        'completion': 'done',
        'recovery': 'none',
    }
    with pytest.raises(ValueError, match='1200'):
        v5_l1.validate_skill_entry(oversized, alf_contract, benchmark='alfworld')

    # Accepts clean, concise, contract-valid skill.
    good = {
        'category': 'general',
        'title': 'Check container before taking',
        'applicability': 'when target object is inside a closed receptacle',
        'steps': ['go to <receptacle>', 'open <receptacle>', 'take <object> from <receptacle>'],
        'completion': 'object is in inventory',
        'recovery': 'check next receptacle if absent',
    }
    v5_l1.validate_skill_entry(good, alf_contract, benchmark='alfworld')


@pytest.mark.parametrize(('benchmark', 'rounds'), [('docvqa', 1), ('searchqa', 1), ('officeqa', 40)])
def test_v5_prepare_generates_verl_vllm_fa2_without_hf_peft(tmp_path, benchmark, rounds):
    import yaml

    cat = {
        't1': {
            'task_id': 't1',
            'prompt': [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'q1'}],
            'answers': ['42'],
        }
    }
    if benchmark == 'docvqa':
        from PIL import Image

        image_path = tmp_path / 'page.png'
        Image.new('RGB', (32, 32)).save(image_path)
        cat['t1']['image_path'] = str(image_path)
        cat['t1']['prompt'][-1]['content'] = [{'type': 'image'}, {'type': 'text', 'text': 'q1'}]
    (tmp_path / 'catalog.json').write_text(json.dumps(cat))
    (tmp_path / 'train.jsonl').write_text(
        json.dumps({'task_id': 't1', 'prompt': cat['t1']['prompt']}) + '\n'
    )
    cfg = {
        'adapter_module': 'recipe.verl.v5_adapter',
        'base_model': '/home/tsinghua/LayerEvo/.models/Qwen3.5-4B',
        'train': str(tmp_path / 'train.jsonl'),
        'training_task_ids': ['t1'],
        'test_task_ids': ['t2'],
        'environment_config': {
            'benchmark': benchmark,
            'catalog_path': str(tmp_path / 'catalog.json'),
            'l2_min_semantic': 0.6,
        },
        'single_node': True,
        'world_size': 8,
        'train_batch_size': 1,
        'max_context': 49152,
        'max_action_tokens': 4096,
        'max_rounds': rounds,
        'total_epochs': 3,
    }
    cfg_path = tmp_path / 'config.json'
    cfg_path.write_text(json.dumps(cfg))

    out = tmp_path / 'job'
    receipt = v5_prepare.prepare_v5(cfg_path, out)
    assert receipt['executor'] == 'verl_v1_vllm_fa2'
    assert receipt['rollout_format'] == 'whole_trajectory'
    assert receipt['hf_peft_forbidden'] is True
    assert receipt['attention_backend'] == 'flash_attention_2'
    assert receipt['flash_attention_after_step'] == 0
    assert receipt['loss_aggregation'] == 'episode_equal'
    assert receipt['filter_zero_advantage_groups'] is True
    assert receipt['l2_min_semantic'] == 0.6
    assert receipt['sampling'] == {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'presence_penalty': 0.0}

    fa2 = json.loads((out / 'flash_attention_tuning.json').read_text())
    assert fa2['after_optimizer_step'] == 0
    assert fa2['backend'] == 'flash_attention_2'

    train_yaml = yaml.safe_load((out / 'train.yaml').read_text())
    assert train_yaml['trainer']['use_v1'] is True
    assert train_yaml['data']['max_response_length'] == (49152 if rounds > 1 else 4096)
    assert train_yaml['data']['max_prompt_length'] == 49152 - 512 - 1
    assert train_yaml['actor_rollout_ref']['rollout']['name'] == 'vllm'
    assert train_yaml['actor_rollout_ref']['rollout']['top_k'] == -1
    assert train_yaml['data']['apply_chat_template_kwargs']['enable_thinking'] is False
    rt_env = train_yaml['ray_kwargs']['ray_init']['runtime_env']
    assert rt_env['worker_process_setup_hook'] == 'recipe.verl.v5_episode_loss.install'
    assert rt_env['env_vars']['LAYEREVO_V5_EPISODE_EQUAL_LOSS'] == '1'
    assert rt_env['env_vars']['LAYEREVO_V5_FILTER_ZERO_ADV'] == '1'
    assert rt_env['env_vars']['LAYEREVO_WHOLE_TRAJECTORY'] == '1'
    assert 'LAYEREVO_SEGMENTED_ROLLOUT' not in rt_env['env_vars']
    if benchmark == 'docvqa':
        from pyarrow import parquet

        row, = parquet.read_table(out / 'train.parquet').to_pylist()
        assert row['prompt'][-1]['content'] == '<image>\nq1'
        assert row['images'][0]['bytes'] == image_path.read_bytes()

    cfg_path.write_text(json.dumps({**cfg, 'segmented_action_training': True}))
    with pytest.raises(ValueError, match='fresh whole-trajectory output'):
        v5_prepare.prepare_v5(cfg_path, out)


@pytest.mark.asyncio
async def test_v5_l1_reflect_actually_invokes_validate_against_contract(tmp_path, monkeypatch):
    """End-to-end check that v5_l1.reflect calls validate_against_contract and rejects hallucinated calls."""
    from recipe.agent_benchmarks import isolated_l1

    monkeypatch.setattr(
        isolated_l1,
        'tokenizer',
        lambda: SimpleNamespace(encode=lambda text, **kw: str(text).split()),
    )

    phase_dir = tmp_path / 'train'
    phase_dir.mkdir()
    # Write 8 synthetic ALFWorld samples (1 passed, 7 failed).
    for s in range(1, 9):
        row = {
            'task_id': 'alfworld:train:pick_and_place_simple:001',
            'sample': s,
            'passed': (s == 1),
            'initial_observation': 'You are in the middle of a room. Your task is to: put mug in cabinet.',
            'steps': [
                {
                    'action': 'go to countertop 1',
                    'observation': 'On the countertop 1, you see a mug 1.',
                    'environment_action': True,
                    'format_error': False,
                },
                {
                    'action': 'take mug 1 from countertop 1',
                    'observation': 'You pick up the mug 1.',
                    'environment_action': True,
                    'format_error': False,
                },
            ],
        }
        (phase_dir / f'sample{s:02d}.json').write_text(json.dumps([row]))

    model = v5_l1.reflector('alfworld', 'http://127.0.0.1:18092/v1')
    model.max_evolution_attempts = 2
    model.reflection_concurrency = 2

    # First call returns hallucinated verify_temperature(sensor), second call returns clean valid steps.
    calls = {'success': 0, 'other': 0}

    def fake_ask_json(prompt):
        if 'Summarize a reusable workflow' in prompt:
            calls['success'] += 1
            if calls['success'] == 1:
                payload = {
                    'applicability': 'when locating and moving an object',
                    'steps': ['go to <surface>', 'verify_temperature(sensor)', 'take <object> from <surface>'],
                    'completion': 'object is picked up',
                }
            else:
                payload = {
                    'applicability': 'when locating and moving an object',
                    'steps': ['go to <surface>', 'take <object> from <surface>'],
                    'completion': 'object is picked up',
                }
        else:
            calls['other'] += 1
            payload = {'observed_problems': ['checked empty container'], 'unverified_suggestions': []}
        return payload, json.dumps(payload), SimpleNamespace(usage=None)

    model._ask_json_once = fake_ask_json
    out_dir = tmp_path / 'analyses'
    results = await v5_l1.reflect(model, phase_dir, ['alfworld:train:pick_and_place_simple:001'], out_dir)
    # Must have rejected attempt 1 (verify_temperature) and succeeded on attempt 2!
    assert calls['success'] == 2
    assert results[0]['successful_procedure']['steps'] == ['go to <surface>', 'take <object> from <surface>']
    audit = json.loads((out_dir / 'v5_contract_audit.json').read_text())
    assert audit['contract_validation_called'] is True
    assert audit['repair_outline_coverage'] is True


def test_v5_protocol_manifest_matches_taskbook_and_splits():
    import hashlib
    repo = Path(__file__).resolve().parents[2]
    manifest = json.loads((repo / 'configs/v5/protocol_v5.json').read_text())
    taskbook_path = repo / manifest['taskbook']
    assert taskbook_path.is_file()
    assert hashlib.sha256(taskbook_path.read_bytes()).hexdigest() == manifest['taskbook_sha256']
    for name, info in manifest['benchmarks'].items():
        split_path = repo / info['split_file']
        assert split_path.is_file(), name
        assert hashlib.sha256(split_path.read_bytes()).hexdigest() == info['split_sha256']


@pytest.mark.asyncio
@pytest.mark.parametrize('structured_feedback', [False, True])
async def test_v5_loop_keeps_all_actions_in_one_masked_trajectory(tmp_path, monkeypatch, structured_feedback):
    from recipe.agent_benchmarks import case_retrieval

    class Tokenizer:
        eos_token_id = 3

        def apply_chat_template(self, messages, *, tokenize, **kwargs):
            rendered = ''.join(f"{row['role']}:{row['content']}\x03" for row in messages) + 'assistant:'
            return list(map(ord, rendered)) if tokenize else rendered

        def decode(self, ids, **kwargs):
            return ''.join(chr(value) for value in ids if value != self.eos_token_id)

        def encode(self, text, **kwargs):
            return list(map(ord, text))

    class Environment:
        task_id = 'train'
        append_dynamic_cases = True
        dynamic_case_state = {'_case_memory_index': 'index', '_case_memory_index_sha256': 'digest'}
        tools = [{'type': 'function'}] if structured_feedback else None
        closed = False

        def __init__(self, messages):
            self.conversation = list(messages)

        def step(self, text):
            self.conversation.append({'role': 'assistant', 'content': text})
            feedback = {'role': 'tool' if structured_feedback else 'user', 'content': 'feedback-' + text}
            self.conversation.append(feedback)
            return {'done': text == 'c', 'observation': [feedback] if structured_feedback else feedback['content']}

        def score(self):
            return {'reward': 1.0}

        def close(self):
            self.closed = True

    def retrieve(index, task, messages, audit, digest):
        turn = sum(row['role'] == 'assistant' for row in messages)
        case = 'first' if turn < 2 else 'new'
        return {'case_ids': [case], 'context': f'/{case}-case/', 'audit_path': str(audit)}

    prompts = []
    async def generate(*, prompt_ids, sampling_params, **kwargs):
        prompts.append(list(prompt_ids))
        assert sampling_params['logprobs'] is True
        return SimpleNamespace(token_ids=[ord('a') + len(prompts) - 1, 3],
                               log_probs=[-0.3, -0.4], extra_fields={'global_steps': 7})

    monkeypatch.setattr(case_retrieval, 'retrieve_turn', retrieve)
    monkeypatch.setattr(v5_agent_loop, 'AgentLoopOutput', SimpleNamespace)
    raw = [{'role': 'user', 'content': 'task'}]
    env = Environment(raw)
    loop = object.__new__(v5_agent_loop.LayerEvoV5AgentLoop)
    loop.environment_config = {
        'rollout_output': tmp_path, 'max_context': 49152, 'max_action_tokens': 4096,
        'context_reserve_tokens': 512, 'max_rounds': 3,
    }
    loop.rollout_config = SimpleNamespace(prompt_length=48639, response_length=49152)
    loop.server_manager = SimpleNamespace(generate=generate)
    loop.adapter = SimpleNamespace(create_environment=lambda *_: env)
    loop.tokenizer = Tokenizer()

    output = await loop.run({}, raw_prompt=raw, extra_info={'task_id': 'train'})
    assert env.closed and output.reward_score == 1.0
    assert len(prompts) == 3
    full_sequence = output.prompt_ids + output.response_ids
    assert all(prompt == full_sequence[:len(prompt)] for prompt in prompts)
    assert [tid for tid, active in zip(output.response_ids, output.response_mask, strict=True) if active] == [
        ord('a'), 3, ord('b'), 3, ord('c'), 3
    ]
    assert all(logprob == 0 for logprob, active in zip(output.response_logprobs, output.response_mask, strict=True)
               if not active)
    assert output.extra_fields['episode_generated_tokens'] == 6
    assert 'feedback-b/new-case/' in loop.tokenizer.decode(prompts[2])
    assert loop.tokenizer.decode(prompts[2]).count('/first-case/') == 1
    record, = tmp_path.glob('*.json')
    assert [r['appended'] for r in json.loads(record.read_text())['retrievals']] == [True, False, True]
