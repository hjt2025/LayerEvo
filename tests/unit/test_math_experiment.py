from types import SimpleNamespace
import asyncio

import pytest

from recipe.math_evolution.run_experiment import canonical_question, select_training, sample_seed, summarize_samples
from recipe.math_evolution.run_experiment import AdjustableLimiter


def task(name, question):
    return SimpleNamespace(description=question, metadata={'task_id': name})


def test_training_excludes_aime_with_different_formatting():
    question = 'Find the number of positive integers n such that n squared plus 7 is divisible by 13.'
    wrapped = 'Solve the following math problem step by step.\\n\\n' + question + '\\n\\nRemember to put your answer on its own line.'
    assert canonical_question(wrapped) == canonical_question(question)
    selected, _ = select_training([
        task('dapo:overlap', wrapped),
        task('dapo:other', 'Find the remainder when two raised to the power one hundred is divided by seven.'),
    ], [task('aime2024:test', question)], 1, 6000)
    assert [t.metadata['task_id'] for t in selected] == ['dapo:other']


def test_selection_is_seeded_and_deduplicates_questions():
    tasks = [task('dapo:a', 'Compute the sum of the first twenty positive cubes.'),
             task('dapo:b', 'Compute the sum of the first twenty positive cubes.'),
             task('dapo:c', 'Compute the product of all prime numbers less than ten.')]
    first, _ = select_training(tasks, [], 2, 6000)
    second, _ = select_training(list(reversed(tasks)), [], 2, 6000)
    assert [t.metadata['task_id'] for t in first] == [t.metadata['task_id'] for t in second]
    assert len({canonical_question(t.description) for t in first}) == 2


def records(correct_counts):
    return [{'task_id':key,'sample_index':index,
        'evaluation':{'passed':index<count},'prediction':'42','exit_reason':'done',
        'input_tokens':10,'output_tokens':20}
        for key,count in correct_counts.items() for index in range(12)]


def test_average_at_12_and_pass_at_12_have_different_denominators():
    summary=summarize_samples(records({'a':7,'b':0}),['a','b'],12)
    assert summary['average_at_12']==7/24
    assert summary['pass_at_12']==1/2
    assert summary['correct']==7
    assert summary['total_samples']==24
    assert summary['solved_at_least_once']==1


def test_all_correct_and_all_wrong_samples():
    summary=summarize_samples(records({'a':12,'b':0}),['a','b'],12)
    assert summary['average_at_12']==0.5
    assert summary['pass_at_12']==0.5


def test_incomplete_or_duplicated_samples_cannot_be_scored():
    rows=records({'a':12})
    with pytest.raises(ValueError,match='distinct samples'):
        summarize_samples(rows[:-1],['a'],12)
    rows[-1]['sample_index']=0
    with pytest.raises(ValueError,match='distinct samples'):
        summarize_samples(rows,['a'],12)


def test_each_sample_has_a_distinct_reproducible_seed():
    seeds=[sample_seed(6000,'aime2024:00001',i) for i in range(12)]
    assert len(set(seeds))==12
    assert seeds==[sample_seed(6000,'aime2024:00001',i) for i in range(12)]
    assert all(0<=seed<2**31 for seed in seeds)


async def test_lower_limit_drains_active_requests_before_starting_queued_work():
    limiter=AdjustableLimiter(2)
    release=[asyncio.Event() for _ in range(3)]
    started=[]
    async def work(index):
        async with limiter:
            started.append(index)
            await release[index].wait()
    jobs=[asyncio.create_task(work(index)) for index in range(3)]
    await asyncio.sleep(0)
    assert started==[0,1]
    await limiter.set_limit(1)
    release[0].set()
    await asyncio.sleep(0)
    assert started==[0,1]
    release[1].set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert started==[0,1,2]
    release[2].set()
    await asyncio.gather(*jobs)


async def test_raising_limit_starts_queued_work_without_restart():
    limiter=AdjustableLimiter(1)
    release=asyncio.Event()
    started=[]
    async def work(index):
        async with limiter:
            started.append(index)
            await release.wait()
    jobs=[asyncio.create_task(work(index)) for index in range(2)]
    await asyncio.sleep(0)
    assert started==[0]
    await limiter.set_limit(2)
    await asyncio.sleep(0)
    assert started==[0,1]
    release.set()
    await asyncio.gather(*jobs)
