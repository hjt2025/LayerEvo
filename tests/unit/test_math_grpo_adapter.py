import json

import pytest

from recipe.math_evolution.grpo_adapter import IntegerEnvironment, load_training_rows
from recipe.math_evolution.run_six_suite import decision_prompt


def test_reward_is_exact_integer_and_rejects_incomplete_output():
    messages=[{'role':'system','content':'Solve.'},{'role':'user','content':'Question'}]
    task={'task_id':'dapo:1','label':'42'}
    env=IntegerEnvironment(messages,task)
    env.observe_generation([3,9],8,9,'completed')
    env.step('FINAL ANSWER: 42')
    assert env.score()['reward']==1
    assert all('label' not in m and '42' not in m['content'] for m in env.conversation[:-1])
    for ids,reason in [([3,4],'completed'),([3,9],'aborted')]:
        env=IntegerEnvironment(messages,task)
        env.observe_generation(ids,2,9,reason)
        env.step('FINAL ANSWER: 42')
        assert env.score()['reward']==0
        assert env.score()['truncated']


@pytest.mark.parametrize('answer',['FINAL ANSWER: 41','No answer','FINAL ANSWER: 42.5'])
def test_wrong_or_unparseable_answers_receive_no_reward(answer):
    env=IntegerEnvironment([{'role':'user','content':'Question'}],{'task_id':'dapo:1','label':'42'})
    env.step(answer)
    assert env.score()['reward']==0


def test_rl_loader_rejects_holdout_labels_and_duplicate_training_ids(tmp_path):
    manifest={'evolution_ids':['dapo:1','dapo:2'],'acceptance_ids':['dapo:3'],
              'aime_ids':{'aime2024':['aime2024:1'],'aime2025':['aime2025:1']}}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    private=[{'task_id':f'dapo:{i}','question':f'Question {i}','label':'991'} for i in [1,2]]
    (tmp_path/'catalog.json').write_text(json.dumps(private))
    rows=[{'task_id':x['task_id'],'prompt':[{'role':'system','content':'Solve.'},
          {'role':'user','content':x['question']}]} for x in private]
    config={'train':str(tmp_path/'train.jsonl'),'suite_manifest':str(tmp_path/'manifest.json'),
            'environment_config':{'catalog_path':str(tmp_path/'catalog.json')}}
    def save():
        (tmp_path/'train.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    save()
    assert len(load_training_rows(config))==2
    rows[0]['label']='991';save()
    with pytest.raises(ValueError,match='labels'):load_training_rows(config)
    rows[0].pop('label');rows[0]['task_id']='dapo:3';save()
    with pytest.raises(ValueError,match='evolution split'):load_training_rows(config)
    rows[0]['task_id']='dapo:2';save()
    with pytest.raises(ValueError,match='evolution split'):load_training_rows(config)


def test_rl_routing_prompt_includes_grpo_and_all_256_analyses():
    class Tokenizer:
        def encode(self,text):return list(range(len(text)//3))
    rows=[{'task_id':f'dapo:{i}','outcome':'failed','failure_class':'arithmetic'} for i in range(256)]
    prompt=decision_prompt(rows,{'rules':[]},[],'Select SFT or GRPO',Tokenizer(),enable_rl=True)
    assert 'online GRPO' in prompt
    assert all(row['task_id'] in prompt for row in rows)
