import json
from pathlib import Path

import pytest

from recipe.agent_benchmarks import skillopt_rl_adapter as adapter
from recipe.agent_benchmarks.run_suite import write


def test_office_reward_and_tool_feedback_are_separate(tmp_path):
    prompt=[{'role':'system','content':'protocol'},{'role':'user','content':'question'}]
    catalog=tmp_path/'catalog.json'
    doc=tmp_path/'document.txt';doc.write_text('value 42\n')
    write(catalog,{'train-task':{'prompt':prompt,'answer':'42','source_files':[doc.name]}})
    config={'catalog_path':str(catalog),'task_id':'train-task','docs_dir':str(tmp_path)}
    env=adapter.OfficeEnvironment(prompt,config)
    result=env.step('<tool_call>'+json.dumps({'name':'read','arguments':{'path':str(doc)}})+'</tool_call>')
    assert not result['done']
    assert result['observation'][0]['role']=='tool'
    assert 'value 42' in result['observation'][0]['content']
    assert env.step('<answer>42</answer>')['done']
    assert env.score()['reward']==1
    env.mark_truncated('context_limit')
    assert env.score()['reward']==0


def test_rl_loader_rejects_heldout_catalog(tmp_path):
    prompt=[{'role':'user','content':'public question'}]
    catalog=tmp_path/'catalog.json';write(catalog,{'a':{'prompt':prompt}})
    train=tmp_path/'train.jsonl';train.write_text(json.dumps({'task_id':'a','prompt':prompt})+'\n')
    config={'train':str(train),'training_task_ids':['a'],'test_task_ids':['test'],
            'environment_config':{'catalog_path':str(catalog)}}
    assert len(adapter.load_training_rows(config))==1
    config['test_task_ids']=['a']
    with pytest.raises(ValueError,match='held-out'):
        adapter.load_training_rows(config)
