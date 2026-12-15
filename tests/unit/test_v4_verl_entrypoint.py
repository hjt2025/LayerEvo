import sys

import pytest

from recipe.agent_benchmarks import v4_alfworld_pipeline as pipeline


@pytest.mark.parametrize('args,expected',[
    ([],['--smoke','--smoke-name','smoke_mixed','--auto-full']),
    (['--full'],['--full']),
])
def test_default_v4_entrypoint_executes_native_verl(monkeypatch,args,expected):
    captured=[]
    monkeypatch.setattr(sys,'argv',['v4_alfworld_pipeline',*args])
    monkeypatch.setattr(pipeline.os,'execv',lambda executable,arguments:captured.append((executable,arguments)))
    pipeline.main()
    assert captured==[(sys.executable,[sys.executable,'-u','-m',
                       'recipe.agent_benchmarks.v4_alfworld_verl',*expected])]
