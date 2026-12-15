"""Full 39/18/134 ALFWorld v4 search, using the verified probe's search engine."""
from pathlib import Path

from recipe.agent_benchmarks import v3, v4, v4_alfworld_probe as probe
from recipe.agent_benchmarks.run_suite import read


def prepare(root):
    spec=v4.specification('alfworld')
    ids=spec['splits']['train']
    descriptor=read(probe.SOURCE/'input.json')
    if descriptor['policy']!=v3.INITIAL or descriptor['samples']!=8:
        raise ValueError('Full v4 cold reuse requires the empty no-skill/no-L2 policy')
    source_summary=read(probe.SOURCE/'summary.json')
    if source_summary.get('state')!='complete' or source_summary.get('errors'):
        raise ValueError('Incomplete raw cold source')
    spec.update(scope='full ALFWorld v4 L1/L2 search; test and RL handled by pipeline',
                official_result=False,cold_source=str(probe.SOURCE),
                source_sha256={str(p.relative_to(probe.REPO)):probe.digest(p) for p in
                  [Path(__file__),Path(probe.__file__),Path(v4.__file__),Path(v3.__file__),Path(v3.isolated_l1.__file__)]})
    v3.freeze(root/'specification.json',spec)
    v3.freeze(root/'splits.json',spec['splits'])
    v3.freeze(root/'empty_seed.json',[])
    target=root/'cold/epoch01/train'
    passed=0
    for sample in range(1,9):
        rows=[row for row in read(probe.SOURCE/f'sample{sample:02d}.json') if row['task_id'] in set(ids)]
        if len(rows)!=39 or {r['task_id'] for r in rows}!=set(ids) or any(r['sample']!=sample for r in rows):
            raise ValueError('Full train-only cold trajectories incomplete')
        v3.freeze(target/f'sample{sample:02d}.json',rows)
        passed+=sum(bool(r['passed']) for r in rows)
    v3.freeze(target/'input.json',{**descriptor,'ids':ids,'label':'v4-full-cold-train-only-filtered-raw'})
    v3.freeze(target/'summary.json',{'state':'complete','total':312,'passed':passed,'errors':0,
              'raw_trajectory_reuse_only':True})
    v3.freeze(root/'cold/raw_reuse.json',{'source':str(probe.SOURCE),'allowed_train_ids':ids,
              'validation_used':False,'fresh_reflection_and_skill_required':True,
              'source_sha256':{p.name:probe.digest(p) for p in [probe.SOURCE/'input.json',*sorted(probe.SOURCE.glob('sample*.json'))]}})
    return spec
