from layerevo.evolution.skill_generalization import compare_replay, select_anchors
from recipe.agent_benchmarks.run_suite import read, write


def make_gate(phase_runner, tag, maximum=16, samples=2):
    async def gate(epoch, parent, candidate, train_ids):
        root = epoch/'training_replay'
        rows = []
        for index in range(1, 9):
            rows.extend(read(epoch/'train'/f'sample{index:02d}.json'))
        anchors = select_anchors(rows, train_ids, maximum)
        pin = {'anchors': anchors, 'samples': samples, 'maximum': maximum,
               'source': str((epoch/'train').resolve())}
        if (root/'selection.json').exists() and read(root/'selection.json') != pin:
            raise ValueError('Cannot change replay anchors on resume')
        write(root/'selection.json', pin)
        results = []
        for name, state in [('parent', parent), ('candidate', candidate)]:
            output = root/name
            summary = await phase_runner(output, list(anchors), state, samples,
                f'{tag}-{epoch.name}-replay-{name}')
            if (summary.get('state') != 'complete' or summary.get('errors')
                    or summary.get('total') != len(anchors)*samples):
                raise ValueError('Replay requires complete environment evaluations')
            results.append([row for index in range(1, samples+1)
                            for row in read(output/f'sample{index:02d}.json')])
        result = compare_replay(anchors, *results, samples=samples)
        write(root/'result.json', result)
        return result
    return gate
