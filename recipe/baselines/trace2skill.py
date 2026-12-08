"""Extract local lessons, then consolidate them through a four-way tree."""
import asyncio

from recipe.baselines.common import check_skill, json_text

ROUNDS = 3
FAN_IN = 4
MAX_TOKENS = 1500


async def propose(model, contract, views, incumbent, rejected, stage, epoch):
    success = next((view for view in views if view['passed']), None)

    def validate_rules(value):
        rules = value['rules']
        if not isinstance(rules, list) or not 1 <= len(rules) <= 3:
            raise ValueError('Return one to three reusable rules')
        if any(not isinstance(rule, str) or not rule.strip() or len(rule) > 500 for rule in rules):
            raise ValueError('Each rule must be one concise reusable instruction')

    async def extract(index, view):
        evidence = {'trajectory': view}
        if success and not view['passed']:
            evidence['successful_contrast'] = success
        prompt = ('Extract 1–3 transferable rules grounded in this trajectory. '
                  'Use passing traces to identify effective behavior. '
                  'For failures identify the earliest actionable deviation. '
                  'Return {"rules":["instruction"]}.\n' + json_text({'interface': contract, **evidence}))
        result = await model.json(prompt, stage / 'extract' / f'{index:04d}.json',
                                  validate_rules, max_tokens=512)
        return '\n'.join('- ' + rule for rule in result['rules'])

    layer = await asyncio.gather(*(extract(i, view) for i, view in enumerate(views, 1)))
    if incumbent:
        layer.insert(0, incumbent)

    def validate_skill(value):
        check_skill(value['skill'], MAX_TOKENS)

    async def merge(level, index, group):
        prompt = ('Merge the skill fragments into one concise Markdown skill. '
                  'Deduplicate, resolve conflicting rules using their applicability, '
                  'and retain transferable decision steps. Do not copy source task text, values, '
                  'or named entities. Limit the skill to 1500 tokens. Return {"skill":"..."}.\n'
                  + json_text({'interface': contract, 'fragments': group}))
        result = await model.json(prompt, stage / 'merge' / f'{level:02d}_{index:04d}.json',
                                  validate_skill, max_tokens=2048)
        return result['skill'].strip()

    level = 0
    while len(layer) > 1 or level == 0:
        layer = await asyncio.gather(*(merge(level, i, layer[start:start + FAN_IN])
                                      for i, start in enumerate(range(0, len(layer), FAN_IN))))
        level += 1
    return layer[0]
