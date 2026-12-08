"""Maintain persistent evidence cards and propose a gated runtime skill."""
from recipe.agent_benchmarks.run_suite import write
from recipe.baselines.common import check_skill, json_text, representatives

ROUNDS = 6
MAX_CARDS = 30
CARD_CHARS = 480
MAX_SKILL_TOKENS = 2000
MAX_SKILL_LINES = 130
CARD_UPDATE_SCHEMA = {
    'type': 'object',
    'properties': {
        'upsert': {
            'type': 'array',
            'maxItems': MAX_CARDS,
            'items': {
                'type': 'object',
                'properties': {
                    'id': {'type': 'string', 'minLength': 1, 'maxLength': 60},
                    'text': {'type': 'string', 'minLength': 1, 'maxLength': CARD_CHARS},
                    'merge': {'type': 'array', 'items': {'type': 'string'}},
                },
                'required': ['id', 'text', 'merge'],
                'additionalProperties': False,
            },
        },
    },
    'required': ['upsert'],
    'additionalProperties': False,
}


def update_cards(previous, payload):
    operations = payload['upsert']
    if not isinstance(operations, list) or len(operations) > MAX_CARDS:
        raise ValueError('Return a list of card updates')
    cards = dict(previous)
    seen = set()
    for op in operations:
        name, text, merged = op['id'], op['text'], op['merge']
        if (not isinstance(name, str) or not name or len(name) > 60 or name in seen
                or not isinstance(text, str) or not text.strip() or len(text) > CARD_CHARS):
            raise ValueError('Each card needs a unique short ID and at most 480 characters of knowledge')
        if not isinstance(merged, list) or any(not isinstance(key, str) or key not in previous
                or key not in cards or key == name for key in merged) or len(merged) != len(set(merged)):
            raise ValueError('List each absorbed existing card once in merge')
        if any(key in seen for key in merged):
            raise ValueError('Do not absorb a card already updated by this response')
        for key in merged:
            del cards[key]
        seen.update([name, *merged])
        cards[name] = text
    if not cards or len(cards) > MAX_CARDS:
        raise ValueError('Keep one to 30 cards by merging overlapping existing knowledge')
    return cards


async def propose(model, contract, views, incumbent, wiki, stage):
    sampled = representatives(views, 8)
    prompt = (
        'Consolidate observations from scored training trajectories into persistent wiki cards. '
        'Include applicability, causal failure patterns, effective strategies and uncertainty. '
        'Retain prior cards unless their knowledge is absorbed into a consolidated card. '
        'Use an existing ID to revise a card. Add no more than 30 total cards, '
        'each at most 480 characters, merging overlap before adding patterns. '
        'Return {"upsert":[{"id":"short title","text":"general pattern","merge":["absorbed old ID"]}]}.\n'
        + json_text({'interface': contract, 'wiki': wiki, 'trajectory_sample': sampled})
    )
    payload = await model.json(prompt, stage / 'wiki_update.json', lambda value: update_cards(wiki, value),
                               schema=CARD_UPDATE_SCHEMA)
    maintained = update_cards(wiki, payload)
    write(stage / 'wiki.json', maintained)

    def validate(value):
        check_skill(value['skill'], MAX_SKILL_TOKENS, MAX_SKILL_LINES)

    failures = [view for view in sampled if not view['passed']]
    reply = await model.json(
        'Propose one compact Markdown skill that uses the wiki to address documented failures '
        'and preserve successful strategies. State applicability and concise decision steps. '
        'Use at most 130 lines and 2000 tokens. Return {"skill":"complete Markdown skill"}.\n'
        + json_text({'interface': contract, 'wiki': maintained, 'incumbent': incumbent,
                     'training_failures': failures}), stage / 'skill_proposal.json', validate)
    return reply['skill'].strip(), maintained
