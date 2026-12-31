"""WikiSkill baseline: maintain persistent evidence cards and propose a gated runtime skill."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from baselines.common import check_skill, json_text, representatives
from layerevo.io import write_json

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


def update_cards(previous: dict[str, str], payload: dict[str, Any]) -> dict[str, str]:
    operations = payload['upsert']
    if not isinstance(operations, list) or len(operations) > MAX_CARDS:
        raise ValueError('Return a list of card updates')
    cards = dict(previous)
    seen: set[str] = set()
    for op in operations:
        name, text, merged = op['id'], op['text'], op['merge']
        if (
            not isinstance(name, str)
            or not name
            or len(name) > 60
            or name in seen
            or not isinstance(text, str)
            or not text.strip()
            or len(text) > CARD_CHARS
        ):
            raise ValueError('Each card needs a unique short ID and at most 480 characters of knowledge')
        if (
            not isinstance(merged, list)
            or any(not isinstance(key, str) or key not in previous or key not in cards or key == name for key in merged)
            or len(merged) != len(set(merged))
        ):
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


def diagnose_wiki_update(previous: dict[str, str], payload: dict[str, Any]) -> dict[str, str]:
    """Validate wiki upsert with actionable feedback before enforcing update_cards."""
    operations = payload.get('upsert')
    if not isinstance(operations, list) or len(operations) > MAX_CARDS:
        raise ValueError(f'Return a list of 0..{MAX_CARDS} card updates in "upsert".')
    cards = dict(previous)
    seen: set[str] = set()
    existing_keys = sorted(previous.keys())
    for op in operations:
        name, text, merged = op['id'], op['text'], op['merge']
        if not isinstance(name, str) or not name or len(name) > 60:
            raise ValueError(f'Card id {name!r} must be 1..60 chars.')
        if name in seen:
            raise ValueError(f'Duplicate or already-merged card id {name!r} in this response.')
        if not isinstance(text, str) or not text.strip() or len(text) > CARD_CHARS:
            raise ValueError(f'Card {name!r} text must be 1..{CARD_CHARS} chars (got {len(str(text))}).')
        if not isinstance(merged, list) or len(merged) != len(set(merged)):
            raise ValueError(f'Card {name!r} "merge" must be a list of unique existing card IDs.')
        for key in merged:
            if key == name:
                raise ValueError(
                    f'Card {name!r} must NOT list itself in "merge"; to revise an existing card, '
                    f'reuse its exact "id" with "merge": [].'
                )
            if key not in previous:
                raise ValueError(
                    f'Invalid merge ID {key!r} in card {name!r}: not an existing wiki key. '
                    f'Use ONLY exact IDs from existing wiki keys: {existing_keys[:30]}'
                )
            if key in seen or key not in cards:
                raise ValueError(f'Card {key!r} was already updated or absorbed earlier in this response.')
            del cards[key]
        seen.update([name, *merged])
        cards[name] = text
    if not cards or len(cards) > MAX_CARDS:
        excess = len(cards) - MAX_CARDS
        raise ValueError(
            f'Total cards would be {len(cards)} (max {MAX_CARDS}). '
            f'Either revise existing IDs in place with "merge": [] (do not invent new IDs), '
            f'or absorb at least {max(1, excess)} existing IDs in "merge". '
            f'Current existing IDs ({len(existing_keys)}): {existing_keys[:30]}'
        )
    return update_cards(previous, payload)


async def propose(
    model,
    contract: dict[str, Any],
    views: list[dict[str, Any]],
    incumbent: str,
    wiki: dict[str, str],
    stage: Path,
) -> tuple[str, dict[str, str]]:
    sampled = representatives(views, 8)
    prompt = (
        'Consolidate observations from scored training trajectories into persistent wiki cards. '
        'Include applicability, causal failure patterns, effective strategies and uncertainty. '
        'Retain prior cards unless their knowledge is absorbed into a consolidated card. '
        'Use an existing ID with "merge":[] to revise a card in place. '
        'Keep at most 30 total cards, each at most 480 characters, merging overlap before adding new IDs. '
        'Every ID listed in "merge" MUST be an exact existing key from "wiki" and distinct from "id". '
        'Return {"upsert":[{"id":"short title","text":"general pattern","merge":["absorbed old ID"]}]}.\n'
        + json_text({'interface': contract, 'wiki': wiki, 'trajectory_sample': sampled})
    )
    payload = await model.json(
        prompt,
        stage / 'wiki_update.json',
        lambda value: diagnose_wiki_update(wiki, value),
        schema=CARD_UPDATE_SCHEMA,
        max_attempts=16,
    )
    maintained = update_cards(wiki, payload)
    write_json(stage / 'wiki.json', maintained)

    def validate(value: dict[str, Any]) -> None:
        check_skill(value['skill'], MAX_SKILL_TOKENS, MAX_SKILL_LINES)

    failures = [view for view in sampled if not view['passed']]
    reply = await model.json(
        'Propose one compact Markdown skill that uses the wiki to address documented failures '
        'and preserve successful strategies. State applicability and concise decision steps. '
        'Use at most 130 lines and 2000 tokens. Return {"skill":"complete Markdown skill"}.\n'
        + json_text({
            'interface': contract,
            'wiki': maintained,
            'incumbent': incumbent,
            'training_failures': failures,
        }),
        stage / 'skill_proposal.json',
        validate,
        max_attempts=16,
    )
    return reply['skill'].strip(), maintained
