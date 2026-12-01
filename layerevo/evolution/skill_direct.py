"""Generate a complete skill directly from its current text and one task reflection."""

import re

PROMPT = '''Revise the CURRENT complete skill document using ONLY the supplied reflection
from eight attempts at one training task. Output one complete updated Markdown skill,
not edit operations, an outline, or an experience database. Preserve useful existing
procedures while integrating the new evidence. Do not repeat the same advice.

When successful_procedure is present, preserve its complete reusable operation sequence,
prerequisites, and observable completion conditions. Use failure_lessons for bounded
corrections and recovery. When successful_procedure is null, no successful workflow was
observed: clearly label any unverified correction as a hypothesis. Never present it as
a proven solution. Use only operations and conditions supported by the public protocol
and observations described by the reflection. Do not invent tools, commands, hidden
states, spatial relations, waiting times or object properties.

Use general roles instead of numbered task entities or memorized locations. Keep sample
indices and evidence IDs out of runtime prose. Return exactly {"skill":"complete Markdown"}.
Make a substantive supported revision; an unchanged document is not an accepted proposal.
The validator checks the new document on separate validation tasks. Validation trajectories
and scores are not available to you. No held-out test feedback is supplied.'''


def response_format():
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['skill'],
              'properties': {'skill': {'type': 'string', 'minLength': 20, 'maxLength': 12000}}}
    return {'type': 'json_schema', 'json_schema': {'name': 'direct_skill', 'strict': True, 'schema': schema}}


def validate(value, previous):
    if not isinstance(value, dict) or set(value) != {'skill'} or not isinstance(value['skill'], str):
        raise ValueError('Return only the complete skill Markdown in the skill field')
    skill = value['skill'].strip()
    if not 20 <= len(skill) <= 12000:
        raise ValueError('The complete skill must contain 20..12000 characters')
    if skill == previous.strip():
        raise ValueError('Produce a substantive revision; unchanged skill is not allowed')
    if re.search(r'\bm\d{4}\b|\bt\d{4}\b', skill):
        raise ValueError('Keep evidence IDs outside runtime skill text')
