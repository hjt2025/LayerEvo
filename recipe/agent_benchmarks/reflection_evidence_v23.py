from decimal import Decimal, DecimalException
import json
import re

from recipe.agent_benchmarks import reflection_evidence as evidence, reflection_evidence_v20 as base
from recipe.agent_benchmarks.run_suite import read, write

VERSION = 'task-aware-factual-summary-v2-elastic-budget'
TRAJECTORY_CHARACTERS = 32000
MINIMUM_STEP_CHARACTERS = 2048
MAXIMUM_STEP_CHARACTERS = 6000
REFLECTION_INPUT_TOKENS = 114688
VERBATIM_FALLBACK = True
PROMPT = base.PROMPT + '''
This summary feeds later reflection on the CURRENT TASK and tool protocol below.
Do not solve the task. Keep original operands, not newly calculated differences or ratios.
Prioritize the task-relevant operation -> observed feedback -> confirmed repair chain.
Keep exact tool/API names, selection conditions, relevant sheet/table/header/date/range,
operands together with their labels and original units, write/save target and actual result.
Copy numerical facts as written; do not calculate, convert units or add conclusions.
Keep failed/empty/unknown-tool results explicit. Model narration is a claim, not tool evidence.
The task/protocol describes goals, not executed operations. Name a tool operation only
when it occurs in the recorded tool call/code; never infer an extra search or calculation.
Remove unrelated rows, duplicate output and speculation before removing these key facts.'''


def numbers(text):
    # Nested tool JSON can contain literal escaped newlines before line numbers.
    # Treat their separators as whitespace rather than the identifier prefix "n".
    text = re.sub(r'\\+(?:[nrt]|u000[aAdD9])', ' ', text)
    try:
        return {Decimal(value.replace(',', '')) for value in re.findall(
            r'(?<![\w.])[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)'
            r'(?:[eE][+-]?\d+)?(?![\w.])', text)}
    except DecimalException as error:
        raise ValueError('Numerical evidence cannot be parsed exactly; use verbatim input') from error


def source_text(content):
    try:
        fragments = json.loads(content)
    except ValueError:
        return content
    if not isinstance(fragments, list) or any(not isinstance(f, dict) or 'text' not in f for f in fragments):
        return content
    fields = {}
    for fragment in fragments:
        fields.setdefault((fragment.get('step'), fragment.get('field')), []).append(fragment['text'])
    return '\n'.join(''.join(parts) for parts in fields.values())


def prompt_for(initial, content, maximum):
    return (PROMPT + f'\nMaximum {maximum} characters. Keep factual relationships; no word-count target.'
            f'\nCurrent task, tool protocol and reflection purpose:\n{initial}'
            f'\nRecorded operation and actual feedback:\n{content}'
            '\nWrite factual records for later reflection: actual call, source labels and original '
            'value/unit pairs. Do not answer the contextual question or replace operands with computed results.')


async def compress(model, initial, content, path, maximum, tokens):
    purpose = getattr(model, 'summary_purpose', 'Summarize observed problems without inventing a workflow')
    def contextual_prompt(context, text, limit):
        # A recompression retry keeps the original task and purpose, too.
        return prompt_for('Reflection purpose: '+purpose+'\n'+(context or initial), text, limit)
    available = numbers(source_text(content)+'\n'+initial)
    def validate(text):
        added = numbers(text) - available
        if added:
            raise ValueError('Do not calculate or invent numerical facts in a summary. '
                'Copy original operands, labels and units instead. Unsupported numbers: '+
                ', '.join(str(n) for n in sorted(added)))
    return await base.compress(model, initial, content, path, maximum, tokens, contextual_prompt,
                               validate, retry_ratio=.85)


def allocate_budgets(row, maximum):
    originals = evidence.attempts([row])[0]['steps']
    errors = evidence.error_anchors(originals)
    skeleton = [{'step': s['step'], 'action': '', 'observation':
        'Observed error types in original feedback: ' + ', '.join(errors[s['step']])
        if s['step'] in errors else ''} for s in originals]
    metadata = len(evidence.dump({'steps': skeleton}))
    sizes = [min(MAXIMUM_STEP_CHARACTERS, len(evidence.dump(s))) for s in originals]
    floors = [min(size, MINIMUM_STEP_CHARACTERS) for size in sizes]
    maximum = max(maximum, metadata + sum(floors))
    remaining = maximum - metadata - sum(floors)
    needs = [size - floor for size, floor in zip(sizes, floors)]
    total = sum(needs)
    budgets = [floor + (min(need, remaining * need // total) if total else 0)
               for floor, need in zip(floors, needs)]
    return maximum, budgets


async def summarize_row(model, initial, row, output, tokens, maximum=TRAJECTORY_CHARACTERS):
    maximum, budgets = allocate_budgets(row, maximum)
    result = await base.summarize_row(model, initial, row, output, tokens, maximum,
                                     compressor=compress, step_budgets=budgets)
    write(output/'summary.json', {**read(output/'summary.json'), 'version': VERSION,
        'maximum_characters': maximum, 'step_budgets': budgets})
    return result
