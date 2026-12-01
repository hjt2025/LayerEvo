"""Connect generic organization policies to the ALFWorld action runtime."""

from copy import copy
import json
import time

from layerevo.core.events import Message
from layerevo.evolution.organization import OrganizationState, MAX_MANAGEMENT_OUTPUT_TOKENS
from recipe.agent_benchmarks.provider import CAPTURE

INSTRUCTIONS = {
    'planning': 'Act as the planner. Produce a concise ordered plan from the task, observed state and previous actions. Track remaining subgoals and revise stale assumptions.',
    'memory': 'Act as the state manager. Summarize only observed locations, objects, inventory, completed operations, remaining goals and unresolved facts. Distinguish observation from inference.',
    'review': 'Act as the execution reviewer. Identify why recent actions failed or repeated and suggest a changed next-step approach using only the visible evidence.',
}


class OrganizationRuntime:
    def __init__(self, policy, provider, folder):
        self.state = OrganizationState(policy)
        self.provider = provider
        self.folder = folder

    async def prepare(self, messages, completed_steps):
        for kind in self.state.requests(completed_steps):
            delegate = copy(self.provider)
            delegate.kwargs = {**self.provider.kwargs, 'max_tokens': MAX_MANAGEMENT_OUTPUT_TOKENS}
            context = self.context(messages)
            instruction = (INSTRUCTIONS[kind] + ' This is an internal management call, not an environment action. '
                'Use no tools and do not invent observations, legal commands or hidden information. '
                'Return a short plain-text note; do not output an action tag.')
            context = context + [Message('user', instruction)]
            token = CAPTURE.set(self.folder / 'management_calls' / f'call{self.state.calls + 1:02d}_{kind}')
            try:
                response = await delegate.complete(context, [])
            finally:
                CAPTURE.reset(token)
            truncated = response.finish_reason == 'length'
            content = '' if truncated else (response.content or '')
            usage = getattr(response, 'usage', None)
            output_tokens = getattr(usage, 'output_tokens', 0) or 0
            self.state.record(kind, content, completed_steps, output_tokens)
            with (self.folder / 'management.jsonl').open('a') as stream:
                stream.write(json.dumps({'kind': kind, 'after_env_steps': completed_steps,
                    'note': content, 'truncated': truncated, 'output_tokens': output_tokens,
                    'time': time.time()}) + '\n')
        return self.context(messages)

    def context(self, messages):
        notes = {kind: value for kind, value in self.state.notes.items() if value}
        if not notes:
            return list(messages)
        # Append to the latest observation so ephemeral management notes do not
        # become a fake action/observation group in the context-retention logic.
        last = messages[-1]
        return list(messages[:-1]) + [Message(last.role, str(last.content)
            + '\n\nInternal runtime notes (may be stale; current native observation takes precedence):\n'
            + json.dumps(notes, ensure_ascii=False))]
