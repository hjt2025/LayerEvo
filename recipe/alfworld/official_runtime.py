"""Minimal Qwen tool transport plus verbatim upstream action documentation."""

from pathlib import Path

from layerevo.core.builder import RuntimeBuilder
from layerevo.core.config_schema import ToolRegistryConfig
from layerevo.processors.context.system_prompt import SystemPromptProcessor
from layerevo.processors.context.strategies.system_prompt.template import TemplateSystemPromptBuilder
from layerevo.tools.base import tool
from benchmarks.alfworld.tools import get_active_session
from recipe.alfworld.official import UPSTREAM


@tool(name='Act', description='Submit one textual command to the ALFWorld environment.')
def official_action(action: str):
    session = get_active_session()
    if session is None:
        raise RuntimeError('No active official episode')
    observation, _, _ = session.step(action)
    return observation


def make_runtime():
    return (RuntimeBuilder()
        .slot(tool_registry=ToolRegistryConfig(custom=['recipe.alfworld.official_runtime.official_action']),
              init_workspace=False)
        .add(SystemPromptProcessor(TemplateSystemPromptBuilder(
            str(Path(__file__).with_name('official_prompt.j2')),
            extra_context={'official_help': (UPSTREAM / 'action_help_0.4.2.txt').read_text()})))
        .build())
