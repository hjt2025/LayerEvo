"""Model-independent, serializable OfficeQA runtime configuration."""

from pathlib import Path

from layerevo.core.builder import RuntimeBuilder
from layerevo.core.config_schema import ToolRegistryConfig, TracerConfig
from layerevo.processors.context.strategies.system_prompt.template import TemplateSystemPromptBuilder
from layerevo.processors.context.system_prompt import SystemPromptProcessor
from layerevo.processors.control.cost_guard import CostGuardProcessor
from layerevo.processors.control.loop_detection import LoopDetectionProcessor
from layerevo.processors.control.token_budget import TokenBudgetProcessor

from benchmarks.officeqa.prepare_corpus import DEFAULT_DOCS
from benchmarks.officeqa.tools import CorpusContext


def read_skills(skills_dir: Path | None) -> str:
    if skills_dir is None:
        return ""
    root = Path(skills_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Skills directory not found: {root}")
    paths = sorted(root.rglob("SKILL.md"))
    if not paths:
        raise ValueError("Skills directory contains no SKILL.md")
    text = "\n\n".join(f"Skill: {path.relative_to(root)}\n{path.read_text(encoding='utf-8')}"
                       for path in paths if path.resolve().is_relative_to(root))
    if len(text) > 100000:
        raise ValueError("Skill content exceeds 100000 characters")
    return text


def make_officeqa_runtime(docs_dir: Path = DEFAULT_DOCS, *, logs_dir: Path = Path("runs/officeqa/traces"),
                          skills_dir: Path | None = None, max_cost_usd: float = 5.0,
                          web_tools: bool = True):
    custom = [f"benchmarks.officeqa.tools.{name}" for name in
              ("read_document", "glob_documents", "grep_documents", "calculate_tool")]
    return (
        RuntimeBuilder()
        .slot(tool_registry=ToolRegistryConfig(builtin=["WebSearch", "WebFetch"] if web_tools else [], custom=custom),
              tracer=TracerConfig(base_dir=str(logs_dir.resolve()), silent=True), init_workspace=False)
        .add(CorpusContext(str(Path(docs_dir).resolve())))
        .add(SystemPromptProcessor(TemplateSystemPromptBuilder(
            str(Path(__file__).parent / "prompts" / "agent.j2"),
            extra_context={"skills": read_skills(skills_dir), "web_tools": web_tools})))
        .add(TokenBudgetProcessor())
        .add(CostGuardProcessor(max_usd=max_cost_usd))
        .add(LoopDetectionProcessor(window_size=6, threshold=4))
        .build()
    )
