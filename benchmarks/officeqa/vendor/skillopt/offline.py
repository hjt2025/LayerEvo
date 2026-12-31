import re
from pathlib import Path

def load_prompt(name, env):
    return Path(__file__).with_name("rollout_system.txt").read_text()


_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find candidate local document files by filename or relative-path glob pattern.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a local text document excerpt by path and line window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search a local text document for a literal pattern and return matching lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern", "path"],
            },
        },
    },
]

_FINAL_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)

_DEFAULT_SEARCH_MODE = "offline"

_CUSTOM_SEARCH_MODE = "custom_search"

_AZURE_SEARCH_MODE = "azure_search"

_PARALLEL_SEARCH_MODE = "parallel"

_KEENABLE_SEARCH_MODE = "keenable"

def _normalize_search_mode(search_mode: str | None) -> str:
    normalized = str(search_mode or _DEFAULT_SEARCH_MODE).strip().lower()
    if normalized in {"custom", _CUSTOM_SEARCH_MODE}:
        return _CUSTOM_SEARCH_MODE
    if normalized in {"azure", _AZURE_SEARCH_MODE}:
        return _AZURE_SEARCH_MODE
    if normalized == _PARALLEL_SEARCH_MODE:
        return _PARALLEL_SEARCH_MODE
    if normalized == _KEENABLE_SEARCH_MODE:
        return _KEENABLE_SEARCH_MODE
    return _DEFAULT_SEARCH_MODE

def _build_system(
    skill_content: str,
    *,
    search_mode: str = _DEFAULT_SEARCH_MODE,
    use_local_tools: bool = True,
    max_tool_turns: int = 12,
    max_queries_per_turn: int = 4,
) -> str:
    if skill_content.strip():
        skill_section = f"## Skill\n{skill_content.strip()}\n\n"
    else:
        skill_section = ""
    normalized_search_mode = _normalize_search_mode(search_mode)
    if normalized_search_mode == _AZURE_SEARCH_MODE:
        return (
            "You are an expert OfficeQA research assistant. Solve the question using the model's built-in web "
            "search tool when needed, keep the answer grounded in authoritative evidence, and return the final "
            "answer inside <answer>...</answer>.\n\n"
            + skill_section
        ).rstrip()
    if normalized_search_mode in {_CUSTOM_SEARCH_MODE, _PARALLEL_SEARCH_MODE, _KEENABLE_SEARCH_MODE}:
        protocol = (
            "You are an expert OfficeQA research assistant. Solve the question using the provided oracle parsed "
            "OfficeQA page(s) and evidence returned by the controller-managed custom search loop.\n\n"
            "Search protocol:\n"
            f"- You have at most {max_tool_turns} model rounds total.\n"
            f"- On any non-final round, you may either return `<search_queries>[\"query 1\", \"query 2\"]</search_queries>` "
            f"with up to {max_queries_per_turn} queries, or return `<answer>...</answer>` if you are ready.\n"
            "- If you request search, do not include an answer in the same response.\n"
            "- On the final round, you must return `<answer>...</answer>` and must not request more search.\n"
            "- Base your answer on the returned evidence, reconcile conflicting snippets carefully, and stay concise.\n\n"
        )
        return protocol + skill_section + "Return the final answer inside <answer>...</answer> when you are ready."
    if not use_local_tools:
        return (
            "You are an expert OfficeQA research assistant. Solve the question using the provided oracle parsed "
            "OfficeQA page(s) and source hints. Do not request or assume access to any external search or local "
            "function tools. Return the final answer inside <answer>...</answer>.\n\n"
            + skill_section
        ).rstrip()
    return load_prompt("rollout_system", env="officeqa").format(skill_section=skill_section)

def _build_round_instruction(
    *,
    turn: int,
    max_tool_turns: int,
    max_queries_per_turn: int,
) -> str:
    if turn >= max_tool_turns:
        return (
            "## Round Policy\n"
            f"This is the final round ({turn}/{max_tool_turns}). You must return `<answer>...</answer>` now. "
            "Do not output `<search_queries>`."
        )
    remaining_rounds = max_tool_turns - turn
    return (
        "## Round Policy\n"
        f"This is round {turn}/{max_tool_turns}. "
        f"You may either return `<answer>...</answer>` now, or request up to {max_queries_per_turn} search queries "
        f"inside `<search_queries>...</search_queries>`. "
        f"After this response, at most {remaining_rounds} model rounds remain."
    )

def _build_user(
    item: dict,
    candidate_files: list[str] | None = None,
    *,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
    corpus_note: str = "",
    search_mode: str = _DEFAULT_SEARCH_MODE,
    turn: int = 1,
    max_tool_turns: int = 12,
    max_queries_per_turn: int = 4,
    oracle_context: str = "",
) -> str:
    normalized_search_mode = _normalize_search_mode(search_mode)
    parts = [f"## Question\n{item['question']}"]
    if oracle_context.strip():
        parts.append(f"## Oracle Parsed Pages\n{oracle_context.strip()}")
    if normalized_search_mode == _DEFAULT_SEARCH_MODE:
        file_block = "\n".join(f"- {path}" for path in (candidate_files or [])[:20]) or "- none resolved"
        if corpus_note.strip():
            parts.append(f"## Document Corpus\n{corpus_note.strip()}")
        parts.append(f"## Candidate Files\n{file_block}")
    if item.get("source_docs"):
        parts.append("## Source Hints\n" + "\n".join(f"- {hint}" for hint in item["source_docs"]))
    if normalized_search_mode != _DEFAULT_SEARCH_MODE and item.get("source_files"):
        parts.append("## File Hints\n" + "\n".join(f"- {hint}" for hint in item["source_files"]))
    if diagnostic_mode and diagnostic_instruction.strip():
        parts.append(f"## Training Readout\n{diagnostic_instruction.strip()}")
    if normalized_search_mode in {_CUSTOM_SEARCH_MODE, _PARALLEL_SEARCH_MODE, _KEENABLE_SEARCH_MODE}:
        parts.append(
            _build_round_instruction(
                turn=turn,
                max_tool_turns=max_tool_turns,
                max_queries_per_turn=max_queries_per_turn,
            )
        )
        parts.append(
            "## Output Format\n"
            "If you need more evidence, return only `<search_queries>[...]</search_queries>`.\n"
            "If you are ready to answer, return only `<answer>...</answer>`."
        )
        parts.append(
            "Use only the provided oracle parsed pages and controller-provided custom search evidence. "
            "Do not rely on any built-in web search capability."
        )
    elif normalized_search_mode == _AZURE_SEARCH_MODE:
        parts.append("Use the model's built-in web search tool when needed. Return the final answer inside <answer>...</answer>.")
    return "\n\n".join(parts)

def _extract_answer(text: str) -> str:
    # Score the last tagged answer, like SearchQA and LiveMathematicianBench, so a
    # model that revises its answer within one response is graded on the revision.
    matches = _FINAL_RE.findall(text)
    if matches:
        return matches[-1].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text.strip()
