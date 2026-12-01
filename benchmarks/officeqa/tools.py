"""Document-only file tools and bounded computation, excluding local answer files."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import os
import shutil
import subprocess
import sys
from contextvars import ContextVar
from pathlib import Path

from layerevo.core.processor import MultiHookProcessor
from layerevo.tools.base import tool

_DOCS_ROOT: ContextVar[Path | None] = ContextVar("officeqa_docs_root", default=None)


def ripgrep_binary():
    configured = os.environ.get('OFFICEQA_RG')
    managed = Path(__file__).resolve().parents[2] / '.tools/bin/rg'
    candidates = [configured] if configured else [str(managed), shutil.which('rg')]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(Path(candidate).resolve())
    raise FileNotFoundError('OfficeQA requires executable ripgrep; install .tools/bin/rg or set OFFICEQA_RG')


class CorpusContext(MultiHookProcessor):
    def __init__(self, docs_dir: str):
        self.docs_dir = docs_dir

    async def on_task_start(self, event):
        root = Path(self.docs_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"OfficeQA corpus not found: {root}")
        _DOCS_ROOT.set(root)
        yield event

    async def on_task_end(self, event):
        _DOCS_ROOT.set(None)
        yield event


def document_path(name: str) -> Path:
    root = _DOCS_ROOT.get()
    if root is None:
        raise RuntimeError("OfficeQA corpus context is not active")
    if Path(name).name != name or not name.startswith("treasury_bulletin_") or not name.endswith(".txt"):
        raise ValueError("Use a Treasury Bulletin basename returned by Glob or Grep")
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ValueError("Document resolves outside the corpus")
    return path


@tool(name="Read", description="Read numbered lines from a Treasury Bulletin. file_path is a basename; offset starts at 1, limit <= 500.")
def read_document(file_path: str, offset: int = 1, limit: int = 150) -> str:
    if offset < 1 or not 1 <= limit <= 500:
        raise ValueError("offset >= 1 and 1 <= limit <= 500 are required")
    path = document_path(file_path)
    selected = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if number >= offset + limit:
                break
            if number >= offset:
                selected.append(f"{number}: {line.rstrip()}")
    return "\n".join(selected)[:20000]


@tool(name="Glob", description="List Treasury Bulletin basenames, e.g. pattern='treasury_bulletin_194*.txt'.")
def glob_documents(pattern: str = "treasury_bulletin_*.txt") -> str:
    root = _DOCS_ROOT.get()
    if root is None:
        raise RuntimeError("OfficeQA corpus context is not active")
    return "\n".join(p.name for p in sorted(root.glob("treasury_bulletin_*.txt"))
                     if p.is_file() and fnmatch.fnmatch(p.name, pattern) and p.resolve().is_relative_to(root))


@tool(name="Grep", description="Search the full document corpus with a regex. Returns filename:line:text. Narrow glob by year/month; max 100 matches.")
async def grep_documents(pattern: str, glob: str = "treasury_bulletin_*.txt", max_matches: int = 40) -> str:
    root = _DOCS_ROOT.get()
    if root is None:
        raise RuntimeError("OfficeQA corpus context is not active")
    if not 1 <= max_matches <= 100 or len(pattern) > 1000:
        raise ValueError("max_matches must be 1..100 and pattern <= 1000 characters")
    paths = [p.name for p in sorted(root.glob("treasury_bulletin_*.txt"))
             if p.is_file() and fnmatch.fnmatch(p.name, glob) and p.resolve().is_relative_to(root)]
    if not paths:
        return "No matching documents."
    command = [ripgrep_binary(), "--no-heading", "--with-filename", "--line-number", "--ignore-case", "--max-count", "5",
               "--", pattern, *paths]
    result = await asyncio.to_thread(subprocess.run, command, cwd=root, capture_output=True,
                                     text=True, timeout=15)
    if result.returncode not in (0, 1):
        raise ValueError(result.stderr[:1000])
    lines = result.stdout.splitlines()
    output = "\n".join(lines[:max_matches])[:20000]
    if len(lines) > max_matches or len(output) >= 20000:
        output += "\n[More matches available; narrow the query or glob.]"
    return output or "No matches found."


@tool(name="Calculate", description="Evaluate a Python numeric expression with math, statistics, list comprehensions, sum, round, range, zip, etc. No imports, files, or network. Example: statistics.linear_regression([1,2,3], [4,5,7]).")
async def calculate_tool(expression: str) -> str:
    worker = Path(__file__).with_name("calculator.py")
    def execute():
        result = subprocess.run([sys.executable, "-I", str(worker)], input=json.dumps({"expression": expression}),
                                capture_output=True, text=True, timeout=5)
        if result.returncode and not result.stdout:
            raise ValueError("Calculation exceeded its resource limit")
        return result.stdout.strip()
    return await asyncio.to_thread(execute)
