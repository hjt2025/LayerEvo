#!/usr/bin/env python3
"""One-shot rebrand: HarnessX -> LayerEvo.

Renames paths (dirs, files) then rewrites file contents with strictly
ordered, case-sensitive patterns. Excludes the vendored verl submodule,
uv.lock (regenerated separately), binary assets, and the paper draft
(where HarnessX is a legitimate related-work citation).

Run from the repo root:  python3 scripts/rebrand_layerevo.py
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
}
# Subtree of the vendored verl submodule — never touch its contents.
EXCLUDE_SUBTREES = [ROOT / "recipe" / "verl_layerevo" / "verl", ROOT / "recipe" / "verl_harnessX" / "verl"]
# Never rewrite (regenerate or manual instead).
EXCLUDE_FILES = {ROOT / "uv.lock", ROOT / "LayerEvo_论文初稿_v0.1.md"}
BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".ico", ".gif", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".pyc", ".so", ".lock"}

# --- ordered content patterns (case-sensitive) -------------------------------
# 1. atomic module-path rules FIRST, before generic tokens mangle them
ATOMIC = [
    (re.compile(r"harnessx\.core\.harness"), "layerevo.core.runtime"),
    (re.compile(r"benchmarks\.(\w+)\.harness\b"), r"benchmarks.\1.runtime"),
    (re.compile(r"recipe\.slime\.harness_rollout\b"), "recipe.slime.runtime_rollout"),
    (re.compile(r"recipe\.slime\.harness\b"), "recipe.slime.runtime"),
    (re.compile(r"from \.harness import"), "from .runtime import"),
    (re.compile(r"from \.\.harness import"), "from ..runtime import"),
]
# 2. CamelCase compound identifiers, longest first
CAMEL = [
    (re.compile(r"\bHarnessConflictError\b"), "BuilderConflictError"),
    (re.compile(r"\bHarnessWorkspaceConfig\b"), "RuntimeWorkspaceConfig"),
    (re.compile(r"\bHarnessConfigSaveRequest\b"), "RuntimeConfigSaveRequest"),
    (re.compile(r"\bHarnessConfigPayload\b"), "RuntimeConfigPayload"),
    (re.compile(r"\bHarnessConfigSpec\b"), "RuntimeConfigSpec"),
    (re.compile(r"\bHarnessMcpConfig\b"), "RuntimeMcpConfig"),
    (re.compile(r"\bHarnessConfig"), "RuntimeConfig"),  # also plural HarnessConfigs
    (re.compile(r"\bHarnessJournal\b"), "RunJournal"),
    (re.compile(r"\bHarnessBuilder\b"), "RuntimeBuilder"),
    (re.compile(r"\bHarnessResult\b"), "RunResult"),
    (re.compile(r"\bHarnessError\b"), "LayerEvoError"),
    (re.compile(r"\bHarnessPlugin\b"), "RuntimePlugin"),
    (re.compile(r"\bHarnessDescriptors\b"), "RuntimeDescriptors"),
    (re.compile(r"\bHarnessReadonlySection\b"), "RuntimeReadonlySection"),
    (re.compile(r"\bHarnessHUB\b"), "LayerEvoHub"),
    (re.compile(r"\bHarnesses\b"), "runtimes"),
]
# 3. brand tokens (suffix group keeps HarnessXAgent -> LayerEvoAgent etc.)
BRAND = [
    (re.compile(r"verl_harnessX"), "verl_layerevo"),
    (re.compile(r"\bHarnessX(\w*)"), r"LayerEvo\1"),
    (re.compile(r"\bharnessX(\w*)"), r"layerevo\1"),
    (re.compile(r"HARNESSX(\w*)"), r"LAYEREVO\1"),
    (re.compile(r"\bharnessx(\w*)"), r"layerevo\1"),
]
# 4. lowercase compound identifiers
LOWER = [
    (re.compile(r"\bmeta_harness"), "evolver"),
    (re.compile(r"\bharness_rollout"), "runtime_rollout"),
    (re.compile(r"\bharness_config"), "runtime_config"),
    (re.compile(r"\bharness_result\b"), "run_result"),
    (re.compile(r"\bmake_(\w+)_harness\b"), r"make_\1_runtime"),
    (re.compile(r"\bmake_harness\b"), "make_runtime"),
    (re.compile(r"\b_build_harness\b"), "_build_runtime"),
    (re.compile(r"\b_make_harness\b"), "_make_runtime"),
    (re.compile(r"\b_harness_fn\b"), "_runtime_fn"),
    (re.compile(r"\bsub_harness\b"), "sub_runtime"),
    (re.compile(r"\bharness_run_ms\b"), "runtime_run_ms"),
    (re.compile(r"harness-lab"), "layerevo-lab"),
    (re.compile(r"Harness Lab"), "LayerEvo Lab"),
]
# 5. bare tokens (code-ish files only, incl. .md; ZH prose polished later)
BARE = [
    (re.compile(r"\bHarness\b"), "AgentRuntime"),
    (re.compile(r"\bharness\b"), "runtime"),
]

CONTENT_RULES = ATOMIC + CAMEL + BRAND + LOWER + BARE
# For non-code prose (.svg wordmarks, .txt) skip bare-token rewrite.
PROSE_SUFFIXES = {".svg", ".txt"}
CONTENT_RULES_NO_BARE = ATOMIC + CAMEL + BRAND + LOWER

# --- filename token mapping ---------------------------------------------------
FILENAME_RULES = [
    (re.compile(r"verl_harnessX"), "verl_layerevo"),
    (re.compile(r"HarnessX"), "LayerEvo"),
    (re.compile(r"harnessX"), "layerevo"),
    (re.compile(r"HARNESSX"), "LAYEREVO"),
    (re.compile(r"harnessx"), "layerevo"),
    (re.compile(r"meta_harness"), "evolver"),
    (re.compile(r"harness_rollout"), "runtime_rollout"),
    (re.compile(r"harness_config"), "runtime_config"),
    (re.compile(r"HarnessConfig"), "RuntimeConfig"),
    (re.compile(r"_harness\b"), "_runtime"),
    (re.compile(r"\bharness"), "runtime"),
    (re.compile(r"Harness"), "Runtime"),
]


def is_excluded(path: Path) -> bool:
    if any(part in EXCLUDE_DIRS for part in path.parts):
        return True
    for sub in EXCLUDE_SUBTREES:
        try:
            path.relative_to(sub)
            return True
        except ValueError:
            continue
    return False


def iter_files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or is_excluded(p):
            continue
        if p in EXCLUDE_FILES or p.suffix.lower() in BINARY_SUFFIXES:
            continue
        out.append(p)
    return out


def rename_dirs() -> list[str]:
    log = []
    # bottom-up: innermost first
    moves = [
        ROOT / "recipe" / "verl_harnessX",
        ROOT / "harnessx" / "meta_harness",
        ROOT / "harnessx",
    ]
    for old in moves:
        if old.is_dir():
            new = old.parent / FILENAME_RULES_apply(old.name)
            old.rename(new)
            log.append(f"DIR  {old.relative_to(ROOT)} -> {new.relative_to(ROOT)}")
    return log


def FILENAME_RULES_apply(name: str) -> str:
    for rx, repl in FILENAME_RULES:
        name = rx.sub(repl, name)
    return name


def rename_files() -> list[str]:
    log = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or is_excluded(p):
            continue
        if "harness" not in p.name.lower():
            continue
        new_name = FILENAME_RULES_apply(p.name)
        if new_name != p.name:
            new = p.with_name(new_name)
            p.rename(new)
            log.append(f"FILE {p.relative_to(ROOT)} -> {new.relative_to(ROOT)}")
    return log


def rewrite_contents() -> tuple[int, list[tuple[str, int]]]:
    changed = 0
    residues: dict[str, int] = {}
    for p in iter_files():
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, PermissionError):
            continue
        rules = CONTENT_RULES_NO_BARE if p.suffix.lower() in PROSE_SUFFIXES else CONTENT_RULES
        new = text
        for rx, repl in rules:
            new = rx.sub(repl, new)
        if new != text:
            p.write_text(new, encoding="utf-8")
            changed += 1
        n = len(re.findall(r"harness", new, flags=re.IGNORECASE))
        if n:
            residues[str(p.relative_to(ROOT))] = n
    return changed, sorted(residues.items(), key=lambda kv: -kv[1])


def main() -> None:
    for cache in ROOT.rglob("__pycache__"):
        if not is_excluded(cache) or cache.parent == ROOT:
            shutil.rmtree(cache, ignore_errors=True)

    print("== path renames ==")
    for line in rename_dirs() + rename_files():
        print(line)

    print("\n== content rewrite ==")
    changed, residues = rewrite_contents()
    print(f"{changed} files rewritten")

    print("\n== residual 'harness' (audit, top 40) ==")
    for name, n in residues[:40]:
        print(f"{n:5d}  {name}")
    print(f"total files with residue: {len(residues)}")
    sys.exit(0)


if __name__ == "__main__":
    main()
