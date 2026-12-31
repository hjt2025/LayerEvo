"""Atomic JSON I/O, hashing, and shared path helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f'{target.name}.{uuid.uuid4().hex}.tmp')
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8', errors='replace')
    temporary.write_bytes(payload)
    temporary.replace(target)


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
