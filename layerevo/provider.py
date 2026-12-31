"""Shared tokenizer loading and chat-template message preparation."""

from __future__ import annotations

from functools import lru_cache
import json
import os
from threading import Lock

from layerevo.io import REPO_ROOT

DEFAULT_MODEL_PATH = str(REPO_ROOT / '.models' / 'Qwen3.5-4B')
_TOKENIZER_LOCK = Lock()


def active_model_path() -> str:
    return os.environ.get('LAYEREVO_MODEL_PATH', DEFAULT_MODEL_PATH)


@lru_cache(maxsize=2)
def _load_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, local_files_only=True)


def tokenizer():
    with _TOKENIZER_LOCK:
        return _load_tokenizer(active_model_path())


tokenizer.cache_clear = _load_tokenizer.cache_clear
tokenizer.cache_info = _load_tokenizer.cache_info


def template_messages(raw: list[dict]) -> list[dict]:
    messages = json.loads(json.dumps(raw))
    for message in messages:
        for call in message.get('tool_calls', []):
            if isinstance(call['function']['arguments'], str):
                call['function']['arguments'] = json.loads(call['function']['arguments'])
    return messages
