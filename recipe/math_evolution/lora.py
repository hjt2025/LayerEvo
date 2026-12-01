"""Resolve new LoRA defaults without changing existing experiment protocols."""

import json
from pathlib import Path


def target_modules(output, explicit=None):
    if explicit is not None:
        return explicit
    output = Path(output).resolve()
    for folder in [output, *output.parents]:
        path = folder / 'manifest.json'
        if not path.exists():
            continue
        manifest = json.loads(path.read_text())
        if 'target_modules' in manifest:
            return manifest['target_modules']
        if 'evolution_ids' in manifest and 'generation' in manifest:
            return manifest.get('lora_target_modules', ['q_proj', 'v_proj'])
    return 'all-linear'
