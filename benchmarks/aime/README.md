# AIME 2026

Minimal LayerEvo adapter for [AIME 2026](https://huggingface.co/datasets/MathArena/aime_2026), a 30-problem mathematical-reasoning benchmark with integer answers from 000 to 999.

## Layout

| File | Purpose |
|---|---|
| `task.py` | `AIMETask` and pinned local JSONL loader |
| `evaluator.py` | Exact integer-answer extraction and scoring |
| `runtime.py` | Model-agnostic `RuntimeConfig` factory |
| `prompts/aime_agent.j2` | Required final-answer format |

## Install data

```bash
uv pip install -e ".[math]"
python -m recipe.slime.math.data_prep --aime-2026
```

This creates `data/slime/retool/aime-2026.jsonl`. The file is intentionally ignored by Git so evaluations use a local, pinned copy.

## Use

```python
from benchmarks.aime import AIMEEvaluator, load_aime_tasks, make_aime_runtime

tasks = load_aime_tasks()
runtime_config = make_aime_runtime()
evaluator = AIMEEvaluator()
```
