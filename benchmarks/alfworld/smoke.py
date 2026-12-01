"""Validate an actual environment win using its supplied walkthrough, without a model.

    python -m benchmarks.alfworld.smoke
This checks infrastructure only; its success is not a model benchmark score.
The walkthrough is read only by this smoke command, never by normal agent runs.
"""

import argparse
import asyncio
import dataclasses
import json
from pathlib import Path

from layerevo.core.events import ModelResponseEvent, ToolCall, Usage
from layerevo.core.model_config import ModelConfig

from .prepare_data import DEFAULT_DATA
from .run import run_episode, write_json
from .runtime import make_alfworld_runtime
from .task import load_benchmark_tasks


class WalkthroughSmokeProvider:
    model = "alfworld-infrastructure-smoke"

    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = 0

    async def complete(self, messages, tools, stream_callback=None, **kwargs):
        index = self.calls
        self.calls += 1
        if index >= len(self.actions):
            raise RuntimeError("Walkthrough ended without reaching the environment goal")
        return ModelResponseEvent(run_id="", step_id=0, finish_reason="tool_use",
                                  tool_calls=(ToolCall(id=f"smoke-{index}", name="Act",
                                                       input={"action": self.actions[index]}),),
                                  usage=Usage(input_tokens=1, output_tokens=1))

    def count_tokens(self, messages):
        return sum(len(str(message.content)) // 4 for message in messages)

    def annotate_trajectory(self, trajectory):
        pass


async def run_smoke(data_dir: Path, output: Path) -> dict:
    task = next(task for task in load_benchmark_tasks("train", data_dir) if task.task_type == "pick_and_place_simple")
    game = json.loads(Path(task.game_file).read_text())
    actions = game.get("walkthrough")
    if not actions:
        raise ValueError("Selected smoke game has no supplied walkthrough")
    # Keep oracle-driven infrastructure evidence separate from train/test artifacts.
    task = dataclasses.replace(task, split="smoke", metadata={"task_source": "alfworld:infrastructure-smoke"})
    model = ModelConfig(main=WalkthroughSmokeProvider(actions))
    config = make_alfworld_runtime(str(output / "traces"))
    record, result = await run_episode(task, model, config, output, max_env_steps=len(actions) + 1,
                                      max_steps=len(actions) + 1)
    errors = [observation.error for step in result.trajectory.steps for observation in step.observation
              if observation.error]
    report = {"kind": "walkthrough infrastructure smoke test, not model evaluation",
              "external_model_calls": 0, "ready": record["passed"] and not errors,
              "environment_won": record["passed"], "env_steps": record["env_steps"],
              "tool_errors": errors, "trace_dir": record["trace_dir"]}
    write_json(output / "smoke_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=Path("runs/alfworld/pre_model_smoke"))
    args = parser.parse_args()
    report = asyncio.run(run_smoke(args.data_dir, args.output))
    print(json.dumps(report, indent=2))
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
