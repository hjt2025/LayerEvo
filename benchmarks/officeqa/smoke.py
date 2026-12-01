"""Exercise real corpus tools, traces and grading with a scripted provider, without an API.

    python -m benchmarks.officeqa.smoke
This checks infrastructure only; it does not measure model performance on OfficeQA.
"""

import argparse
import asyncio
import json
from pathlib import Path

from layerevo.core.events import ModelResponseEvent, ToolCall, Usage
from layerevo.core.model_config import ModelConfig

from benchmarks.officeqa.prepare_corpus import DEFAULT_DOCS
from benchmarks.officeqa.run import preflight, run_question, write_json
from benchmarks.officeqa.runtime import make_officeqa_runtime
from benchmarks.officeqa.task import OfficeQAQuestion


class ScriptedSmokeProvider:
    model = "officeqa-infrastructure-smoke"

    def __init__(self):
        self.calls = 0
        self.script = [
            ("Glob", {"pattern": "treasury_bulletin_1941_01.txt"}),
            ("Grep", {"pattern": "defense", "glob": "treasury_bulletin_1941_01.txt", "max_matches": 2}),
            ("Read", {"file_path": "treasury_bulletin_1941_01.txt", "offset": 1, "limit": 5}),
            ("Calculate", {"expression": "2+3"}),
        ]

    async def complete(self, messages, tools, stream_callback=None, **kwargs):
        index = self.calls
        self.calls += 1
        if index < len(self.script):
            name, arguments = self.script[index]
            return ModelResponseEvent(run_id="", step_id=0,
                                      tool_calls=(ToolCall(id=f"smoke-{index}", name=name, input=arguments),),
                                      finish_reason="tool_use", usage=Usage(input_tokens=1, output_tokens=1))
        return ModelResponseEvent(run_id="", step_id=0, content="<FINAL_ANSWER>5</FINAL_ANSWER>",
                                  finish_reason="stop", usage=Usage(input_tokens=1, output_tokens=1))

    def count_tokens(self, messages):
        return sum(len(str(message.content)) // 4 for message in messages)

    def annotate_trajectory(self, trajectory):
        pass


async def run_smoke(docs_dir: Path, output: Path) -> dict:
    provider = ScriptedSmokeProvider()
    config = make_officeqa_runtime(docs_dir, logs_dir=output / "traces", web_tools=False)
    synthetic = OfficeQAQuestion(uid="SMOKE", question="Infrastructure check: inspect the January 1941 "
                                "bulletin with the document tools, then calculate 2+3.", answer="5", split="smoke")
    record, result = await run_question(synthetic, ModelConfig(main=provider), config, output)
    observations = [observation for step in result.trajectory.steps for observation in step.observation]
    errors = [observation.error for observation in observations if observation.error]
    tools_ok = len(observations) == 4 and not errors
    if tools_ok:
        tools_ok = ("treasury_bulletin_1941_01.txt" in observations[0].result
                    and "defense" in observations[1].result.lower()
                    and bool(observations[2].result)
                    and json.loads(observations[3].result).get("result") == 5)
    report = {"kind": "infrastructure smoke test, not benchmark evaluation", "external_model_calls": 0,
              "ready": record["passed"] and tools_ok,
              "tools_exercised": [name for name, _ in provider.script], "tool_errors": errors,
              "trace_dir": record["trace_dir"]}
    write_json(output / "smoke_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--output", type=Path, default=Path("runs/officeqa/pre_model_smoke"))
    args = parser.parse_args()
    if not preflight(docs_dir=args.docs_dir)["ready"]:
        parser.error("Preflight failed; run python -m benchmarks.officeqa.run --preflight")
    report = asyncio.run(run_smoke(args.docs_dir, args.output))
    print(json.dumps(report, indent=2))
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
