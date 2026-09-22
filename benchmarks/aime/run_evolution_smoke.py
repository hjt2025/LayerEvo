"""One-round evolution smoke test on the first ten pinned AIME problems."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from layerevo.core.model_config import ModelConfig
from layerevo.core.runtime import RuntimeConfig
from layerevo.evolution.driver import EvolutionConfig, EvolutionDriver
from layerevo.evolution.evaluator import TaskGroup
from layerevo.evolution.host import LocalHost
from layerevo.evolution.ledger import BudgetQuota
from layerevo.evolution.patch import EvolutionPatch
from layerevo.evolution.types import ComponentRef, EvolutionLayer
from layerevo.home import agent_home

from benchmarks.aime import load_aime_tasks, make_aime_runtime
from benchmarks.aime.evolution import AIMEBatchEvaluator


class CheckedPromptProposer:
    async def propose(self, bundle, layers, *, max_candidates=4):
        config = RuntimeConfig.from_yaml(bundle.runtime_config_yaml)
        checked_path = str(Path(__file__).parent / "prompts" / "aime_agent_checked.j2")
        for processor in config.processors:
            builder = processor.get("system_builder") or {}
            if builder.get("template_path"):
                if builder["template_path"] == checked_path:
                    return []
                builder["template_path"] = checked_path
                return [EvolutionPatch(
                    layer=EvolutionLayer.L1_COMPONENT,
                    operator_family="prompt_revision",
                    targets=(ComponentRef(kind="prompt_revision", key="aime_system_prompt"),),
                    diff={"runtime_config_yaml": config.to_yaml()},
                    hypothesis="Check arithmetic and constraints before answering",
                )]
        raise ValueError("AIME system prompt was not found in the runtime configuration")


async def main():
    tasks = load_aime_tasks(max_tasks=10)
    if len(tasks) != 10:
        raise ValueError(f"expected 10 AIME tasks; got {len(tasks)}")
    root = Path(tempfile.mkdtemp(prefix="layerevo-aime-evolution-"))
    model = ModelConfig.from_yaml_file(agent_home() / "model_config.yaml")
    model.main.max_tokens = 4096
    host = LocalHost(
        model,
        make_aime_runtime(logs_dir=str(root / "logs"), max_cost_usd=0.08),
        archive_root=root / "archive",
    )
    evaluator = AIMEBatchEvaluator(host, timeout_seconds=120, max_cost_usd=0.08)
    driver = EvolutionDriver(
        host,
        evaluator,
        groups=[TaskGroup(group_id="aime", tasks=tasks[:4])],
        select_tasks=tasks[4:7],
        gate_tasks=tasks[7:10],
        quota=BudgetQuota(total_usd=2.0, total_tokens=150_000, max_actions=30),
        config=EvolutionConfig(
            max_rounds=1, planner="beam", beam_width=1,
            probe_tasks=3, gate_tasks=3, min_improvement=0.01,
            regression_tolerance=0.0,
        ),
        proposer=CheckedPromptProposer(),
    )
    report = await driver.evolve()
    summary = {
        "root_version": report.root_version,
        "returned_version": report.returned_version,
        "exit_reason": report.exit_reason,
        "rounds": report.rounds,
        "spent": report.ledger_snapshot.get("spent"),
        "outcomes": [
            {"applied": o.applied, "accepted": o.accepted, "score_delta": o.score_delta,
             "cost_usd": o.cost_usd, "reason": o.reason}
            for o in report.outcomes
        ],
        "split_scores": {
            split: [{"task_id": t.task_id, "version": t.parent_version,
                     "score": t.score, "prediction": t.extras.get("prediction")}
                    for t in driver.evidence if t.split == split]
            for split in ("evolve", "select", "gate")
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    output = root / "summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "split_scores"}, indent=2))
    print("summary_path:", output)


if __name__ == "__main__":
    asyncio.run(main())
