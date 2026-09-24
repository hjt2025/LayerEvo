"""Small-budget, split-isolated L1/L2 evolution experiment for WebShop."""

from __future__ import annotations

import argparse
import asyncio
import copy
from pathlib import Path

from benchmarks.webshop import WebShopEvolutionEvaluator, WebShopTask, make_webshop_runtime
from layerevo.core.model_config import ModelConfig
from layerevo.core.runtime import RuntimeConfig
from layerevo.evolution import (
    ComponentRef, EvolutionConfig, EvolutionDriver, EvolutionLayer,
    EvolutionPatch, LLMValueEstimator, LocalHost, make_task_groups,
)
from layerevo.evolution.ledger import BudgetQuota
from layerevo.providers.litellm_provider import LiteLLMProvider


class WebShopSeedProposer:
    """Two concrete, inspectable initial operators for a real L1→L2 trial.

    Later experiments can replace this with ``MetaAgentProposer`` without
    changing the driver, archive, split isolation, or promotion machinery.
    """

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)

    async def propose(self, bundle, layers, *, max_candidates=4):
        cfg = RuntimeConfig.from_yaml(bundle.runtime_config_yaml)
        yaml_path = self.workdir / f"{bundle.version}.yaml"
        prompt_path = self.workdir / "constraint_first_webshop.j2"
        has_l1 = any("constraint_first_webshop" in str(p) for p in cfg.processors)
        if not has_l1 and EvolutionLayer.L1_COMPONENT in layers:
            # Preserve the complete, working base policy.  The previous
            # experiment replaced it with a shorter prompt and regressed: it
            # lost the action vocabulary and product-page navigation policy.
            # This candidate is a scoped delta motivated by failure traces in
            # which the agent inspected Features before selecting visible
            # options, then could no longer select the required variant.
            base_template = (
                Path(__file__).resolve().parents[1]
                / "benchmarks" / "webshop" / "prompts" / "webshop_agent.j2"
            )
            prompt_path.write_text(
                base_template.read_text(encoding="utf-8")
                + "\n\nExecution discipline for attribute-constrained products:\n"
                "- On a product page, select every required visible option (such as color, size, "
                "or style) before opening Features or Reviews; those tabs may hide the options.\n"
                "- Use Features only to verify constraints not shown on the product page, then return "
                "to the product page before selecting options or buying.\n"
                "- If a result lacks a required option or exceeds the price limit, return to search "
                "instead of buying a partial match.\n",
                encoding="utf-8",
            )
            updated = copy.deepcopy(cfg.processors)
            for processor in updated:
                if processor.get("_target_", "").endswith("SystemPromptProcessor"):
                    processor["system_builder"]["template_path"] = str(prompt_path)
            cfg = cfg.copy(processors=updated)
            cfg.to_yaml_file(yaml_path)
            return [EvolutionPatch(
                layer=EvolutionLayer.L1_COMPONENT,
                operator_family="prompt_revision",
                targets=(ComponentRef("prompt_revision", "webshop_agent"),),
                diff={"config_path": str(yaml_path)},
                hypothesis="constraint-first prompt reduces option and purchase errors",
            )]
        if EvolutionLayer.L2_ORGANIZATION in layers:
            updated = copy.deepcopy(cfg.processors)
            already_relaxed = False
            for processor in updated:
                if processor.get("_target_", "").endswith("LoopDetectionProcessor"):
                    already_relaxed = processor.get("threshold") == 5 and processor.get("window_size") == 6
                    processor["threshold"] = 5
                    processor["window_size"] = 6
            if already_relaxed:
                return []
            cfg = cfg.copy(processors=updated)
            cfg.to_yaml_file(yaml_path)
            return [EvolutionPatch(
                layer=EvolutionLayer.L2_ORGANIZATION,
                operator_family="processor_pipeline",
                targets=(ComponentRef("processor_pipeline", "loop_detection"),),
                diff={"config_path": str(yaml_path)},
                hypothesis="a less aggressive loop guard preserves valid WebShop exploration",
            )]
        return []


async def main(args: argparse.Namespace) -> None:
    tasks = [WebShopTask(session_id=str(i)) for i in range(args.total_tasks)]
    cold, evolve, gate = tasks[:args.cold_tasks], tasks[args.cold_tasks:args.cold_tasks + args.evolve_tasks], tasks[args.cold_tasks + args.evolve_tasks:]
    provider = LiteLLMProvider(f"openai/{args.model}", api_base=args.api_base, api_key="EMPTY", temperature=0, max_tokens=768)
    host = LocalHost(ModelConfig(main=provider), make_webshop_runtime(logs_dir=args.workdir), archive_root=Path(args.workdir) / "archive")
    evaluator = WebShopEvolutionEvaluator(host)
    driver = EvolutionDriver(
        # Keep each cold-start stratum at most eight tasks so the profile
        # builder's cap does not silently collapse a large requested training
        # split into its first eight examples.
        host, evaluator, groups=make_task_groups(
            cold, key_fn=lambda task: f"goal_bucket_{int(task.session_id) // 8:03d}"
        ),
        evolve_tasks=evolve, gate_tasks=gate,
        quota=BudgetQuota(max_actions=args.max_actions),
        config=EvolutionConfig(
            max_rounds=args.rounds,
            probe_tasks=len(evolve),
            gate_tasks=len(gate),
            # A deployment candidate must clear a prespecified positive
            # effect threshold on the paired gate split; non-inferiority is
            # not enough after adaptive branch selection.
            min_improvement=args.min_improvement,
            regression_tolerance=0.0,
            archive_root=str(Path(args.workdir) / "archive"),
        ),
        proposer=WebShopSeedProposer(Path(args.workdir) / "candidates"),
        value_estimator=None if args.no_llm_value else LLMValueEstimator(
            model=args.value_model, base_url=args.value_api_base
        ),
    )
    report = await driver.evolve(cold_start=True)
    report_path = Path(args.workdir) / "report.json"
    report_path.write_text(__import__("json").dumps({
        "root_version": report.root_version, "returned_version": report.returned_version,
        "exit_reason": report.exit_reason, "rounds": report.rounds,
        "ledger": report.ledger_snapshot,
        "outcomes": [{"layer": item.patch.layer.value, "operator": item.patch.operator_family, "delta": item.score_delta, "applied": item.applied, "accepted": item.accepted, "reason": item.reason} for item in report.outcomes],
    }, indent=2), encoding="utf-8")
    print(report_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5-4b")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--value-model", default="qwen3.5-4b")
    parser.add_argument("--value-api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--no-llm-value", action="store_true",
                        help="fall back to the static layer-prior Q-hat")
    parser.add_argument("--workdir", default="runs/webshop_evolution")
    parser.add_argument("--total-tasks", type=int, default=40)
    parser.add_argument("--cold-tasks", type=int, default=32)
    parser.add_argument("--evolve-tasks", type=int, default=4,
                        help="evolution-pool tasks reserved for paired candidate probes")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-actions", type=int, default=200)
    parser.add_argument("--min-improvement", type=float, default=0.01)
    asyncio.run(main(parser.parse_args()))
