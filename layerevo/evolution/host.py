# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Host adaptation protocol (paper §6.1).

LayerEvo connects to an existing agent either as an embeddable library or
as a standalone control service.  The host owns the task loop and declares
what it can expose and modify:

=============  =====================================================
Interface      Responsibility
=============  =====================================================
capabilities   declare modifiable layers, objects, resource limits
snapshot       export a complete runnable version
run            execute tasks under a snapshot and record traces
validate_patch check patch boundary, dependencies, contract
apply_to_snapshot  build an isolated candidate from a parent
activate       atomically switch the deployed version
restore        roll back to a complete prior version
=============  =====================================================

Black-box prompt override only supports part of L1; open workflow/state
hooks are required for the corresponding L2; open weights and a training
interface are required for L3.  Plug-and-play reduces adaptation work —
it never means zero adaptation, nor identical capability across hosts.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Protocol, runtime_checkable

from .bundle import AgentBundle, BundleArchive
from .gates import ContractReport, default_contract
from .patch import EvolutionPatch
from .trace import EpisodeTrace, episode_trace_from_result
from .types import EvolutionLayer, HostCapabilities

if TYPE_CHECKING:
    from layerevo.core.model_config import ModelConfig
    from layerevo.core.runtime import BaseTask, RuntimeConfig

    from .ledger import BudgetLedger


@runtime_checkable
class HostProtocol(Protocol):
    """The minimal adaptation surface (§6.1)."""

    def capabilities(self) -> HostCapabilities: ...

    def snapshot(self) -> AgentBundle: ...

    async def run(
        self,
        bundle: AgentBundle,
        tasks: "list[BaseTask]",
        *,
        split: str = "evolve",
        seeds: "list[int] | None" = None,
    ) -> list[EpisodeTrace]: ...

    def validate_patch(self, patch: EvolutionPatch, bundle: AgentBundle) -> ContractReport: ...

    def apply_to_snapshot(self, parent: AgentBundle, patch: EvolutionPatch) -> AgentBundle: ...

    def activate(self, bundle: AgentBundle) -> None: ...

    def restore(self, version: str) -> AgentBundle: ...


class LocalHost:
    """Default host: an in-process LayerEvo runtime + on-disk archive.

    Wraps :class:`AgentRuntime.run` as the execution substrate and the
    :class:`BundleArchive` for versioning.  L1/L2 patches mutate the
    RuntimeConfig YAML.  Supplying ``adapter_binder`` makes L3 artifacts
    runnable: it receives the base model binding and an immutable bundle and
    returns the model configuration bound to that bundle's adapters.
    """

    def __init__(
        self,
        model_config: "ModelConfig",
        runtime_config: "RuntimeConfig",
        *,
        archive_root: str | Path = ".layerevo_evolutions",
        evaluator=None,
        adapter_binder: "Callable[[ModelConfig, AgentBundle], ModelConfig] | None" = None,
    ):
        from layerevo.core.runtime import RuntimeConfig as _RC

        if not isinstance(runtime_config, _RC):
            raise TypeError("runtime_config must be a RuntimeConfig")
        self.model_config = model_config
        self.initial_runtime_config = runtime_config.canonicalize()
        self.archive = BundleArchive(archive_root)
        self.evaluator = evaluator
        self.adapter_binder = adapter_binder
        self._active_version: str | None = None
        self._root_bundle = AgentBundle.from_runtime(
            self.initial_runtime_config, model_config
        )
        if not self.archive.exists(self._root_bundle.version):
            self.archive.save(self._root_bundle)

    # ── protocol ────────────────────────────────────────────────────────────

    def capabilities(self) -> HostCapabilities:
        from .types import OPERATOR_FAMILIES

        families: list[str] = []
        for layer, fams in OPERATOR_FAMILIES.items():
            if layer is EvolutionLayer.L3_MODEL and self.adapter_binder is None:
                continue
            families.extend(fams)
        return HostCapabilities(
            layers=(
                EvolutionLayer.L1_COMPONENT,
                EvolutionLayer.L2_ORGANIZATION,
                *((EvolutionLayer.L3_MODEL,) if self.adapter_binder is not None else ()),
            ),
            operator_families=tuple(families),
            supports_training=self.adapter_binder is not None,
            supports_snapshot_restore=True,
        )

    def snapshot(self) -> AgentBundle:
        return self._root_bundle

    def root_version(self) -> str:
        return self._root_bundle.version

    def active_version(self) -> str | None:
        return self._active_version or self._root_bundle.version

    def materialize(self, bundle: AgentBundle) -> tuple["RuntimeConfig", "ModelConfig"]:
        """Rebuild a runnable (RuntimeConfig, ModelConfig) from a bundle."""
        from layerevo.core.runtime import RuntimeConfig

        model = self.model_config
        if bundle.adapter_paths:
            if self.adapter_binder is None:
                raise NotImplementedError("LocalHost cannot load trained adapters")
            model = self.adapter_binder(self.model_config, bundle)
        cfg = RuntimeConfig.from_yaml(bundle.runtime_config_yaml)
        if bundle.component_resources:
            archived = {source: str(self.archive.resource_path(digest))
                        for source, digest in bundle.component_resources.items()}

            def restore_paths(value):
                if isinstance(value, dict):
                    if value.get("template_path") in archived:
                        value["template_path"] = archived[value["template_path"]]
                    for child in value.values():
                        restore_paths(child)
                elif isinstance(value, list):
                    for child in value:
                        restore_paths(child)

            restore_paths(cfg.processors)
        return cfg, model

    async def run(
        self,
        bundle: AgentBundle,
        tasks: "list[BaseTask]",
        *,
        split: str = "evolve",
        seeds: "list[int] | None" = None,
        ledger: "BudgetLedger | None" = None,
    ) -> list[EpisodeTrace]:
        """Execute tasks under ``bundle`` through the standard run loop."""
        cfg, model = self.materialize(bundle)
        runtime = model.agentic(cfg)
        traces: list[EpisodeTrace] = []
        for i, task in enumerate(tasks):
            if seeds is not None:
                task.metadata = {**task.metadata, "seed": seeds[i]}
            result = await runtime.run(task)
            traces.append(
                episode_trace_from_result(
                    result,
                    trace_id=f"{bundle.version[:8]}-{task.metadata.get('task_id', i)}-{i}",
                    task_id=str(task.metadata.get("task_id", i)),
                    task_source=str(task.metadata.get("task_source", "task")),
                    split=split,
                    parent_version=bundle.version,
                    seed=seeds[i] if seeds is not None else None,
                    model_versions=dict(bundle.model_binding),
                )
            )
        await runtime.cleanup()
        return traces

    def validate_patch(self, patch: EvolutionPatch, bundle: AgentBundle) -> ContractReport:
        report = default_contract(patch, bundle)
        violations = list(report.violations)
        if patch.layer.is_parameter_layer and self.adapter_binder is None:
            violations.append("LocalHost cannot run trained adapters")
        if patch.layer is EvolutionLayer.L1_COMPONENT:
            if "runtime_config_yaml" in patch.diff:
                from layerevo.core.runtime import RuntimeConfig

                before = RuntimeConfig.from_yaml(bundle.runtime_config_yaml)
                after = RuntimeConfig.from_yaml(patch.diff["runtime_config_yaml"])
                same_other_fields = (
                    before.copy(processors=after.processors).canonicalize().to_yaml()
                    == after.canonicalize().to_yaml()
                )
                same_pipeline = (
                    len(before.processors) == len(after.processors)
                    and all(a.get("_target_") == b.get("_target_")
                            for a, b in zip(before.processors, after.processors))
                )
                non_prompt_changed = any(
                    a != b and a.get("_target_", "").split(".")[-1] != "SystemPromptProcessor"
                    for a, b in zip(before.processors, after.processors)
                )
                if not same_other_fields or not same_pipeline or non_prompt_changed:
                    violations.append("L1 patch changes runtime organization")
            elif patch.diff.get("tools") or any(
                entry.get("target", "").split(".")[-1] != "SystemPromptProcessor"
                for entry in patch.diff.get("processors", ())
            ):
                violations.append("L1 patch changes a non-prompt processor")
        return ContractReport(ok=not violations, violations=tuple(violations))

    def apply_to_snapshot(self, parent: AgentBundle, patch: EvolutionPatch) -> AgentBundle:
        """Build an isolated child bundle carrying the patch (§6.1).

        L1/L2: the patch ``diff`` is merged into the parent RuntimeConfig
        YAML (processor/tool/skill level edits). L3 requires a host that can
        actually load the trained artifact.
        """
        from layerevo.core.runtime import RuntimeConfig

        adapters = list(parent.adapter_paths)
        if patch.layer.is_parameter_layer:
            if self.adapter_binder is None:
                raise NotImplementedError("LocalHost cannot run trained adapters")
            adapters.append(patch.artifact_path)
        child_cfg = RuntimeConfig.from_yaml(parent.runtime_config_yaml)
        child_cfg = self._merge_runtime_diff(child_cfg, patch)

        canonical = child_cfg.canonicalize()
        child = AgentBundle.from_runtime(
            canonical,
            self.model_config,
            parent_version=parent.version,
            patches=parent.patches + (patch.patch_id,),
            adapters=tuple(adapters),
        )
        if child.version == parent.version:
            raise ValueError("patch produced no runnable change")
        existing = self.archive.get(child.version)
        if existing is not None and existing.parent_version != parent.version:
            raise ValueError("candidate content already exists under a different parent")
        if existing is not None:
            return existing
        self.archive.save(child)
        return child

    def _merge_runtime_diff(self, cfg: "RuntimeConfig", patch: EvolutionPatch) -> "RuntimeConfig":
        """Apply an L1/L2 diff onto a RuntimeConfig.

        The diff format mirrors ``compute_changeset`` output from
        ``layerevo.evolver.agent``: ``processors`` / ``tools`` / ``templates``
        sections with add/remove/modify entries.  Unknown sections are
        recorded in bundle metadata for host-specific handling.
        """
        if "runtime_config_yaml" in patch.diff:
            from layerevo.core.runtime import RuntimeConfig

            return RuntimeConfig.from_yaml(patch.diff["runtime_config_yaml"])
        if "config_path" in patch.diff:
            from layerevo.core.runtime import RuntimeConfig

            return RuntimeConfig.from_yaml_file(Path(patch.diff["config_path"]))
        processors = patch.diff.get("processors") or []
        if processors:
            cfg = cfg.copy(processors=self._apply_processor_entries(cfg.processors, processors))
        tools = patch.diff.get("tools")
        if tools:
            cfg.tool_registry = tools if isinstance(tools, dict) else cfg.tool_registry
        return cfg

    @staticmethod
    def _apply_processor_entries(current: list[dict], entries: list[dict]) -> list[dict]:
        out = [dict(e) for e in current]
        for entry in entries:
            action = entry.get("action", "modify")
            target = entry.get("target", "")
            if action == "add":
                out.append({k: v for k, v in entry.items() if k not in ("action",)})
            elif action == "remove":
                out = [e for e in out if e.get("_target_", "") != target]
            else:  # modify kwargs in place
                for e in out:
                    if e.get("_target_", "") == target:
                        e.setdefault("kwargs", {}).update(entry.get("kwargs", {}))
        return out

    def activate(self, bundle: AgentBundle) -> None:
        if not self.archive.exists(bundle.version):
            self.archive.save(bundle)
        self.archive.mark(bundle.version, deployable=True)
        self._active_version = bundle.version

    def restore(self, version: str) -> AgentBundle:
        bundle = self.archive.get(version)
        if bundle is None:
            raise KeyError(f"unknown bundle version: {version}")
        self._active_version = version
        return bundle
