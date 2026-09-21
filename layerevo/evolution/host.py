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
    RuntimeConfig YAML; L3 patches reference adapter artifacts produced by
    the training bridge and are validated before activation.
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
        # An L3 artifact is only executable when a host-specific binder can
        # attach it to the serving/training backend (for example a vLLM LoRA
        # slot or a Transformers PEFT model).  Merely storing a path is not a
        # runnable parameter update, so do not advertise L3 otherwise.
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
        layers = [EvolutionLayer.L1_COMPONENT, EvolutionLayer.L2_ORGANIZATION]
        if self.adapter_binder is not None:
            layers.append(EvolutionLayer.L3_MODEL)
        for layer in layers:
            fams = OPERATOR_FAMILIES[layer]
            families.extend(fams)
        return HostCapabilities(
            layers=tuple(layers),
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

        cfg = RuntimeConfig.from_yaml(bundle.runtime_config_yaml)
        if bundle.adapter_paths:
            if self.adapter_binder is None:
                raise RuntimeError("bundle has L3 adapters but this host has no adapter_binder")
            return cfg, self.adapter_binder(self.model_config, bundle)
        return cfg, self.model_config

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
        caps = self.capabilities()
        if patch.layer not in caps.layers:
            violations.append(f"host does not support {patch.layer.value}")
        if patch.operator_family and patch.operator_family not in caps.operator_families:
            violations.append(f"unsupported operator family: {patch.operator_family}")
        return ContractReport(ok=not violations, violations=tuple(violations))

    def apply_to_snapshot(self, parent: AgentBundle, patch: EvolutionPatch) -> AgentBundle:
        """Build an isolated child bundle carrying the patch (§6.1).

        L1/L2: the patch ``diff`` is merged into the parent RuntimeConfig
        YAML (processor/tool/skill level edits).  L3: the trained artifact
        path is attached; the runtime side stays fixed within one training
        stage (§6.3).
        """
        from layerevo.core.runtime import RuntimeConfig

        child_cfg = RuntimeConfig.from_yaml(parent.runtime_config_yaml)
        adapters = list(parent.adapter_paths)
        if patch.layer.is_parameter_layer:
            if patch.artifact_path:
                adapters.append(patch.artifact_path)
        else:
            child_cfg = self._merge_runtime_diff(child_cfg, patch)

        canonical = child_cfg.canonicalize()
        child = AgentBundle.from_runtime(
            canonical,
            self.model_config,
            parent_version=parent.version,
            patches=parent.patches + (patch.patch_id,),
            adapters=tuple(adapters),
        )
        self.archive.save(child)
        return child

    def _merge_runtime_diff(self, cfg: "RuntimeConfig", patch: EvolutionPatch) -> "RuntimeConfig":
        """Apply an L1/L2 diff onto a RuntimeConfig.

        The diff format mirrors ``compute_changeset`` output from
        ``layerevo.evolver.agent``: ``processors`` / ``tools`` / ``templates``
        sections with add/remove/modify entries.  Unknown sections are
        recorded in bundle metadata for host-specific handling.
        """
        from layerevo.core.runtime import RuntimeConfig

        # MetaAgent emits a complete, validated config file.  This is the
        # authoritative L1/L2 candidate, not just evidence about a diff.
        config_path = patch.diff.get("config_path")
        if config_path:
            path = Path(config_path)
            if not path.is_file():
                raise FileNotFoundError(f"patch config_path does not exist: {path}")
            return RuntimeConfig.from_yaml_file(path).canonicalize()
        config_yaml = patch.diff.get("runtime_config_yaml")
        if config_yaml:
            return RuntimeConfig.from_yaml(str(config_yaml)).canonicalize()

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
