# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""AgentBundle and BundleArchive — versioned agent snapshots (paper §6.2, §4.6).

An AgentBundle is a complete, runnable agent version: base model + adapters
(θ), component resources and their organization (the RuntimeConfig), state
policy and initial content, dependency versions, and recovery info.

The BundleArchive stores bundles content-addressed (sha256 of the canonical
runtime config + model binding, mirroring ``core.runtime._write_resolved_config``)
in a *tree*: every bundle records its parent, so search branches, revisits,
and abandoned lineages remain traceable (§3.2).  Temporarily-lower-scoring
branches may be retained (§4.6); deployment is decided independently by the
promotion gate, never by archive membership.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .patch import EvolutionPatch

if TYPE_CHECKING:
    from layerevo.core.model_config import ModelConfig
    from layerevo.core.runtime import RuntimeConfig


def bundle_version_id(
    config_yaml: str, model_desc: str, adapters: tuple[str, ...],
    resources: dict[str, str] | None = None,
) -> str:
    """Content-addressed version id including referenced resource contents."""
    h = hashlib.sha256()
    h.update(config_yaml.encode("utf-8"))
    h.update(b"\x00")
    h.update(model_desc.encode("utf-8"))
    for a in adapters:
        h.update(b"\x00")
        h.update(a.encode("utf-8"))
    if resources:
        h.update(b"\x00")
        h.update(json.dumps(resources, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


def _template_resources(processors: list) -> dict[str, str]:
    paths: set[str] = set()

    def visit(value):
        if isinstance(value, dict):
            path = value.get("template_path")
            if isinstance(path, str) and path:
                paths.add(path)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(processors)
    return {path: hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest()
            for path in sorted(paths)}


@dataclass(slots=True)
class AgentBundle:
    """One immutable agent version (§6.2)."""

    version: str
    parent_version: str = ""            # "" for the initial snapshot
    runtime_config_yaml: str = ""       # canonical RuntimeConfig YAML
    model_binding: dict[str, Any] = field(default_factory=dict)  # role -> model id
    adapter_paths: tuple[str, ...] = () # L3 artifacts (LoRA etc.)
    component_resources: dict[str, str] = field(default_factory=dict)  # path -> content hash
    state_policy: dict[str, Any] = field(default_factory=dict)
    dependency_versions: dict[str, str] = field(default_factory=dict)
    #: Provenance: patches applied along the parent -> this edge.
    patches: tuple[str, ...] = ()       # EvolutionPatch.patch_id list
    created_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    # Convenience accessors -------------------------------------------------

    @property
    def is_initial(self) -> bool:
        return self.parent_version == ""

    def lineage_key(self) -> str:
        return self.version

    def to_json(self) -> str:
        d = {
            "version": self.version,
            "parent_version": self.parent_version,
            "runtime_config_yaml": self.runtime_config_yaml,
            "model_binding": self.model_binding,
            "adapter_paths": list(self.adapter_paths),
            "component_resources": self.component_resources,
            "state_policy": self.state_policy,
            "dependency_versions": self.dependency_versions,
            "patches": list(self.patches),
            "created_at": self.created_at,
            "metadata": self.metadata,
        }
        return json.dumps(d, ensure_ascii=False, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "AgentBundle":
        d = json.loads(text)
        return cls(
            version=d["version"],
            parent_version=d.get("parent_version", ""),
            runtime_config_yaml=d.get("runtime_config_yaml", ""),
            model_binding=d.get("model_binding", {}),
            adapter_paths=tuple(d.get("adapter_paths", ())),
            component_resources=d.get("component_resources", {}),
            state_policy=d.get("state_policy", {}),
            dependency_versions=d.get("dependency_versions", {}),
            patches=tuple(d.get("patches", ())),
            created_at=d.get("created_at", 0.0),
            metadata=d.get("metadata", {}),
        )

    @classmethod
    def from_runtime(
        cls,
        runtime_config: "RuntimeConfig",
        model_config: "ModelConfig | None" = None,
        *,
        parent_version: str = "",
        patches: tuple[str, ...] = (),
        adapters: tuple[str, ...] = (),
    ) -> "AgentBundle":
        """Snapshot a live (RuntimeConfig, ModelConfig) pair into a bundle."""
        import time

        yaml_text = runtime_config.canonicalize().to_yaml()
        model_binding: dict[str, Any] = {}
        if model_config is not None:
            for role, provider in model_config.models.items():
                model_binding[role] = getattr(provider, "model", provider.__class__.__name__)
        resources = _template_resources(runtime_config.canonicalize().processors)
        version = bundle_version_id(yaml_text, json.dumps(model_binding, sort_keys=True),
                                    adapters, resources)
        return cls(
            version=version,
            parent_version=parent_version,
            runtime_config_yaml=yaml_text,
            model_binding=model_binding,
            adapter_paths=adapters,
            component_resources=resources,
            patches=patches,
            created_at=time.time(),
        )


@dataclass(slots=True)
class ArchiveEntry:
    """Node + edge bookkeeping: a bundle plus its search-time fate."""

    bundle: AgentBundle
    best_score: float | None = None      # best observed score on evolution-pool probes
    deployable: bool = False             # passed the promotion gate
    retained_branch: bool = True         # False once pruned from exploration
    notes: dict[str, Any] = field(default_factory=dict)


class BundleArchive:
    """On-disk tree of AgentBundles with lineage queries.

    Layout::

        {root}/
          bundles/{version}.json
          configs/{version}.yaml
          entries.json          # version -> {parent, deployable, retained, …}

    The archive never deletes history: abandoned branches stay on disk with
    their costs recorded (§3.2 — full search cost, not just the final path).
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "bundles").mkdir(parents=True, exist_ok=True)
        (self.root / "configs").mkdir(parents=True, exist_ok=True)
        self._index = self._load_index()

    # ── persistence ─────────────────────────────────────────────────────────

    def _load_index(self) -> dict[str, dict]:
        path = self.root / "entries.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def _save_index(self) -> None:
        (self.root / "entries.json").write_text(
            json.dumps(self._index, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    # ── operations ──────────────────────────────────────────────────────────

    def save(self, bundle: AgentBundle, *, best_score: float | None = None) -> AgentBundle:
        resource_dir = self.root / "resources"
        resource_dir.mkdir(parents=True, exist_ok=True)
        for path, digest in bundle.component_resources.items():
            destination = resource_dir / digest
            if not destination.exists():
                shutil.copyfile(Path(path).expanduser(), destination)
            if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise ValueError(f"archived resource hash mismatch: {path}")
        (self.root / "bundles" / f"{bundle.version}.json").write_text(
            bundle.to_json(), encoding="utf-8"
        )
        (self.root / "configs" / f"{bundle.version}.yaml").write_text(
            bundle.runtime_config_yaml, encoding="utf-8"
        )
        self._index[bundle.version] = {
            "parent": bundle.parent_version,
            "deployable": False,
            "retained": True,
            "best_score": best_score,
            "patches": list(bundle.patches),
        }
        self._save_index()
        return bundle

    def resource_path(self, digest: str) -> Path:
        path = self.root / "resources" / digest
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise FileNotFoundError(f"archived resource missing or corrupt: {digest}")
        return path

    def get(self, version: str) -> AgentBundle | None:
        path = self.root / "bundles" / f"{version}.json"
        if not path.exists():
            return None
        return AgentBundle.from_json(path.read_text(encoding="utf-8"))

    def exists(self, version: str) -> bool:
        return version in self._index

    def entry(self, version: str) -> ArchiveEntry | None:
        meta = self._index.get(version)
        if meta is None:
            return None
        bundle = self.get(version)
        if bundle is None:
            return None
        return ArchiveEntry(
            bundle=bundle,
            best_score=meta.get("best_score"),
            deployable=bool(meta.get("deployable")),
            retained_branch=bool(meta.get("retained", True)),
            notes=meta.get("notes", {}),
        )

    def mark(self, version: str, *, deployable: bool | None = None,
             retained: bool | None = None, best_score: float | None = None,
             notes: dict | None = None) -> None:
        meta = self._index.setdefault(
            version, {"parent": "", "deployable": False, "retained": True}
        )
        if deployable is not None:
            meta["deployable"] = deployable
        if retained is not None:
            meta["retained"] = retained
        if best_score is not None:
            meta["best_score"] = best_score
        if notes:
            meta.setdefault("notes", {}).update(notes)
        self._save_index()

    def children(self, version: str) -> list[str]:
        return [v for v, m in self._index.items() if m.get("parent") == version]

    def ancestors(self, version: str) -> list[str]:
        """Parent chain from ``version`` back to the initial snapshot."""
        chain: list[str] = []
        seen = {version}
        cur = self._index.get(version, {}).get("parent", "")
        while cur and cur not in seen:
            chain.append(cur)
            seen.add(cur)
            cur = self._index.get(cur, {}).get("parent", "")
        return chain

    def deployable_versions(self) -> list[str]:
        return [v for v, m in self._index.items() if m.get("deployable")]

    def best_deployable(self) -> str | None:
        """Highest-scoring deployable version ('' lineage → initial bundle)."""
        best_v, best_s = None, None
        for v, m in self._index.items():
            if not m.get("deployable"):
                continue
            s = m.get("best_score")
            if s is None:
                continue
            if best_s is None or s > best_s:
                best_v, best_s = v, s
        return best_v or next(iter(self._index), None)

    def all_versions(self) -> list[str]:
        return list(self._index)

    def stats(self) -> dict[str, Any]:
        return {
            "bundles": len(self._index),
            "deployable": sum(1 for m in self._index.values() if m.get("deployable")),
            "retained_branches": sum(1 for m in self._index.values() if m.get("retained")),
            "root": str(self.root),
        }

    def export_lineage(self, version: str) -> dict[str, Any]:
        """Full ancestor chain with patches per edge — the paper's '真实祖先链'."""
        chain = []
        cur = version
        while cur:
            bundle = self.get(cur)
            if bundle is None:
                break
            chain.append(
                {
                    "version": bundle.version,
                    "parent": bundle.parent_version,
                    "patches": list(bundle.patches),
                    "deployable": bool(self._index.get(cur, {}).get("deployable")),
                }
            )
            cur = bundle.parent_version
        return {"version": version, "chain": chain}
