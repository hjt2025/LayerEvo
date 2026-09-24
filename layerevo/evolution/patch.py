# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""EvolutionPatch — one registered modification operation (paper §6.2).

A patch carries *what* changed, *why* (the hypothesis), *on what evidence*,
under which preconditions and resource cap, and how it should be validated.
Patches are the edges of the search tree: applying a patch to a parent
AgentBundle yields a child candidate in an isolated workspace.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .types import ComponentRef, EvolutionLayer

if TYPE_CHECKING:
    from .trace import EpisodeTrace


def _new_patch_id() -> str:
    return f"patch-{uuid.uuid4().hex[:12]}"


@dataclass(slots=True)
class EvolutionPatch:
    """A single cross-layer modification proposal (§6.2)."""

    patch_id: str = field(default_factory=_new_patch_id)
    layer: EvolutionLayer = EvolutionLayer.L1_COMPONENT
    operator_family: str = "prompt_revision"
    targets: tuple[ComponentRef, ...] = ()
    #: Concrete change: for L1/L2 a ``RuntimeConfig``-level diff or a path to
    #: generated artifacts; for L3 the path to a trained adapter artifact.
    diff: dict[str, Any] = field(default_factory=dict)
    artifact_path: str = ""
    #: Human- and model-readable statement of the intended effect.
    hypothesis: str = ""
    hypothesis_id: str = ""
    evidence: "tuple[EpisodeTrace, ...]" = ()
    preconditions: dict[str, Any] = field(default_factory=dict)
    #: Hard resource ceiling for executing + evaluating this patch (§4.3).
    resource_cap_usd: float | None = None
    #: How promotion of this patch should be validated (§4.6).
    validation_plan: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    # ── bookkeeping ────────────────────────────────────────────────────────

    def touches_layers(self) -> tuple[EvolutionLayer, ...]:
        """All layers actually touched — compound patches register every face."""
        layers = {self.layer}
        for extra in self.diff.get("extra_layers", ()):  # compound ops
            layers.add(EvolutionLayer(extra))
        return tuple(layers)

    def status(self) -> str:
        return str(self.diff.get("status", "proposed"))

    def with_status(self, status: str) -> "EvolutionPatch":
        self.diff["status"] = status
        return self

    def summary(self) -> str:
        tgt = ", ".join(str(t) for t in self.targets) or "-"
        return f"[{self.layer.value}/{self.operator_family}] {tgt}: {self.hypothesis[:120]}"


@dataclass(slots=True)
class PatchOutcome:
    """Result of executing one patch against a parent bundle."""

    patch: EvolutionPatch
    child_version: str = ""
    applied: bool = False
    #: Probe / evaluation delta on the evolution pool (may be None when the
    #: patch failed before evaluation).
    score_delta: float | None = None
    #: 95% half-width of the paired delta's confidence interval (None when
    #: unmeasured).  Uncertainty from the probe enters the record, not just
    #: the mean (§4.3).
    score_half_width: float | None = None
    cost_usd: float = 0.0
    accepted: bool = False   # promoted to the deployable lineage
    retained: bool = False   # kept in the archive as a branch point (§4.6)
    reason: str = ""
