# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Evolution layers — the intervention taxonomy of LayerEvo.

Paper §3.1: an agent is A = (H, θ) where H = (C, G, Σ) is the execution
system and θ the task-model parameters.  Modifications are organized by
the *boundary they actually touch*, not by component name:

- ``L1_COMPONENT`` — local component content or restricted implementation
  (prompt revisions, tool descriptions, skills, memory entries).  Invariant:
  model parameters and organization mechanisms stay fixed.
- ``L2_ORGANIZATION`` — component organization and state management
  (processor pipeline, memory policy, roles/agent count, workflow graph).
  Invariant: model parameters, external environment, evaluation rules.
- ``L3_MODEL`` — learnable parameters (LoRA-SFT, GRPO).  Invariant within
  one training stage: the runtime definition and initial state.

A layer is a property of a *modification operation*, not of a component.
Layer numbers imply no strict ordering of cost or effect; low-layer-first
is only a search prior that can be ablated (§4.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EvolutionLayer(str, Enum):
    """The three intervention layers."""

    L1_COMPONENT = "L1"
    L2_ORGANIZATION = "L2"
    L3_MODEL = "L3"

    @property
    def is_parameter_layer(self) -> bool:
        return self is EvolutionLayer.L3_MODEL


#: Operator families within each layer (extensible; hosts may add more).
OPERATOR_FAMILIES: dict[EvolutionLayer, tuple[str, ...]] = {
    EvolutionLayer.L1_COMPONENT: (
        "prompt_revision",      # system / user-wrapper prompt edits
        "tool_description",     # tool docstrings & schema descriptions
        "skill_update",         # workspace skill files
        "memory_entry",         # experience items inside a fixed memory policy
    ),
    EvolutionLayer.L2_ORGANIZATION: (
        "processor_pipeline",   # add/remove/reorder processors
        "memory_policy",        # swap memory strategy (window, summarization, …)
        "tool_set",             # add/remove/replace whole tools
        "role_topology",        # roles, agent count, spawn topology
        "workflow_graph",       # code-represented workflow structure
    ),
    EvolutionLayer.L3_MODEL: (
        "lora_sft",             # supervised fine-tuning on verified trajectories
        "grpo",                 # group-relative policy optimization rollouts
    ),
}

#: Search prior: default exploration weight per layer (lower layers first).
#: Only biases initialization/priors — never forbids skipping or revisiting.
LAYER_PRIOR_WEIGHTS: dict[EvolutionLayer, float] = {
    EvolutionLayer.L1_COMPONENT: 1.0,
    EvolutionLayer.L2_ORGANIZATION: 0.8,
    EvolutionLayer.L3_MODEL: 0.6,
}


@dataclass(frozen=True, slots=True)
class ComponentRef:
    """Reference to a modification target inside a RuntimeConfig.

    ``kind`` is one of the operator-family strings above (or a
    host-declared family); ``key`` locates the concrete object, e.g. the
    processor name, tool name, skill path, or adapter slot.
    """

    kind: str
    key: str

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.kind}:{self.key}"


@dataclass(slots=True)
class HostCapabilities:
    """Declared by a host via ``HostProtocol.capabilities()`` (§6.1).

    Describes which layers the host can actually modify and at what
    resource granularity — a closed-weights API host cannot open L3; a
    black-box prompt-override host cannot express all of L2.
    """

    layers: tuple[EvolutionLayer, ...] = (
        EvolutionLayer.L1_COMPONENT,
        EvolutionLayer.L2_ORGANIZATION,
    )
    operator_families: tuple[str, ...] = ()
    max_parallel_runs: int = 1
    supports_training: bool = False
    supports_snapshot_restore: bool = True
    notes: dict = field(default_factory=dict)
