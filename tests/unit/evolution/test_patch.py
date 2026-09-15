"""EvolutionPatch and functional-contract tests (paper §6.2, §4.6)."""

from __future__ import annotations

import pytest

from layerevo.evolution.gates import ContractReport, default_contract
from layerevo.evolution.patch import EvolutionPatch, PatchOutcome
from layerevo.evolution.types import ComponentRef, EvolutionLayer


class TestEvolutionPatch:
    def test_defaults(self):
        patch = EvolutionPatch()
        assert patch.patch_id.startswith("patch-")
        assert patch.layer is EvolutionLayer.L1_COMPONENT
        assert patch.status() == "proposed"

    def test_unique_ids(self):
        assert EvolutionPatch().patch_id != EvolutionPatch().patch_id

    def test_with_status_fluent(self):
        patch = EvolutionPatch().with_status("validated")
        assert patch.status() == "validated"
        assert patch.diff["status"] == "validated"

    def test_touches_layers_single(self):
        patch = EvolutionPatch(layer=EvolutionLayer.L2_ORGANIZATION)
        assert patch.touches_layers() == (EvolutionLayer.L2_ORGANIZATION,)

    def test_touches_layers_compound(self):
        patch = EvolutionPatch(
            layer=EvolutionLayer.L1_COMPONENT,
            diff={"extra_layers": ["L3"]},
        )
        layers = patch.touches_layers()
        assert set(layers) == {EvolutionLayer.L1_COMPONENT, EvolutionLayer.L3_MODEL}

    def test_summary_mentions_family_and_hypothesis(self):
        patch = EvolutionPatch(
            layer=EvolutionLayer.L1_COMPONENT,
            operator_family="prompt_revision",
            targets=(ComponentRef(kind="prompt_revision", key="system_prompt"),),
            hypothesis="tighten output format",
        )
        s = patch.summary()
        assert "prompt_revision" in s
        assert "tighten output format" in s

    def test_patch_outcome_defaults(self):
        outcome = PatchOutcome(patch=EvolutionPatch())
        assert outcome.applied is False
        assert outcome.accepted is False
        assert outcome.retained is False
        assert outcome.score_delta is None


class TestDefaultContract:
    def _bundle(self):
        class _B:
            version = "v0"

        return _B()

    def test_ok_for_wellformed_l1_patch(self):
        patch = EvolutionPatch(
            layer=EvolutionLayer.L1_COMPONENT,
            targets=(ComponentRef(kind="prompt_revision", key="system"),),
        )
        report = default_contract(patch, self._bundle())
        assert isinstance(report, ContractReport)
        assert report.ok
        assert report.describe() == "contract OK"

    def test_rejects_patch_without_targets_or_artifact(self):
        patch = EvolutionPatch()
        report = default_contract(patch, self._bundle())
        assert not report.ok
        assert any("neither targets nor artifact" in v for v in report.violations)

    def test_rejects_l3_without_artifact(self):
        patch = EvolutionPatch(
            layer=EvolutionLayer.L3_MODEL,
            targets=(ComponentRef(kind="lora_sft", key="main"),),
        )
        report = default_contract(patch, self._bundle())
        assert not report.ok
        assert any("L3 patch without trained artifact" in v for v in report.violations)

    def test_accepts_l3_with_artifact(self):
        patch = EvolutionPatch(
            layer=EvolutionLayer.L3_MODEL,
            artifact_path="adapters/abc.safetensors",
        )
        assert default_contract(patch, self._bundle()).ok


class TestLayerTypes:
    def test_is_parameter_layer(self):
        assert EvolutionLayer.L3_MODEL.is_parameter_layer
        assert not EvolutionLayer.L1_COMPONENT.is_parameter_layer
        assert not EvolutionLayer.L2_ORGANIZATION.is_parameter_layer

    def test_layer_values(self):
        assert EvolutionLayer.L1_COMPONENT.value == "L1"
        assert EvolutionLayer.L2_ORGANIZATION.value == "L2"
        assert EvolutionLayer.L3_MODEL.value == "L3"

    def test_operator_families_cover_all_layers(self):
        from layerevo.evolution.types import OPERATOR_FAMILIES

        assert set(OPERATOR_FAMILIES) == set(EvolutionLayer)
        for layer, families in OPERATOR_FAMILIES.items():
            assert families, f"no operator families for {layer}"

    def test_component_ref_str(self):
        ref = ComponentRef(kind="tool_description", key="Bash")
        assert str(ref) == "tool_description:Bash"

    def test_prior_weights_favor_low_layers(self):
        from layerevo.evolution.types import LAYER_PRIOR_WEIGHTS

        assert (
            LAYER_PRIOR_WEIGHTS[EvolutionLayer.L1_COMPONENT]
            > LAYER_PRIOR_WEIGHTS[EvolutionLayer.L2_ORGANIZATION]
            > LAYER_PRIOR_WEIGHTS[EvolutionLayer.L3_MODEL]
        )