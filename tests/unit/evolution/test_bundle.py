"""AgentBundle and BundleArchive tests (paper §4.6, §6.2)."""

from __future__ import annotations

import pytest

from layerevo.core.runtime import RuntimeConfig
from layerevo.evolution.bundle import AgentBundle, BundleArchive, bundle_version_id
from layerevo.evolution.patch import EvolutionPatch


def _make_bundle(version="v1", parent="", yaml_text="processors: []\n"):
    return AgentBundle(
        version=version,
        parent_version=parent,
        runtime_config_yaml=yaml_text,
        model_binding={"main": "test-model"},
    )


class TestBundleVersionId:
    def test_deterministic(self):
        a = bundle_version_id("yaml", "model", ("adapter1",))
        b = bundle_version_id("yaml", "model", ("adapter1",))
        assert a == b

    def test_content_sensitivity(self):
        base = bundle_version_id("yaml", "model", ())
        assert bundle_version_id("yaml2", "model", ()) != base
        assert bundle_version_id("yaml", "model2", ()) != base
        assert bundle_version_id("yaml", "model", ("ad",)) != base

    def test_short_hex(self):
        vid = bundle_version_id("y", "m", ())
        assert len(vid) == 16
        int(vid, 16)  # hex


class TestAgentBundle:
    def test_initial_flag(self):
        assert _make_bundle().is_initial
        assert not _make_bundle(parent="v0").is_initial

    def test_json_round_trip(self):
        bundle = _make_bundle()
        bundle.patches = ("patch-1",)
        bundle.metadata = {"note": "cold start"}
        clone = AgentBundle.from_json(bundle.to_json())
        assert clone.version == bundle.version
        assert clone.runtime_config_yaml == bundle.runtime_config_yaml
        assert clone.model_binding == bundle.model_binding
        assert clone.patches == ("patch-1",)
        assert clone.metadata == {"note": "cold start"}

    def test_from_runtime_snapshots_config(self):
        cfg = RuntimeConfig()
        bundle = AgentBundle.from_runtime(cfg)
        assert bundle.is_initial
        assert "processors" in bundle.runtime_config_yaml
        # same config -> same content-addressed version
        assert AgentBundle.from_runtime(RuntimeConfig()).version == bundle.version


class TestBundleArchive:
    def test_save_and_get(self, tmp_path):
        archive = BundleArchive(tmp_path / "archive")
        bundle = _make_bundle()
        archive.save(bundle)
        assert archive.exists(bundle.version)
        loaded = archive.get(bundle.version)
        assert loaded is not None
        assert loaded.version == bundle.version
        assert archive.get("nonexistent") is None

    def test_persists_across_instances(self, tmp_path):
        root = tmp_path / "archive"
        archive = BundleArchive(root)
        archive.save(_make_bundle())
        # a fresh instance re-reads entries.json
        archive2 = BundleArchive(root)
        assert archive2.all_versions() == archive.all_versions()

    def test_lineage_queries(self, tmp_path):
        archive = BundleArchive(tmp_path / "archive")
        root = _make_bundle(version="root", parent="")
        child = _make_bundle(version="child", parent="root")
        grand = _make_bundle(version="grand", parent="child")
        for b in (root, child, grand):
            archive.save(b)
        assert archive.children("root") == ["child"]
        assert archive.children("child") == ["grand"]
        assert archive.ancestors("grand") == ["child", "root"]
        assert archive.ancestors("root") == []

    def test_ancestors_terminates_on_cycle(self, tmp_path):
        archive = BundleArchive(tmp_path / "archive")
        archive.save(_make_bundle(version="a", parent="b"))
        archive.save(_make_bundle(version="b", parent="a"))
        ancestors = archive.ancestors("a")
        assert set(ancestors) == {"b"}  # no infinite loop

    def test_mark_and_deployable(self, tmp_path):
        archive = BundleArchive(tmp_path / "archive")
        v0 = _make_bundle(version="v0")
        v1 = _make_bundle(version="v1", parent="v0")
        archive.save(v0, best_score=0.3)
        archive.save(v1, best_score=0.6)
        assert archive.deployable_versions() == []
        archive.mark("v1", deployable=True)
        assert archive.deployable_versions() == ["v1"]
        assert archive.best_deployable() == "v1"
        archive.mark("v0", deployable=True, best_score=0.9)
        assert archive.best_deployable() == "v0"  # highest score wins

    def test_best_deployable_falls_back_to_first(self, tmp_path):
        archive = BundleArchive(tmp_path / "archive")
        archive.save(_make_bundle(version="only"))
        assert archive.best_deployable() == "only"

    def test_entry_metadata(self, tmp_path):
        archive = BundleArchive(tmp_path / "archive")
        archive.save(_make_bundle(), best_score=0.5)
        archive.mark(archive.all_versions()[0], retained=False, notes={"why": "pruned"})
        entry = archive.entry(archive.all_versions()[0])
        assert entry is not None
        assert entry.best_score == 0.5
        assert entry.retained_branch is False
        assert entry.notes == {"why": "pruned"}

    def test_export_lineage(self, tmp_path):
        archive = BundleArchive(tmp_path / "archive")
        archive.save(_make_bundle(version="root"))
        child = _make_bundle(version="child", parent="root")
        child.patches = ("patch-abc",)
        archive.save(child)
        lineage = archive.export_lineage("child")
        assert lineage["version"] == "child"
        assert [n["version"] for n in lineage["chain"]] == ["child", "root"]
        assert lineage["chain"][0]["patches"] == ["patch-abc"]

    def test_stats(self, tmp_path):
        archive = BundleArchive(tmp_path / "archive")
        archive.save(_make_bundle())
        archive.mark(archive.all_versions()[0], deployable=True)
        stats = archive.stats()
        assert stats["bundles"] == 1
        assert stats["deployable"] == 1
        assert stats["retained_branches"] == 1