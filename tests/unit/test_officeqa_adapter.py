import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.officeqa.calculator import calculate
from benchmarks.officeqa.evaluator import evaluate_answer, extract_answer
from benchmarks.officeqa.prepare_corpus import check_corpus, install_corpus
from benchmarks.officeqa.prepare_data import load_split
from benchmarks.officeqa.run import run_batch, run_question, summarize
from benchmarks.officeqa.runtime import make_officeqa_runtime
from benchmarks.officeqa.task import load_officeqa_questions
from benchmarks.officeqa.tools import _DOCS_ROOT, calculate_tool, glob_documents, grep_documents, read_document


def test_ripgrep_explicit_path_does_not_depend_on_interactive_path(tmp_path, monkeypatch):
    from benchmarks.officeqa.tools import ripgrep_binary
    binary = tmp_path / 'rg'
    binary.write_text('#!/bin/sh\nexit 0\n')
    binary.chmod(0o755)
    monkeypatch.setenv('PATH', '/nonexistent')
    monkeypatch.setenv('OFFICEQA_RG', str(binary))
    assert ripgrep_binary() == str(binary)
    binary.unlink()
    with pytest.raises(FileNotFoundError, match='OfficeQA requires'):
        ripgrep_binary()
from layerevo import RuntimeConfig
from layerevo.core.model_config import ModelConfig
from tests.fixtures.mock_provider import MockProvider


@pytest.fixture
def dataset(tmp_path):
    docs = tmp_path / "documents"
    docs.mkdir()
    name = "treasury_bulletin_2000_01.txt"
    content = "# Treasury Bulletin\nIncome: 2\nIncome: 3\n"
    (docs / name).write_text(content)
    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "test"):
        rows = [{"uid": uid, "question": "What is total income?", "answer": "5", "difficulty": "easy",
                 "source_files": json.dumps([name]), "tolerance": "0",
                 "source_file_sha256": json.dumps({name: hashlib.sha256(content.encode()).hexdigest()})}
                for uid in load_split()[split]]
        (data / f"{split}.json").write_text(json.dumps(rows))
    return data, docs, name


def test_loader_and_agent_task_do_not_expose_labels(dataset):
    data, _, _ = dataset
    questions = load_officeqa_questions("train", data)
    assert len(questions) == 74 and questions[0].tolerance == 0
    payload = dataclasses.asdict(questions[0].agent_task())
    assert "answer" not in payload
    assert "files" not in payload and "source_files" not in payload["metadata"]
    assert set(payload["metadata"]) == {"task_id", "task_source", "split"}
    with pytest.raises(ValueError):
        load_officeqa_questions("validation", data)


def test_loader_rejects_wrong_partition(dataset):
    data, _, _ = dataset
    rows = json.loads((data / "train.json").read_text())
    rows[0]["uid"] = load_split()["test"][0]
    (data / "train.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="pinned"):
        load_officeqa_questions("train", data)


def test_document_preflight_detects_corruption_and_missing(dataset):
    data, docs, name = dataset
    assert check_corpus(docs, data)["ready"]
    (docs / name).write_text("corrupt")
    assert check_corpus(docs, data)["hash_mismatches"] == [name]
    (docs / name).unlink()
    assert check_corpus(docs, data)["missing"] == [name]


def test_reject_untrusted_archive(tmp_path):
    archive = tmp_path / "bad.zip"
    archive.write_bytes(b"not the pinned archive")
    with pytest.raises(ValueError, match="checksum"):
        install_corpus(archive, tmp_path / "docs")


@pytest.mark.parametrize("expected,predicted,passed", [
    ("100", "<FINAL_ANSWER>100.9</FINAL_ANSWER>", True),
    ("100", "FINAL ANSWER: 102", False),
    ("0", "0.0001", False),
    ("March 1977", "April 1977", False),
    ("[1, 2, 3]", "[1, 2, 3]", True),
    ("[1, 2, 3]", "[3, 2, 1]", False),
    ("100", "100 or 200", False),
    ("100", "", False),
])
def test_official_scoring(expected, predicted, passed):
    assert evaluate_answer(predicted, expected).passed is passed


def test_last_final_answer_is_used():
    assert extract_answer("<FINAL_ANSWER>1</FINAL_ANSWER>\n<FINAL_ANSWER>2</FINAL_ANSWER>") == "2"


@pytest.mark.asyncio
async def test_tools_are_scoped_and_calculation_works(dataset, tmp_path):
    _, docs, name = dataset
    token = _DOCS_ROOT.set(docs)
    try:
        assert name in glob_documents.fn()
        assert "2: Income: 2" in read_document.fn(name, offset=2, limit=1)
        result = await grep_documents.fn("income")
        assert f"{name}:2:Income: 2" in result
        (docs / "leaked.json").write_text("Income: hidden-answer")
        assert "hidden-answer" not in await grep_documents.fn("Income", glob="*")
        with pytest.raises(ValueError):
            read_document.fn("../data/train.json")
        (docs / "treasury_bulletin_1999_01.txt").symlink_to(tmp_path / "outside.txt")
        with pytest.raises(ValueError):
            read_document.fn("treasury_bulletin_1999_01.txt")
        result = json.loads(await calculate_tool.fn("statistics.linear_regression([1,2,3], [3,5,7])"))
        assert result["result"] == [2.0, 1.0]
    finally:
        _DOCS_ROOT.reset(token)


@pytest.mark.parametrize("expression", ["open('/etc/passwd').read()", "__import__('os')", "math.__dict__", "(1).__class__"])
def test_calculator_rejects_file_and_introspection_access(expression):
    with pytest.raises(ValueError):
        calculate(expression)


def test_calculator_supports_numerical_work():
    assert calculate("sum(x*x for x in range(4))") == 14
    assert calculate("round((150/100)**(1/5)-1, 6)") == 0.084472


@pytest.mark.asyncio
async def test_runtime_roundtrip_tools_score_and_saved_artifacts(dataset, tmp_path):
    data, docs, name = dataset
    provider = MockProvider([
        {"tool_calls": [{"name": "Grep", "input": {"pattern": "Income"}}]},
        {"tool_calls": [{"name": "Read", "input": {"file_path": name}}]},
        {"tool_calls": [{"name": "Calculate", "input": {"expression": "2+3"}}]},
        "<FINAL_ANSWER>5</FINAL_ANSWER>",
    ])
    config = make_officeqa_runtime(docs, logs_dir=tmp_path / "logs", web_tools=False)
    config = RuntimeConfig.from_yaml(config.to_yaml())
    question = load_officeqa_questions("train", data)[0]
    record, result = await run_question(question, ModelConfig(main=provider), config, tmp_path / "run")
    assert record["passed"] and record["steps"] == 4
    assert result.eval_result.score == 1
    assert all(step.reward == 1 for step in result.trajectory.steps)
    assert list(Path(record["trace_dir"]).rglob("*_trace.jsonl"))
    path = tmp_path / "run" / "tasks" / question.uid
    assert (path / "result.json").is_file()
    records = json.loads((path / "training_records.json").read_text())
    assert records


@pytest.mark.asyncio
async def test_batch_resume_errors_and_heldout_export(dataset, tmp_path):
    data, docs, _ = dataset
    questions = load_officeqa_questions("test", data)[:2]
    provider = MockProvider(["<FINAL_ANSWER>5</FINAL_ANSWER>"])
    config = make_officeqa_runtime(docs, logs_dir=tmp_path / "logs", web_tools=False)
    output = tmp_path / "batch"
    model = ModelConfig(main=provider)
    summary = await run_batch(questions, model, config, output, concurrency=2, model_identity="mock")
    assert summary["passed"] == 2 and summary["complete"]
    calls = provider._call_count
    resumed = await run_batch(questions, model, config, output, resume=True, model_identity="mock")
    assert resumed == summary and provider._call_count == calls
    assert not list(output.rglob("training_records.json"))
    with pytest.raises(ValueError, match="Cannot resume"):
        await run_batch(questions, model, config, output, resume=True, model_identity="changed")
    with pytest.raises(ValueError, match="already exists"):
        await run_batch(questions, model, config, output)


def test_report_counts_runtime_errors_in_denominator():
    report = summarize([{"passed": True, "exit_reason": "done", "difficulty": "easy"},
                        {"passed": False, "exit_reason": "error", "difficulty": "hard"}], 3)
    assert report["accuracy"] == 0.5 and report["errors"] == 1
    assert report["pending"] == 1 and not report["complete"]


@pytest.mark.asyncio
async def test_evolution_bridge_with_versioned_host(dataset, tmp_path):
    from benchmarks.officeqa.evolution import OfficeQABatchEvaluator
    from layerevo.evolution.host import LocalHost

    data, docs, _ = dataset
    config = make_officeqa_runtime(docs, logs_dir=tmp_path / "logs", web_tools=False)
    model = ModelConfig(main=MockProvider(["<FINAL_ANSWER>5</FINAL_ANSWER>"]))
    host = LocalHost(model, config, archive_root=tmp_path / "archive")
    evaluator = OfficeQABatchEvaluator(host, output_dir=tmp_path / "evolution")
    tasks = load_officeqa_questions("train", data)[:1]
    traces = await evaluator.evaluate(host.snapshot(), tasks, split="train")
    assert traces[0].passed and traces[0].score == 1
    assert traces[0].split == "evolve" and traces[0].task_id == tasks[0].uid
    assert traces[0].trajectory_ref
    with pytest.raises(ValueError, match="partition"):
        await evaluator.evaluate(host.snapshot(), tasks, split="test")
    with pytest.raises(ValueError, match="validation"):
        await evaluator.evaluate(host.snapshot(), tasks, split="gate")


def test_skills_are_snapshotted_into_runtime(dataset, tmp_path):
    _, docs, _ = dataset
    skills = tmp_path / "skills" / "finance"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text("Check fiscal year versus calendar year.")
    before = make_officeqa_runtime(docs, skills_dir=skills.parent).to_yaml()
    assert "Check fiscal year" in before
    (skills / "SKILL.md").write_text("Use all 12 months for an annual sum.")
    after = make_officeqa_runtime(docs, skills_dir=skills.parent).to_yaml()
    assert before != after and "12 months" in after


@pytest.mark.asyncio
async def test_model_free_smoke_command(dataset, tmp_path):
    from benchmarks.officeqa.smoke import run_smoke

    _, docs, _ = dataset
    (docs / "treasury_bulletin_1941_01.txt").write_text("National defense: 123\n")
    report = await run_smoke(docs, tmp_path / "smoke")
    assert report["ready"] and report["external_model_calls"] == 0
    assert report["tools_exercised"] == ["Glob", "Grep", "Read", "Calculate"]
