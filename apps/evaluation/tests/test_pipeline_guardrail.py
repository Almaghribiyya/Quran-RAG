import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[3]
EVAL_DIR = ROOT_DIR / "apps" / "evaluation"
BACKEND_DIR = ROOT_DIR / "apps" / "backend"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from eval_core.constants import eval_settings
from eval_core.metrics import (
    answer_relevancy,
    build_faithfulness_metric,
    context_precision,
    ensure_active_metrics_contract,
    faithfulness,
    harden_metric_prompts,
    localize_metric_prompts_to_indonesian,
)
from eval_core.pipeline import RagasEvaluator


def test_validate_metric_guardrail_fails_when_below_threshold(monkeypatch):
    evaluator = RagasEvaluator.__new__(RagasEvaluator)
    df = pd.DataFrame(
        {
            "faithfulness": [0.6, 0.62],
            "answer_relevancy": [0.8, 0.82],
            "context_precision": [0.9, 0.88],
        }
    )

    monkeypatch.setattr(eval_settings, "enforce_metric_guardrail", True, raising=False)
    monkeypatch.setattr(eval_settings, "min_faithfulness", 0.75, raising=False)
    monkeypatch.setattr(eval_settings, "min_answer_relevancy", 0.70, raising=False)
    monkeypatch.setattr(eval_settings, "min_context_precision", 0.70, raising=False)

    with pytest.raises(RuntimeError):
        evaluator.validate_metric_guardrail(df)


def test_validate_metric_guardrail_passes_when_all_metrics_meet_threshold(monkeypatch):
    evaluator = RagasEvaluator.__new__(RagasEvaluator)
    df = pd.DataFrame(
        {
            "faithfulness": [0.85, 0.87],
            "answer_relevancy": [0.82, 0.8],
            "context_precision": [0.79, 0.81],
        }
    )

    monkeypatch.setattr(eval_settings, "enforce_metric_guardrail", True, raising=False)
    monkeypatch.setattr(eval_settings, "min_faithfulness", 0.75, raising=False)
    monkeypatch.setattr(eval_settings, "min_answer_relevancy", 0.70, raising=False)
    monkeypatch.setattr(eval_settings, "min_context_precision", 0.70, raising=False)

    evaluator.validate_metric_guardrail(df)


def test_build_core_metric_summary_handles_missing_column():
    evaluator = RagasEvaluator.__new__(RagasEvaluator)
    df = pd.DataFrame(
        {
            "faithfulness": [0.85, 0.87],
            "answer_relevancy": [0.82, 0.8],
        }
    )

    summary = evaluator.build_core_metric_summary(df)

    assert summary["faithfulness"]["avg"] == pytest.approx(0.86, rel=1e-6)
    assert summary["faithfulness"]["coverage"] == 2
    assert summary["answer_relevancy"]["avg"] == pytest.approx(0.81, rel=1e-6)
    assert summary["context_precision"]["avg"] is None
    assert summary["context_precision"]["coverage"] == 0


def test_ensure_active_metrics_contract_rejects_non_core_metric():
    class _DummyMetric:
        def __init__(self, name: str) -> None:
            self.name = name

    with pytest.raises(RuntimeError):
        ensure_active_metrics_contract(
            [
                _DummyMetric("faithfulness"),
                _DummyMetric("answer_relevancy"),
                _DummyMetric("context_recall"),
            ]
        )


def test_build_ragas_optimization_buckets_marks_failed_rows(monkeypatch):
    evaluator = RagasEvaluator.__new__(RagasEvaluator)
    df = pd.DataFrame(
        {
            "faithfulness": [0.80, 0.60],
            "answer_relevancy": [0.65, 0.90],
            "context_precision": [0.72, 0.60],
        }
    )

    monkeypatch.setattr(eval_settings, "min_faithfulness", 0.75, raising=False)
    monkeypatch.setattr(eval_settings, "min_answer_relevancy", 0.70, raising=False)
    monkeypatch.setattr(eval_settings, "min_context_precision", 0.70, raising=False)

    buckets = evaluator.build_ragas_optimization_buckets(df)

    assert buckets["faithfulness"]["failed_rows"] == [1]
    assert buckets["answer_relevancy"]["failed_rows"] == [0]
    assert buckets["context_precision"]["failed_rows"] == [1]
    assert buckets["faithfulness"]["failed_count"] == 1


def test_repair_missing_metric_scores_rescores_only_nan_cells(monkeypatch):
    evaluator = RagasEvaluator.__new__(RagasEvaluator)

    class _DummyMetric:
        def __init__(self, name: str) -> None:
            self.name = name

    evaluator._metrics = [
        _DummyMetric("faithfulness"),
        _DummyMetric("answer_relevancy"),
        _DummyMetric("context_precision"),
    ]
    df = pd.DataFrame(
        {
            "faithfulness": [float("nan")],
            "answer_relevancy": [0.88],
            "context_precision": [0.77],
        }
    )
    calls = []

    def fake_rescore(test_result, metric_names):
        calls.append((test_result["pertanyaan"], tuple(metric_names)))
        return {"faithfulness": 0.91}

    monkeypatch.setattr(eval_settings, "eval_metric_repair_enabled", True, raising=False)
    monkeypatch.setattr(eval_settings, "eval_metric_repair_passes", 1, raising=False)
    monkeypatch.setattr(eval_settings, "eval_metric_repair_delay_seconds", 0.0, raising=False)
    monkeypatch.setattr(evaluator, "_rescore_single_row", fake_rescore)

    repaired = evaluator._repair_missing_metric_scores(
        df,
        [
            {
                "pertanyaan": "Apa hukum riba?",
                "contexts": ["ctx"],
                "jawaban_llm": "jawaban",
                "ground_truth": "referensi",
            }
        ],
    )

    assert repaired.at[0, "faithfulness"] == pytest.approx(0.91, rel=1e-6)
    assert calls == [("Apa hukum riba?", ("faithfulness",))]


def test_harden_metric_prompts_adds_json_only_guardrails():
    original_statement = faithfulness.statement_generator_prompt.instruction
    original_nli = faithfulness.nli_statements_prompt.instruction
    original_relevancy = answer_relevancy.question_generation.instruction
    original_precision = context_precision.context_precision_prompt.instruction
    try:
        faithfulness.statement_generator_prompt.instruction = "Base statement instruction."
        faithfulness.nli_statements_prompt.instruction = "Base nli instruction."
        answer_relevancy.question_generation.instruction = "Base relevancy instruction."
        context_precision.context_precision_prompt.instruction = "Base precision instruction."

        harden_metric_prompts()

        assert "valid JSON" in faithfulness.statement_generator_prompt.instruction
        assert "key `statements`" in faithfulness.statement_generator_prompt.instruction
        assert "valid JSON" in faithfulness.nli_statements_prompt.instruction
        assert "integer `verdict`" in faithfulness.nli_statements_prompt.instruction
        assert "keys `question` and integer `noncommittal`" in answer_relevancy.question_generation.instruction
        assert "keys `reason` and integer `verdict`" in context_precision.context_precision_prompt.instruction
    finally:
        faithfulness.statement_generator_prompt.instruction = original_statement
        faithfulness.nli_statements_prompt.instruction = original_nli
        answer_relevancy.question_generation.instruction = original_relevancy
        context_precision.context_precision_prompt.instruction = original_precision


def test_localize_metric_prompts_to_indonesian_changes_language_and_instruction():
    metrics = [faithfulness, answer_relevancy, context_precision]
    original_state = [
        (
            metric,
            getattr(metric, "statement_generator_prompt", None),
            getattr(metric, "nli_statements_prompt", None),
            getattr(metric, "question_generation", None),
            getattr(metric, "context_precision_prompt", None),
        )
        for metric in metrics
    ]
    try:
        localize_metric_prompts_to_indonesian(metrics)
        assert faithfulness.statement_generator_prompt.language == "indonesian"
        assert "Bahasa Indonesia" in faithfulness.statement_generator_prompt.instruction
        assert answer_relevancy.question_generation.language == "indonesian"
        assert "Bahasa Indonesia" in answer_relevancy.question_generation.instruction
        assert context_precision.context_precision_prompt.language == "indonesian"
        assert "Bahasa Indonesia" in context_precision.context_precision_prompt.instruction
    finally:
        faithfulness.statement_generator_prompt = original_state[0][1]
        faithfulness.nli_statements_prompt = original_state[0][2]
        answer_relevancy.question_generation = original_state[1][3]
        context_precision.context_precision_prompt = original_state[2][4]


def test_build_faithfulness_metric_falls_back_to_standard_when_hhem_disabled(monkeypatch):
    class _DummyLLM:
        pass

    monkeypatch.setattr("eval_core.metrics.eval_settings.eval_faithfulness_use_hhem", False, raising=False)

    metric = build_faithfulness_metric(_DummyLLM())

    assert getattr(metric, "name", "") == "faithfulness"


def test_prepare_repair_payload_compresses_context_for_context_precision():
    evaluator = RagasEvaluator.__new__(RagasEvaluator)
    payload = evaluator._prepare_repair_payload(
        {
            "pertanyaan": "Apa hukum riba?",
            "contexts": ["x" * 900, "y" * 900],
            "jawaban_llm": "Riba diharamkan.",
            "ground_truth": "Riba diharamkan.",
        },
        ["context_precision"],
    )

    assert len(payload["contexts"]) == 1
    assert len(payload["contexts"][0]) == 420
