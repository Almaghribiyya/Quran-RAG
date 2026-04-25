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
from eval_core.metrics import ensure_active_metrics_contract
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
