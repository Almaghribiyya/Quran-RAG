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
    context_precision,
    ensure_active_metrics_contract,
    faithfulness,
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


def test_validate_metric_guardrail_passes_when_metrics_meet_threshold(monkeypatch):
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
    df = pd.DataFrame({"faithfulness": [0.85, 0.87], "answer_relevancy": [0.82, 0.8]})
    summary = evaluator.build_core_metric_summary(df)

    assert summary["faithfulness"]["avg"] == pytest.approx(0.86, rel=1e-6)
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
