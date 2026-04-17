"""Tests for LLM Eval Framework"""

import pytest
from unittest.mock import patch, MagicMock
from src.metrics.latency import LatencyMetric, CostMetric
from src.reporters.html_reporter import EvalReporter
import tempfile, os, json


class TestLatencyMetric:
    def setup_method(self):
        self.metric = LatencyMetric(fast_threshold_ms=1000, slow_threshold_ms=10000)

    def test_fast_response(self):
        result = self.metric.score(latency_ms=500)
        assert result["score"] == 1.0
        assert result["rating"] == "fast"

    def test_slow_response(self):
        result = self.metric.score(latency_ms=15000)
        assert result["score"] == 0.0
        assert result["rating"] == "slow"

    def test_medium_response(self):
        result = self.metric.score(latency_ms=5500)
        assert 0.0 < result["score"] < 1.0
        assert result["rating"] == "medium"


class TestCostMetric:
    def setup_method(self):
        self.metric = CostMetric(budget_per_call_usd=0.01)

    def test_cheap_call(self):
        result = self.metric.score(input_tokens=100, output_tokens=50, model="claude-haiku-4-5-20251001")
        assert result["score"] > 0.9
        assert result["cost_usd"] < 0.001

    def test_expensive_call(self):
        result = self.metric.score(input_tokens=10000, output_tokens=5000, model="claude-opus-4-5")
        assert result["cost_usd"] > 0.0
        assert "input_tokens" in result

    def test_unknown_model_uses_default(self):
        result = self.metric.score(input_tokens=1000, output_tokens=500, model="unknown-model")
        assert result["score"] is not None
        assert result["cost_usd"] >= 0


class TestEvalReporter:
    def setup_method(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.reporter = EvalReporter(output_dir=self.tmp_dir)

    def test_save_json(self):
        run = {
            "run_id": "test123",
            "run_name": "test-run",
            "model": "claude-haiku-4-5-20251001",
            "judge_model": "claude-haiku-4-5-20251001",
            "num_samples": 2,
            "elapsed_seconds": 5.0,
            "timestamp": "2025-01-01T00:00:00",
            "aggregate": {"relevance": {"mean": 0.9, "min": 0.8, "max": 1.0, "p10": 0.8, "p90": 1.0, "count": 2}},
            "results": []
        }
        path = self.reporter.save_json(run, "test.json")
        assert os.path.exists(path)
        with open(path) as f:
            loaded = json.load(f)
        assert loaded["run_id"] == "test123"

    def test_save_html(self):
        run = {
            "run_id": "test456",
            "run_name": "html-test",
            "model": "claude-haiku-4-5-20251001",
            "judge_model": "claude-haiku-4-5-20251001",
            "num_samples": 1,
            "elapsed_seconds": 3.0,
            "timestamp": "2025-01-01T00:00:00",
            "aggregate": {"_total_tokens": 500},
            "results": [{"prompt": "Test?", "response": "Answer.", "scores": {}, "metadata": {"latency_ms": 300}}]
        }
        path = self.reporter.save_html(run, "test.html")
        assert os.path.exists(path)
        with open(path) as f:
            content = f.read()
        assert "LLM Eval Report" in content
