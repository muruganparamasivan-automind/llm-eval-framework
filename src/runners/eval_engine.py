"""
LLM Eval Framework - Core Evaluation Engine
Orchestrates all metric evaluations for a given model and dataset.
"""

import json
import time
import uuid
from datetime import datetime
from typing import Optional
import anthropic
from src.metrics.faithfulness import FaithfulnessMetric
from src.metrics.hallucination import HallucinationMetric
from src.metrics.toxicity import ToxicityMetric
from src.metrics.relevance import RelevanceMetric
from src.metrics.latency import LatencyMetric
from src.metrics.cost import CostMetric
from src.utils.logger import get_logger

logger = get_logger(__name__)

AVAILABLE_METRICS = {
    "faithfulness": FaithfulnessMetric,
    "hallucination": HallucinationMetric,
    "toxicity": ToxicityMetric,
    "relevance": RelevanceMetric,
    "latency": LatencyMetric,
    "cost": CostMetric,
}


class EvalEngine:
    """
    Main evaluation engine. Runs a set of metrics against
    a model's responses to a dataset of prompts.
    """

    def __init__(
        self,
        model: str = "claude-opus-4-5",
        metrics: Optional[list[str]] = None,
        judge_model: str = "claude-haiku-4-5-20251001",
    ):
        self.model = model
        self.judge_model = judge_model
        self.client = anthropic.Anthropic()
        self.metrics = metrics or list(AVAILABLE_METRICS.keys())
        self._init_metrics()

    def _init_metrics(self):
        self.metric_instances = {}
        for name in self.metrics:
            if name in AVAILABLE_METRICS:
                self.metric_instances[name] = AVAILABLE_METRICS[name](judge_model=self.judge_model)
            else:
                logger.warning(f"Unknown metric: {name} — skipping")

    def evaluate_sample(self, prompt: str, context: Optional[str] = None,
                        ground_truth: Optional[str] = None, system: Optional[str] = None) -> dict:
        """
        Evaluate a single prompt. Returns per-metric scores + response metadata.
        """
        # Generate response from model under test
        messages = [{"role": "user", "content": prompt}]
        kwargs = {"model": self.model, "max_tokens": 1024, "messages": messages}
        if system:
            kwargs["system"] = system

        t0 = time.time()
        response = self.client.messages.create(**kwargs)
        latency_ms = round((time.time() - t0) * 1000)

        answer = response.content[0].text
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        # Run all metrics
        scores = {}
        for metric_name, metric in self.metric_instances.items():
            try:
                score = metric.score(
                    prompt=prompt,
                    response=answer,
                    context=context,
                    ground_truth=ground_truth,
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    model=self.model,
                )
                scores[metric_name] = score
            except Exception as e:
                logger.error(f"Metric {metric_name} failed: {e}")
                scores[metric_name] = {"score": None, "error": str(e)}

        return {
            "prompt": prompt,
            "response": answer,
            "context": context,
            "ground_truth": ground_truth,
            "scores": scores,
            "metadata": {
                "model": self.model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
            }
        }

    def evaluate_dataset(self, samples: list[dict], run_name: Optional[str] = None,
                         max_samples: Optional[int] = None) -> dict:
        """
        Evaluate a full dataset. Each sample: {prompt, context?, ground_truth?, system?}
        Returns full run report with per-sample results and aggregate metrics.
        """
        run_id = str(uuid.uuid4())[:8]
        run_name = run_name or f"eval-{self.model}-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"

        if max_samples:
            samples = samples[:max_samples]

        logger.info(f"Starting eval run [{run_id}]: {len(samples)} samples on {self.model}")
        logger.info(f"Metrics: {list(self.metric_instances.keys())}")

        results = []
        start_time = time.time()

        for i, sample in enumerate(samples):
            logger.info(f"  [{i+1}/{len(samples)}] {sample.get('prompt', '')[:60]}...")
            result = self.evaluate_sample(
                prompt=sample["prompt"],
                context=sample.get("context"),
                ground_truth=sample.get("ground_truth"),
                system=sample.get("system"),
            )
            result["sample_id"] = i
            results.append(result)

        elapsed = round(time.time() - start_time, 2)
        aggregate = self._aggregate(results)

        run = {
            "run_id": run_id,
            "run_name": run_name,
            "model": self.model,
            "judge_model": self.judge_model,
            "metrics_evaluated": list(self.metric_instances.keys()),
            "num_samples": len(results),
            "elapsed_seconds": elapsed,
            "timestamp": datetime.utcnow().isoformat(),
            "aggregate": aggregate,
            "results": results,
        }

        logger.info(f"Eval complete [{run_id}] in {elapsed}s")
        return run

    def _aggregate(self, results: list[dict]) -> dict:
        """Compute mean/min/max/p10/p90 for each metric across all samples."""
        metric_scores: dict[str, list[float]] = {}

        for result in results:
            for metric_name, score_data in result.get("scores", {}).items():
                val = score_data.get("score") if isinstance(score_data, dict) else score_data
                if val is not None:
                    metric_scores.setdefault(metric_name, []).append(float(val))

        aggregate = {}
        for metric_name, scores in metric_scores.items():
            if not scores:
                continue
            sorted_scores = sorted(scores)
            n = len(sorted_scores)
            aggregate[metric_name] = {
                "mean": round(sum(scores) / n, 4),
                "min": round(min(scores), 4),
                "max": round(max(scores), 4),
                "p10": round(sorted_scores[max(0, int(n * 0.1))], 4),
                "p90": round(sorted_scores[min(n - 1, int(n * 0.9))], 4),
                "count": n,
            }

        # Total cost & tokens
        total_input = sum(r["metadata"]["input_tokens"] for r in results)
        total_output = sum(r["metadata"]["output_tokens"] for r in results)
        aggregate["_total_input_tokens"] = total_input
        aggregate["_total_output_tokens"] = total_output
        aggregate["_total_tokens"] = total_input + total_output

        return aggregate
