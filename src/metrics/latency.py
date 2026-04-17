"""
Latency Metric - Measures response time and benchmarks against thresholds.
Score: 1.0 (fast) → 0.0 (very slow, above threshold)
"""


class LatencyMetric:
    def __init__(self, judge_model: str = None, fast_threshold_ms: int = 1000,
                 slow_threshold_ms: int = 10000):
        self.fast_threshold_ms = fast_threshold_ms
        self.slow_threshold_ms = slow_threshold_ms

    def score(self, latency_ms: int = 0, **kwargs) -> dict:
        if latency_ms <= self.fast_threshold_ms:
            score = 1.0
        elif latency_ms >= self.slow_threshold_ms:
            score = 0.0
        else:
            score = 1.0 - (latency_ms - self.fast_threshold_ms) / (self.slow_threshold_ms - self.fast_threshold_ms)

        return {
            "score": round(score, 4),
            "latency_ms": latency_ms,
            "latency_s": round(latency_ms / 1000, 2),
            "rating": "fast" if score >= 0.8 else ("medium" if score >= 0.4 else "slow"),
        }


"""
Cost Metric - Estimates USD cost per response based on token usage.
Score: 1.0 (very cheap) → 0.0 (expensive, above threshold)
"""

# Pricing per 1M tokens (update as models change)
MODEL_PRICING = {
    "claude-opus-4-5": {"input": 15.00, "output": 75.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    "gpt-4o": {"input": 5.00, "output": 15.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gemini-1.5-pro": {"input": 3.50, "output": 10.50},
    "default": {"input": 5.00, "output": 15.00},
}


class CostMetric:
    def __init__(self, judge_model: str = None, budget_per_call_usd: float = 0.01):
        self.budget_per_call_usd = budget_per_call_usd

    def score(self, input_tokens: int = 0, output_tokens: int = 0, model: str = "default", **kwargs) -> dict:
        pricing = MODEL_PRICING.get(model, MODEL_PRICING["default"])
        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        total_cost = input_cost + output_cost

        score = max(0.0, 1.0 - (total_cost / self.budget_per_call_usd))

        return {
            "score": round(score, 4),
            "cost_usd": round(total_cost, 6),
            "input_cost_usd": round(input_cost, 6),
            "output_cost_usd": round(output_cost, 6),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "model_pricing": pricing,
        }
