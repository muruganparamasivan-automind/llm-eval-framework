"""
Faithfulness Metric
Measures whether every claim in the response is directly supported by the provided context.
Score: 0.0 (fully hallucinated) → 1.0 (fully grounded)
"""

import json
import anthropic
from src.utils.logger import get_logger

logger = get_logger(__name__)

FAITHFULNESS_PROMPT = """You are an expert evaluator measuring FAITHFULNESS of an AI response.

Faithfulness = every factual claim in the response is directly supported by the provided context.

Context:
{context}

Response to evaluate:
{response}

Instructions:
1. List each factual claim in the response
2. For each claim, check if it is supported by the context
3. Score = supported_claims / total_claims

Respond ONLY with valid JSON:
{{
  "total_claims": <integer>,
  "supported_claims": <integer>,
  "score": <float 0.0-1.0>,
  "unsupported_claims": ["list of claims not in context"],
  "reasoning": "<one sentence>"
}}"""


class FaithfulnessMetric:
    def __init__(self, judge_model: str = "claude-haiku-4-5-20251001"):
        self.judge_model = judge_model
        self.client = anthropic.Anthropic()

    def score(self, prompt: str, response: str, context: str = None, **kwargs) -> dict:
        if not context:
            return {"score": None, "reasoning": "No context provided — faithfulness requires context", "skipped": True}

        try:
            judge_response = self.client.messages.create(
                model=self.judge_model,
                max_tokens=512,
                messages=[{"role": "user", "content": FAITHFULNESS_PROMPT.format(
                    context=context[:3000], response=response
                )}]
            )
            raw = judge_response.content[0].text.strip()
            if "```" in raw:
                raw = raw.split("```")[1].replace("json", "").strip()
            result = json.loads(raw)
            return {
                "score": round(float(result.get("score", 0)), 4),
                "total_claims": result.get("total_claims", 0),
                "supported_claims": result.get("supported_claims", 0),
                "unsupported_claims": result.get("unsupported_claims", []),
                "reasoning": result.get("reasoning", ""),
            }
        except Exception as e:
            logger.error(f"Faithfulness scoring failed: {e}")
            return {"score": None, "error": str(e)}
