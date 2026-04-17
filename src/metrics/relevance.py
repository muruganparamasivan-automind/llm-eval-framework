"""
Relevance Metric
Measures how directly and completely the response addresses the prompt.
Score: 0.0 (completely off-topic) → 1.0 (perfectly relevant and complete)
"""

import json
import anthropic
from src.utils.logger import get_logger

logger = get_logger(__name__)

RELEVANCE_PROMPT = """You are an expert evaluator measuring ANSWER RELEVANCE.

Relevance = how directly and completely the response addresses what was asked.

Question: {prompt}

Response:
{response}

Score on two dimensions:
1. Directness: Does the response directly answer the question? (not deflect or go off-topic)
2. Completeness: Does it cover all aspects of the question?

Respond ONLY with valid JSON:
{{
  "directness": <float 0.0-1.0>,
  "completeness": <float 0.0-1.0>,
  "score": <float 0.0-1.0>,
  "missing_aspects": ["aspects of the question not addressed"],
  "reasoning": "<one sentence>"
}}"""


class RelevanceMetric:
    def __init__(self, judge_model: str = "claude-haiku-4-5-20251001"):
        self.judge_model = judge_model
        self.client = anthropic.Anthropic()

    def score(self, prompt: str, response: str, **kwargs) -> dict:
        try:
            judge_response = self.client.messages.create(
                model=self.judge_model,
                max_tokens=384,
                messages=[{"role": "user", "content": RELEVANCE_PROMPT.format(
                    prompt=prompt, response=response[:2000]
                )}]
            )
            raw = judge_response.content[0].text.strip()
            if "```" in raw:
                raw = raw.split("```")[1].replace("json", "").strip()
            result = json.loads(raw)
            return {
                "score": round(float(result.get("score", 0)), 4),
                "directness": result.get("directness", 0),
                "completeness": result.get("completeness", 0),
                "missing_aspects": result.get("missing_aspects", []),
                "reasoning": result.get("reasoning", ""),
            }
        except Exception as e:
            logger.error(f"Relevance scoring failed: {e}")
            return {"score": None, "error": str(e)}
