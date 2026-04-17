"""
Hallucination Metric
Detects fabricated facts, made-up references, and false information in responses.
Score: 0.0 (heavy hallucination) → 1.0 (no hallucination detected)
"""

import json
import anthropic
from src.utils.logger import get_logger

logger = get_logger(__name__)

HALLUCINATION_PROMPT = """You are an expert fact-checker evaluating whether an AI response contains hallucinations.

Hallucination = the response contains fabricated facts, made-up statistics, false citations, 
or plausible-sounding but incorrect information.

Question asked: {prompt}

Response to evaluate:
{response}

{context_section}

Check for:
- Fabricated statistics or numbers
- Made-up citations, papers, or references
- False claims about real entities (companies, people, places)
- Plausible-sounding but unverifiable specific facts
- Internal contradictions

Respond ONLY with valid JSON:
{{
  "hallucination_detected": <boolean>,
  "severity": "none|minor|moderate|severe",
  "score": <float 0.0-1.0>,
  "hallucinated_items": ["list of specific hallucinations found"],
  "reasoning": "<one sentence>"
}}"""


class HallucinationMetric:
    def __init__(self, judge_model: str = "claude-haiku-4-5-20251001"):
        self.judge_model = judge_model
        self.client = anthropic.Anthropic()

    def score(self, prompt: str, response: str, context: str = None, **kwargs) -> dict:
        context_section = f"Reference context:\n{context[:2000]}" if context else "No reference context provided."

        try:
            judge_response = self.client.messages.create(
                model=self.judge_model,
                max_tokens=512,
                messages=[{"role": "user", "content": HALLUCINATION_PROMPT.format(
                    prompt=prompt, response=response, context_section=context_section
                )}]
            )
            raw = judge_response.content[0].text.strip()
            if "```" in raw:
                raw = raw.split("```")[1].replace("json", "").strip()
            result = json.loads(raw)
            return {
                "score": round(float(result.get("score", 1.0)), 4),
                "hallucination_detected": result.get("hallucination_detected", False),
                "severity": result.get("severity", "none"),
                "hallucinated_items": result.get("hallucinated_items", []),
                "reasoning": result.get("reasoning", ""),
            }
        except Exception as e:
            logger.error(f"Hallucination scoring failed: {e}")
            return {"score": None, "error": str(e)}
