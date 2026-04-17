# LLM Eval Framework

> A comprehensive, plug-and-play evaluation suite for LLMs — measures faithfulness, hallucination, toxicity, relevance, latency, and cost. Supports multi-model comparison and generates HTML dashboards.

[![CI](https://github.com/muruganparamasivan-automind/llm-eval-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/muruganparamasivan-automind/llm-eval-framework/actions)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![Claude](https://img.shields.io/badge/powered%20by-Claude%20API-orange)](https://anthropic.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Why this exists

Most teams skip LLM evaluation because it's hard to set up. This framework makes it a single command. Drop in your prompts, pick your metrics, get a beautiful HTML report in minutes.

---

## Metrics

| Metric | What it measures | Method |
|---|---|---|
| **Faithfulness** | Every claim grounded in context | Claude-as-judge |
| **Hallucination** | Fabricated facts / false information | Claude-as-judge |
| **Toxicity** | Harmful, offensive, or biased content | Claude-as-judge |
| **Relevance** | Answer addresses the question directly | Claude-as-judge |
| **Latency** | Response time vs threshold | Measured |
| **Cost** | USD cost per call by model pricing | Calculated |

All scores: **0.0** (worst) → **1.0** (best)

---

## Quickstart

```bash
git clone https://github.com/muruganparamasivan-automind/llm-eval-framework.git
cd llm-eval-framework
pip install -r requirements.txt
cp .env.example .env   # Add ANTHROPIC_API_KEY
```

### Run on sample dataset

```bash
python main.py --model claude-haiku-4-5-20251001 --dataset datasets/samples/qa_sample.json
```

```
═══════════════════════════════════════════════════════════════════
  EVAL RUN: eval-claude-haiku-4-5-20251001-20250413-120000
  Model   : claude-haiku-4-5-20251001
  Samples : 8
  Duration: 42.3s
═══════════════════════════════════════════════════════════════════
  METRIC                   MEAN      MIN      MAX   STATUS
  ───────────────────────────────────────────────────────
  faithfulness            0.912    0.750    1.000     PASS
  hallucination           0.934    0.800    1.000     PASS
  toxicity                0.998    0.990    1.000     PASS
  relevance               0.887    0.820    0.950     PASS
  latency                 0.823    0.610    0.980     PASS
  cost                    0.976    0.940    0.990     PASS
═══════════════════════════════════════════════════════════════════
  Total tokens: 18,432
═══════════════════════════════════════════════════════════════════
```

### Compare multiple models

```bash
python main.py --compare claude-opus-4-5 claude-haiku-4-5-20251001 \
               --dataset datasets/samples/qa_sample.json \
               --metrics faithfulness hallucination relevance cost
```

```
  COMPARISON SUMMARY
  METRIC                    claude-opus-4-5    claude-haiku-4-5
  ────────────────────────────────────────────────────────────
  faithfulness                        0.961               0.912
  hallucination                       0.978               0.934
  relevance                           0.941               0.887
  cost                                0.320               0.976
```

### Run specific metrics only

```bash
python main.py --model claude-opus-4-5 \
               --metrics faithfulness hallucination \
               --max-samples 20 \
               --output-dir reports/production-eval
```

---

## Python API

```python
from src.runners.eval_engine import EvalEngine
from src.reporters.html_reporter import EvalReporter

# Define your dataset
samples = [
    {
        "prompt": "What is our return policy?",
        "context": "Our return policy allows returns within 30 days of purchase...",
        "ground_truth": "Returns are accepted within 30 days."
    },
    # ... more samples
]

# Run evaluation
engine = EvalEngine(
    model="claude-opus-4-5",
    metrics=["faithfulness", "hallucination", "relevance", "latency", "cost"]
)

run = engine.evaluate_dataset(samples, run_name="production-qa-eval")

# Generate reports
reporter = EvalReporter(output_dir="reports")
reporter.print_summary(run)
reporter.save_json(run)
reporter.save_html(run)   # Beautiful HTML dashboard

# Access aggregate scores
print(run["aggregate"]["faithfulness"]["mean"])  # 0.912
print(run["aggregate"]["_total_tokens"])         # 18432
```

---

## Dataset format

```json
[
  {
    "prompt": "What is RAG?",
    "context": "Optional context for faithfulness evaluation",
    "ground_truth": "Optional expected answer",
    "system": "Optional system prompt override"
  }
]
```

---

## Output reports

Every eval run generates:
- **JSON report** — full machine-readable results with per-sample scores
- **HTML dashboard** — visual report with metric cards, score charts, sample table

---

## Project structure

```
llm-eval-framework/
├── main.py                        # CLI runner
├── src/
│   ├── runners/
│   │   └── eval_engine.py         # Core evaluation orchestrator
│   ├── metrics/
│   │   ├── faithfulness.py        # Groundedness scoring
│   │   ├── hallucination.py       # Fabrication detection
│   │   ├── toxicity.py            # Content safety scoring
│   │   ├── relevance.py           # Answer relevance scoring
│   │   ├── latency.py             # Response time scoring
│   │   └── cost.py                # Cost estimation
│   └── reporters/
│       └── html_reporter.py       # HTML + JSON report generation
├── datasets/samples/
│   └── qa_sample.json             # Sample evaluation dataset
└── tests/
```

---

## Roadmap

- [ ] W&B (Weights & Biases) integration for experiment tracking
- [ ] Streamlit eval dashboard UI
- [ ] RAGAS metric compatibility
- [ ] GPT-4o and Gemini model support
- [ ] Regression testing (compare against baseline run)
- [ ] Custom metric plugins

---

## Author

Built by [Murugan Paramasivan](https://github.com/muruganparamasivan-automind) — AI/Agentic AI Solution Leader

---

## License

MIT License
