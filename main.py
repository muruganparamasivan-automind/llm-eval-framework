#!/usr/bin/env python3
"""
LLM Eval Framework - CLI Runner
Run comprehensive LLM evaluations from the command line.

Usage:
    python main.py --model claude-opus-4-5 --dataset datasets/samples/qa_sample.json
    python main.py --model claude-haiku-4-5-20251001 --metrics faithfulness hallucination relevance
    python main.py --compare claude-opus-4-5 claude-haiku-4-5-20251001 --dataset datasets/samples/qa_sample.json
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.runners.eval_engine import EvalEngine, AVAILABLE_METRICS
from src.reporters.html_reporter import EvalReporter
from src.utils.logger import get_logger

logger = get_logger("cli")


def load_dataset(path: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("samples", [])


def run_eval(model: str, dataset: list[dict], metrics: list[str], run_name: str,
             max_samples: int = None) -> dict:
    engine = EvalEngine(model=model, metrics=metrics)
    return engine.evaluate_dataset(dataset, run_name=run_name, max_samples=max_samples)


def main():
    parser = argparse.ArgumentParser(
        description="LLM Eval Framework — Comprehensive LLM evaluation suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available metrics: {', '.join(AVAILABLE_METRICS.keys())}

Examples:
  python main.py --model claude-opus-4-5 --dataset datasets/samples/qa_sample.json
  python main.py --model claude-haiku-4-5-20251001 --metrics faithfulness hallucination --max-samples 10
  python main.py --compare claude-opus-4-5 claude-haiku-4-5-20251001 --dataset datasets/samples/qa_sample.json
        """
    )

    parser.add_argument("--model", "-m", default="claude-haiku-4-5-20251001", help="Model to evaluate")
    parser.add_argument("--dataset", "-d", default="datasets/samples/qa_sample.json",
                        help="Path to evaluation dataset JSON")
    parser.add_argument("--metrics", nargs="+", default=list(AVAILABLE_METRICS.keys()),
                        choices=list(AVAILABLE_METRICS.keys()), help="Metrics to run")
    parser.add_argument("--run-name", default=None, help="Name for this eval run")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of samples")
    parser.add_argument("--output-dir", default="reports", help="Directory for reports")
    parser.add_argument("--no-html", action="store_true", help="Skip HTML report generation")
    parser.add_argument("--compare", nargs="+", metavar="MODEL",
                        help="Compare multiple models side by side")

    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    reporter = EvalReporter(output_dir=args.output_dir)

    if args.compare:
        # Multi-model comparison mode
        models = args.compare
        print(f"\n{'='*65}")
        print(f"  MULTI-MODEL COMPARISON")
        print(f"  Models: {', '.join(models)}")
        print(f"  Dataset: {args.dataset} ({len(dataset)} samples)")
        print(f"{'='*65}\n")

        runs = {}
        for model in models:
            print(f"\n⚙️  Evaluating: {model}")
            run = run_eval(model, dataset, args.metrics,
                          run_name=f"compare-{model}", max_samples=args.max_samples)
            runs[model] = run
            reporter.print_summary(run)

        # Comparison table
        print(f"\n{'='*65}")
        print(f"  COMPARISON SUMMARY")
        print(f"{'='*65}")
        metrics = args.metrics
        print(f"  {'METRIC':<22} " + " ".join(f"{m[:16]:>18}" for m in models))
        print(f"  {'-'*60}")
        for metric in metrics:
            row = f"  {metric:<22}"
            for model in models:
                agg = runs[model].get("aggregate", {})
                mean = agg.get(metric, {}).get("mean", 0)
                row += f" {mean:>18.3f}"
            print(row)
        print(f"{'='*65}\n")

        # Save comparison JSON
        comparison_path = os.path.join(args.output_dir, "comparison.json")
        os.makedirs(args.output_dir, exist_ok=True)
        with open(comparison_path, "w") as f:
            json.dump({"models": models, "runs": runs}, f, indent=2, default=str)
        print(f"Comparison saved: {comparison_path}")

    else:
        # Single model eval
        print(f"\n⚙️  Evaluating: {args.model}")
        print(f"   Dataset : {args.dataset} ({len(dataset)} samples)")
        print(f"   Metrics : {', '.join(args.metrics)}\n")

        run = run_eval(args.model, dataset, args.metrics, args.run_name, args.max_samples)

        reporter.print_summary(run)

        json_path = reporter.save_json(run)
        print(f"JSON report: {json_path}")

        if not args.no_html:
            html_path = reporter.save_html(run)
            print(f"HTML report: {html_path}")


if __name__ == "__main__":
    main()
