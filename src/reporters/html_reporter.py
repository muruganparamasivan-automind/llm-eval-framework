"""
Eval Reporter - Generates HTML dashboards and JSON reports from eval runs.
"""

import json
import os
from datetime import datetime
from src.utils.logger import get_logger

logger = get_logger(__name__)

SCORE_COLOR = lambda s: "#22c55e" if s >= 0.8 else ("#f59e0b" if s >= 0.6 else "#ef4444")
SCORE_LABEL = lambda s: "PASS" if s >= 0.8 else ("WARN" if s >= 0.6 else "FAIL")


class EvalReporter:
    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def save_json(self, run: dict, filename: str = None) -> str:
        filename = filename or f"eval_{run['run_id']}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        path = os.path.join(self.output_dir, filename)
        with open(path, "w") as f:
            json.dump(run, f, indent=2, default=str)
        logger.info(f"JSON report saved: {path}")
        return path

    def save_html(self, run: dict, filename: str = None) -> str:
        filename = filename or f"eval_{run['run_id']}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.html"
        path = os.path.join(self.output_dir, filename)
        html = self._build_html(run)
        with open(path, "w") as f:
            f.write(html)
        logger.info(f"HTML report saved: {path}")
        return path

    def print_summary(self, run: dict):
        agg = run.get("aggregate", {})
        print(f"\n{'='*65}")
        print(f"  EVAL RUN: {run.get('run_name', run.get('run_id', ''))}")
        print(f"  Model   : {run.get('model', '')}")
        print(f"  Samples : {run.get('num_samples', 0)}")
        print(f"  Duration: {run.get('elapsed_seconds', 0):.1f}s")
        print(f"{'='*65}")
        print(f"  {'METRIC':<22} {'MEAN':>8} {'MIN':>8} {'MAX':>8} {'STATUS':>8}")
        print(f"  {'-'*55}")

        metrics_to_show = [k for k in agg if not k.startswith("_")]
        for metric in metrics_to_show:
            stats = agg[metric]
            mean = stats.get("mean", 0)
            status = SCORE_LABEL(mean)
            print(f"  {metric:<22} {mean:>8.3f} {stats.get('min',0):>8.3f} {stats.get('max',0):>8.3f} {status:>8}")

        print(f"{'='*65}")
        total_tokens = agg.get("_total_tokens", 0)
        print(f"  Total tokens: {total_tokens:,}")
        print(f"{'='*65}\n")

    def _build_html(self, run: dict) -> str:
        agg = run.get("aggregate", {})
        metrics = [k for k in agg if not k.startswith("_")]

        metric_cards = ""
        for m in metrics:
            stats = agg[m]
            mean = stats.get("mean", 0)
            color = SCORE_COLOR(mean)
            label = SCORE_LABEL(mean)
            metric_cards += f"""
            <div class="metric-card">
                <div class="metric-name">{m.replace('_', ' ').title()}</div>
                <div class="metric-score" style="color:{color}">{mean:.3f}</div>
                <div class="metric-badge" style="background:{color}20;color:{color}">{label}</div>
                <div class="metric-range">P10: {stats.get('p10',0):.3f} | P90: {stats.get('p90',0):.3f}</div>
            </div>"""

        sample_rows = ""
        for i, result in enumerate(run.get("results", [])[:50]):
            scores_html = ""
            for m, s in result.get("scores", {}).items():
                val = s.get("score") if isinstance(s, dict) else s
                if val is not None:
                    color = SCORE_COLOR(float(val))
                    scores_html += f'<span class="score-pill" style="background:{color}20;color:{color}">{m}: {float(val):.2f}</span>'

            sample_rows += f"""
            <tr>
                <td>{i+1}</td>
                <td class="prompt-cell">{result.get('prompt','')[:100]}...</td>
                <td class="response-cell">{result.get('response','')[:120]}...</td>
                <td>{result.get('metadata',{}).get('latency_ms', 0)}ms</td>
                <td>{scores_html}</td>
            </tr>"""

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLM Eval Report — {run.get('run_name','')}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #f8fafc; color: #1e293b; }}
  .header {{ background: #1e293b; color: white; padding: 24px 32px; }}
  .header h1 {{ font-size: 22px; font-weight: 600; }}
  .header p {{ font-size: 13px; color: #94a3b8; margin-top: 4px; }}
  .container {{ max-width: 1100px; margin: 0 auto; padding: 24px 16px; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .meta-box {{ background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; text-align: center; }}
  .meta-label {{ font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: .05em; }}
  .meta-value {{ font-size: 20px; font-weight: 600; color: #1e293b; margin-top: 4px; }}
  .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 28px; }}
  .metric-card {{ background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; text-align: center; }}
  .metric-name {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: .05em; margin-bottom: 8px; }}
  .metric-score {{ font-size: 32px; font-weight: 700; }}
  .metric-badge {{ display: inline-block; font-size: 11px; font-weight: 600; padding: 2px 10px; border-radius: 99px; margin: 6px 0; }}
  .metric-range {{ font-size: 11px; color: #94a3b8; }}
  h2 {{ font-size: 16px; font-weight: 600; margin-bottom: 12px; color: #1e293b; }}
  table {{ width: 100%; border-collapse: collapse; background: white; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; font-size: 13px; }}
  th {{ background: #f1f5f9; padding: 10px 12px; text-align: left; font-weight: 500; color: #475569; border-bottom: 1px solid #e2e8f0; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid #f1f5f9; vertical-align: top; }}
  .prompt-cell {{ max-width: 220px; color: #475569; }}
  .response-cell {{ max-width: 260px; color: #475569; }}
  .score-pill {{ display: inline-block; font-size: 11px; font-weight: 500; padding: 2px 7px; border-radius: 99px; margin: 1px; }}
  .footer {{ text-align: center; font-size: 12px; color: #94a3b8; padding: 24px; }}
</style>
</head>
<body>
<div class="header">
  <h1>LLM Eval Report</h1>
  <p>{run.get('run_name','')} &nbsp;|&nbsp; Model: {run.get('model','')} &nbsp;|&nbsp; {run.get('timestamp','')}</p>
</div>
<div class="container">
  <div class="meta-grid">
    <div class="meta-box"><div class="meta-label">Samples</div><div class="meta-value">{run.get('num_samples',0)}</div></div>
    <div class="meta-box"><div class="meta-label">Duration</div><div class="meta-value">{run.get('elapsed_seconds',0):.1f}s</div></div>
    <div class="meta-box"><div class="meta-label">Total Tokens</div><div class="meta-value">{agg.get('_total_tokens',0):,}</div></div>
    <div class="meta-box"><div class="meta-label">Judge Model</div><div class="meta-value" style="font-size:12px">{run.get('judge_model','')}</div></div>
  </div>

  <h2>Metric Summary</h2>
  <div class="metrics-grid">{metric_cards}</div>

  <h2>Sample Results (first 50)</h2>
  <table>
    <thead><tr><th>#</th><th>Prompt</th><th>Response</th><th>Latency</th><th>Scores</th></tr></thead>
    <tbody>{sample_rows}</tbody>
  </table>
</div>
<div class="footer">Generated by LLM Eval Framework &nbsp;|&nbsp; github.com/muruganparamasivan-automind/llm-eval-framework</div>
</body></html>"""
