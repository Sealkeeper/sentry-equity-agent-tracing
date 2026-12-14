#!/usr/bin/env python3
"""Run Before vs. After US Equity Research Agent under real Sentry Agent Tracing.

Usage:
  1) Offline local verification (no Sentry account needed; writes real Span v2 envelopes
     to artifacts/before_after_telemetry.json):
       python run_before_after.py

  2) Live Sentry AI Agents Dashboard (free Sentry Developer plan):
       SENTRY_DSN="https://<key>@<org>.ingest.sentry.io/<project>" python run_before_after.py
       # PowerShell:
       $env:SENTRY_DSN="https://<key>@<org>.ingest.sentry.io/<project>"; python run_before_after.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from us_equity_research_mcp.sentry_agent import run_before_after_experiment  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Before vs. After Sentry AI Agent Tracing benchmark on SEC EDGAR XBRL filings."
    )
    parser.add_argument(
        "--output",
        default=str(ROOT_DIR / "artifacts" / "before_after_telemetry.json"),
        help="Path to save telemetry summary & captured Sentry Span v2 JSON.",
    )
    parser.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="Latency scale factor (1.0 = realistic waterfall timings; 0.05 = ultra-fast CI).",
    )
    args = parser.parse_args()

    result = run_before_after_experiment(time_scale=args.time_scale)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)

    b = result["before"]
    a = result["after"]
    d = result["deltas"]

    print("=" * 76)
    print(f"Sentry Agent Tracing Benchmark (sentry-sdk {result['sentry_sdk_version']}) | Mode: {result['mode']}")
    print("=" * 76)
    print(f"{'Metric':<34} | {'Before (v1)':>14} | {'After (v2)':>14} | {'Delta':>10}")
    print("-" * 76)
    print(f"{'Input Tokens (2-turn session)':<34} | {b['total_input_tokens']:>14,} | {a['total_input_tokens']:>14,} | {-d['input_token_reduction_pct']:>9.2f}%")
    print(f"{'Estimated LLM Cost (USD)':<34} | ${b['estimated_cost_usd']:>13.5f} | ${a['estimated_cost_usd']:>13.5f} | {-d['cost_reduction_pct']:>9.2f}%")
    print(f"{'End-to-End Duration (ms)':<34} | {b['total_duration_ms']:>14.1f} | {a['total_duration_ms']:>14.1f} | {-d['end_to_end_latency_reduction_pct']:>9.2f}%")
    print(f"{'Tool Span p95 Latency (ms)':<34} | {b['tool_p95_ms']:>14.1f} | {a['tool_p95_ms']:>14.1f} | {'--':>10}")
    print(f"{'Upstream SEC 503 Retries':<34} | {b['total_retries']:>14d} | {a['total_retries']:>14d} | {-d['retry_reduction_count']:>10d}")
    print(f"{'SHA-256 Cache Hits':<34} | {b['total_cache_hits']:>14d} | {a['total_cache_hits']:>14d} | {'+' + str(a['total_cache_hits']):>10}")
    print(f"{'Silent XBRL Null Revenue Rate':<34} | {b['silent_null_rate_pct']:>13.1f}% | {a['silent_null_rate_pct']:>13.1f}% | {'FIXED':>10}")
    print(f"{'10-Q YTD OCF Misattribution Rate':<34} | {b['ytd_misattribution_rate_pct']:>13.1f}% | {a['ytd_misattribution_rate_pct']:>13.1f}% | {'FIXED':>10}")
    print("-" * 76)
    print(f"Captured Sentry Span v2 count: {result['captured_span_count']}")
    print(f"Saved telemetry artifact: {out_path}")
    if result["mode"] == "live_sentry_dsn":
        print("Live traces flushed! Open Sentry -> Dashboards -> AI Agents (Overview / Models / Tools / Conversations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
