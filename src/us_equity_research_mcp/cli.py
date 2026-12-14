"""CLI entrypoint for running pipelines, exporting static dashboard bundles, and serving MCP."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .mcp_server import TOOL_DEFINITIONS, EquityResearchMCPServer
from .pipeline import PipelineOrchestrator
from .sec_edgar import TICKER_REGISTRY


def build_dashboard_bundle(source: str = "snapshot") -> dict[str, Any]:
    """Run real pipelines across all tickers to generate the GitHub Pages JSON bundle."""
    with tempfile.TemporaryDirectory() as tmp_runs:
        orchestrator = PipelineOrchestrator(runs_dir=tmp_runs, retry_delay_sec=0.01)
        server = EquityResearchMCPServer(orchestrator=orchestrator)

        equities: dict[str, Any] = {}
        for ticker in TICKER_REGISTRY:
            annual = orchestrator.run_equity_flow(
                ticker=ticker, period_type="annual", limit=4, source=source
            )
            quarterly = orchestrator.run_equity_flow(
                ticker=ticker, period_type="quarter", limit=6, source=source
            )
            filings = server.call_tool(
                "get_company_filings", {"ticker": ticker, "limit": 8, "source": source}
            )
            equities[ticker] = {
                "ticker": ticker,
                "company_name": annual["company_name"],
                "sector": annual["sector"],
                "cik": annual["cik"],
                "fiscal_year_end": filings.get("fiscal_year_end"),
                "annual": annual["metrics"],
                "quarter": quarterly["metrics"],
                "filings": filings["filings"],
            }

        # Demonstrate retry recovery + idempotency cache hit in the exported lineage log.
        orchestrator.run_equity_flow(
            ticker="NVDA",
            period_type="annual",
            limit=4,
            source=source,
            simulate_transient_failures=1,
            force_refresh=True,
        )
        orchestrator.run_equity_flow(
            ticker="AAPL",
            period_type="annual",
            limit=4,
            source=source,
        )

        peer_annual = server.call_tool(
            "compare_peer_fundamentals",
            {"tickers": list(TICKER_REGISTRY.keys()), "period_type": "annual", "metric": "revenue", "source": source},
        )
        peer_quarter = server.call_tool(
            "compare_peer_fundamentals",
            {"tickers": list(TICKER_REGISTRY.keys()), "period_type": "quarter", "metric": "revenue", "source": source},
        )
        lineage = orchestrator.inspect_lineage(limit=12)

        return {
            "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "source_mode": source,
            "tickers": list(TICKER_REGISTRY.keys()),
            "tools": TOOL_DEFINITIONS,
            "equities": equities,
            "peer_comparison": {
                "annual": peer_annual,
                "quarter": peer_quarter,
            },
            "lineage": lineage,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="us-equity-research-mcp",
        description="SEC EDGAR Prefect-style Pipeline & Stdio MCP Server",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run equity research DAG for a ticker")
    run_p.add_argument("--ticker", required=True, help="Ticker symbol (AAPL, NVDA, MSFT, TSLA)")
    run_p.add_argument("--period", choices=["annual", "quarter"], default="annual")
    run_p.add_argument("--limit", type=int, default=4)
    run_p.add_argument("--source", choices=["snapshot", "live", "auto"], default="snapshot")
    run_p.add_argument("--simulate-failures", type=int, default=0)

    subparsers.add_parser("serve", help="Start Stdio JSON-RPC 2.0 MCP Server")

    export_p = subparsers.add_parser("export-dashboard-data", help="Export static dashboard JSON bundle")
    export_p.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[2] / "docs" / "data" / "dashboard_bundle.json"),
    )
    export_p.add_argument("--source", choices=["snapshot", "live", "auto"], default="snapshot")

    args = parser.parse_args(argv)
    if args.command == "serve":
        EquityResearchMCPServer().serve_stdio()
        return 0

    if args.command == "run":
        orch = PipelineOrchestrator()
        res = orch.run_equity_flow(
            ticker=args.ticker,
            period_type=args.period,
            limit=args.limit,
            source=args.source,
            simulate_transient_failures=args.simulate_failures,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "export-dashboard-data":
        bundle = build_dashboard_bundle(source=args.source)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(bundle, handle, indent=2, ensure_ascii=False)
        print(f"Exported dashboard bundle to {out_path} ({len(bundle['equities'])} equities, {lineage_count(bundle)} runs)")
        return 0

    return 1


def lineage_count(bundle: dict[str, Any]) -> int:
    return len(bundle.get("lineage", {}).get("runs", []))


if __name__ == "__main__":
    raise SystemExit(main())
