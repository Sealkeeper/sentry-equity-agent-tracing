"""Pure-stdlib Stdio JSON-RPC 2.0 MCP Server for US equity research."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from .pipeline import PipelineOrchestrator
from .sec_edgar import TICKER_REGISTRY, SecEdgarClient, extract_recent_filings


PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "us-equity-research-mcp", "version": "0.1.0"}


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_company_filings",
        "description": "Retrieve recent SEC EDGAR filings (10-K / 10-Q) and archive links for a US equity ticker.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "US ticker symbol, e.g. AAPL, NVDA, MSFT, TSLA"},
                "form_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["10-K", "10-Q"],
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 25, "default": 8},
                "source": {"type": "string", "enum": ["snapshot", "live", "auto"], "default": "snapshot"},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "extract_financial_metrics",
        "description": "Execute the Prefect-style XBRL DAG pipeline to extract Revenue, Net Income, Diluted EPS, OCF, YoY growth, and anomaly alerts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "US ticker symbol, e.g. AAPL, NVDA, MSFT, TSLA"},
                "period_type": {"type": "string", "enum": ["annual", "quarter"], "default": "annual"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 12, "default": 4},
                "source": {"type": "string", "enum": ["snapshot", "live", "auto"], "default": "snapshot"},
                "simulate_transient_failures": {"type": "integer", "minimum": 0, "maximum": 3, "default": 0},
                "force_refresh": {"type": "boolean", "default": False},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "compare_peer_fundamentals",
        "description": "Compare latest fundamentals, net margins, and YoY growth across multiple US equity peers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["AAPL", "NVDA", "MSFT", "TSLA"],
                },
                "period_type": {"type": "string", "enum": ["annual", "quarter"], "default": "annual"},
                "metric": {
                    "type": "string",
                    "enum": ["revenue", "net_income", "eps_diluted", "operating_cash_flow", "net_margin_pct"],
                    "default": "revenue",
                },
                "source": {"type": "string", "enum": ["snapshot", "live", "auto"], "default": "snapshot"},
            },
        },
    },
    {
        "name": "inspect_pipeline_lineage",
        "description": "Inspect Prefect-style DAG run lineage, task retries, idempotency cache hits, and SHA-256 provenance.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Optional specific pipeline run_id"},
                "ticker": {"type": "string", "description": "Optional ticker filter"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
            },
        },
    },
]


class EquityResearchMCPServer:
    """Handles JSON-RPC 2.0 MCP requests over stdio or direct invocation."""

    def __init__(self, orchestrator: PipelineOrchestrator | None = None) -> None:
        self.orchestrator = orchestrator or PipelineOrchestrator()
        self.client: SecEdgarClient = self.orchestrator.client

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch a tool call by name and return structured JSON payload."""
        args = arguments or {}
        if name == "get_company_filings":
            ticker = str(args.get("ticker", "")).strip()
            if not ticker:
                raise ValueError("Missing required parameter 'ticker'.")
            form_types = args.get("form_types") or ["10-K", "10-Q"]
            limit = int(args.get("limit", 8))
            source = str(args.get("source", "snapshot"))
            meta = self.client.resolve_ticker(ticker)
            submissions, resolved_source = self.client.fetch_submissions(meta["ticker"], source=source)
            filings = extract_recent_filings(submissions, form_types=form_types, limit=limit)
            return {
                "ticker": meta["ticker"],
                "cik": meta["cik"],
                "company_name": submissions.get("name") or meta["name"],
                "fiscal_year_end": submissions.get("fiscalYearEnd"),
                "source": resolved_source,
                "count": len(filings),
                "filings": filings,
            }

        if name == "extract_financial_metrics":
            ticker = str(args.get("ticker", "")).strip()
            if not ticker:
                raise ValueError("Missing required parameter 'ticker'.")
            return self.orchestrator.run_equity_flow(
                ticker=ticker,
                period_type=str(args.get("period_type", "annual")),
                limit=int(args.get("limit", 4)),
                source=str(args.get("source", "snapshot")),
                simulate_transient_failures=int(args.get("simulate_transient_failures", 0)),
                force_refresh=bool(args.get("force_refresh", False)),
            )

        if name == "compare_peer_fundamentals":
            tickers = args.get("tickers") or list(TICKER_REGISTRY.keys())
            period_type = str(args.get("period_type", "annual"))
            metric = str(args.get("metric", "revenue"))
            source = str(args.get("source", "snapshot"))

            peers: list[dict[str, Any]] = []
            for sym in tickers:
                flow_res = self.orchestrator.run_equity_flow(
                    ticker=str(sym), period_type=period_type, limit=4, source=source
                )
                latest = flow_res["metrics"].get("latest") or {}
                yoy_map = latest.get("yoy") or {}
                peers.append(
                    {
                        "ticker": flow_res["ticker"],
                        "company_name": flow_res["company_name"],
                        "sector": flow_res["sector"],
                        "latest_period": latest.get("period_label"),
                        "period_end": latest.get("end"),
                        "revenue": latest.get("revenue"),
                        "net_income": latest.get("net_income"),
                        "eps_diluted": latest.get("eps_diluted"),
                        "operating_cash_flow": latest.get("operating_cash_flow"),
                        "net_margin_pct": latest.get("net_margin_pct"),
                        "revenue_yoy_pct": yoy_map.get("revenue_yoy_pct"),
                        "net_income_yoy_pct": yoy_map.get("net_income_yoy_pct"),
                        "alerts": flow_res["metrics"].get("alerts", []),
                        "run_id": flow_res["lineage"]["run_id"],
                        "cache_hit": flow_res["cache_hit"],
                    }
                )

            ranked = sorted(
                peers,
                key=lambda item: float(item.get(metric) or -1e18),
                reverse=True,
            )
            return {
                "period_type": period_type,
                "rank_by": metric,
                "peer_count": len(ranked),
                "ranking": ranked,
            }

        if name == "inspect_pipeline_lineage":
            return self.orchestrator.inspect_lineage(
                run_id=args.get("run_id"),
                ticker=args.get("ticker"),
                limit=int(args.get("limit", 10)),
            )

        raise KeyError(f"Unknown MCP tool '{name}'.")

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request dict; returns None for notifications."""
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing 'method'."},
            }

        # Notifications have no id and expect no JSON-RPC response.
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOL_DEFINITIONS},
            }

        if method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments") or {}
            if not tool_name:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: missing tool 'name'."},
                }
            try:
                payload = self.call_tool(str(tool_name), dict(tool_args))
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(payload, ensure_ascii=False, indent=2),
                            }
                        ],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except KeyError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(
        self, stdin: TextIO | None = None, stdout: TextIO | None = None
    ) -> None:
        """Serve newline-delimited JSON-RPC 2.0 messages over stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                response = self.handle_request(msg)
            except json.JSONDecodeError as exc:
                response = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            if response is not None:
                out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                out_stream.flush()
