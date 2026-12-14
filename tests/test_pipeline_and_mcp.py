"""Comprehensive unit and stdio MCP integration tests."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from us_equity_research_mcp.mcp_server import EquityResearchMCPServer  # noqa: E402
from us_equity_research_mcp.pipeline import PipelineOrchestrator  # noqa: E402
from us_equity_research_mcp.sec_edgar import (  # noqa: E402
    SecEdgarClient,
    compute_yoy_change,
    compute_yoy_series,
    extract_recent_filings,
    extract_xbrl_metrics,
)


class TestSecEdgarExtraction(unittest.TestCase):
    def setUp(self) -> None:
        self.client = SecEdgarClient()

    def test_snapshot_annual_extraction_all_four_tickers(self) -> None:
        for ticker in ("AAPL", "NVDA", "MSFT", "TSLA"):
            cf, origin = self.client.fetch_companyfacts(ticker, source="snapshot")
            self.assertEqual(origin, "snapshot")
            res = extract_xbrl_metrics(cf, period_type="annual", limit=4)
            self.assertEqual(len(res["periods"]), 4, f"{ticker} should have 4 annual periods")
            latest = res["latest"]
            self.assertIsNotNone(latest)
            self.assertGreater(latest["revenue"], 1_000_000_000)
            self.assertIsNotNone(latest["net_income"])
            self.assertIsNotNone(latest["eps_diluted"])
            self.assertIsNotNone(latest["operating_cash_flow"])

    def test_snapshot_quarterly_ocf_ytd_derivation(self) -> None:
        cf, _ = self.client.fetch_companyfacts("NVDA", source="snapshot")
        res = extract_xbrl_metrics(cf, period_type="quarter", limit=4)
        latest = res["latest"]
        self.assertIsNotNone(latest)
        self.assertEqual(latest["period_label"], "CY2026Q3")
        self.assertTrue(latest["xbrl_tags"]["ocf_derived_from_ytd"])
        # 9M YTD (122.675B) - 6M YTD (74.421B) = 48.254B
        self.assertEqual(latest["operating_cash_flow"], 48_254_000_000)

    def test_comparative_period_deduplication_prefers_latest_filed(self) -> None:
        synthetic_cf = {
            "cik": "0000000001",
            "entityName": "Demo Corp",
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2024-01-01",
                                    "end": "2024-12-31",
                                    "val": 100,
                                    "form": "10-K",
                                    "fy": 2024,
                                    "filed": "2025-02-01",
                                },
                                {
                                    "start": "2024-01-01",
                                    "end": "2024-12-31",
                                    "val": 115,
                                    "form": "10-K",
                                    "fy": 2025,
                                    "filed": "2026-02-01",
                                },
                            ]
                        }
                    }
                }
            },
        }
        res = extract_xbrl_metrics(synthetic_cf, period_type="annual", limit=4)
        self.assertEqual(len(res["periods"]), 1)
        self.assertEqual(res["periods"][0]["revenue"], 115)

    def test_yoy_divide_by_zero_and_missing_prior(self) -> None:
        yoy_missing, alerts_missing = compute_yoy_change(100, None, "revenue", "FY2024")
        self.assertIsNone(yoy_missing)
        self.assertEqual(alerts_missing, [])

        yoy_zero, alerts_zero = compute_yoy_change(500, 0, "revenue", "FY2025")
        self.assertIsNone(yoy_zero)
        self.assertEqual(alerts_zero[0]["code"], "DIVIDE_BY_ZERO_PREV_PERIOD")

    def test_yoy_sign_flip_and_anomaly_spike(self) -> None:
        records = [
            {
                "period_label": "FY2023",
                "end": "2023-12-31",
                "revenue": 100,
                "net_income": -20,
                "eps_diluted": -0.5,
                "operating_cash_flow": 10,
            },
            {
                "period_label": "FY2024",
                "end": "2024-12-31",
                "revenue": 0,
                "net_income": 40,
                "eps_diluted": 1.0,
                "operating_cash_flow": 30,
            },
        ]
        enriched, alerts = compute_yoy_series(records, period_type="annual")
        self.assertIsNone(enriched[1]["net_margin_pct"])
        codes = {a["code"] for a in alerts}
        self.assertIn("DIVIDE_BY_ZERO_REVENUE", codes)
        self.assertIn("ANOMALY_SIGN_FLIP", codes)
        self.assertIn("ANOMALY_YOY_SPIKE", codes)

    def test_extract_recent_filings_builds_sec_archive_urls(self) -> None:
        sub, _ = self.client.fetch_submissions("AAPL", source="snapshot")
        filings = extract_recent_filings(sub, form_types=["10-K"], limit=2)
        self.assertGreaterEqual(len(filings), 1)
        self.assertEqual(filings[0]["form"], "10-K")
        self.assertIn("https://www.sec.gov/Archives/edgar/data/320193/", filings[0]["edgar_url"])

    def test_live_http_client_sets_compliant_user_agent(self) -> None:
        captured_headers: dict[str, str] = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return json.dumps({"cik": "0000320193", "filings": {"recent": {}}}).encode("utf-8")

        def fake_urlopen(req, timeout=20.0):
            captured_headers.update(dict(req.header_items()))
            self.assertIn("CIK0000320193.json", req.full_url)
            return FakeResponse()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            data, origin = self.client.fetch_submissions("AAPL", source="live")
        self.assertEqual(origin, "live_sec_edgar")
        self.assertEqual(data["cik"], "0000320193")
        self.assertIn("User-agent", captured_headers)


class TestPrefectStylePipeline(unittest.TestCase):
    def test_transient_failure_retry_recovery_and_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            orch = PipelineOrchestrator(runs_dir=tmp_dir, retry_delay_sec=0.001)
            res = orch.run_equity_flow(
                ticker="MSFT",
                period_type="annual",
                limit=3,
                source="snapshot",
                max_retries=2,
                simulate_transient_failures=1,
            )
            lineage = res["lineage"]
            self.assertEqual(lineage["state"], "COMPLETED")
            cf_task = next(t for t in lineage["tasks"] if t["task"] == "fetch_companyfacts")
            self.assertEqual(cf_task["retries_used"], 1)
            self.assertEqual(cf_task["attempts"], 2)
            self.assertEqual(cf_task["attempt_history"][0]["state"], "RETRYING")
            self.assertEqual(cf_task["attempt_history"][1]["state"], "COMPLETED")
            self.assertTrue((Path(tmp_dir) / f"{lineage['run_id']}.json").exists())

    def test_retry_exhaustion_persists_failed_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            orch = PipelineOrchestrator(runs_dir=tmp_dir, retry_delay_sec=0.001)
            with self.assertRaises(RuntimeError):
                orch.run_equity_flow(
                    ticker="TSLA",
                    max_retries=1,
                    simulate_transient_failures=3,
                )
            inspected = orch.inspect_lineage(ticker="TSLA", limit=5)
            self.assertEqual(inspected["runs"][0]["state"], "FAILED")

    def test_idempotency_cache_hit_on_identical_flow_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            orch = PipelineOrchestrator(runs_dir=tmp_dir, retry_delay_sec=0.001)
            first = orch.run_equity_flow(ticker="AAPL", period_type="annual", limit=4)
            second = orch.run_equity_flow(ticker="AAPL", period_type="annual", limit=4)
            self.assertFalse(first["cache_hit"])
            self.assertTrue(second["cache_hit"])
            self.assertEqual(first["lineage"]["idempotency_key"], second["lineage"]["idempotency_key"])
            self.assertEqual(second["lineage"]["cached_from_run_id"], first["lineage"]["run_id"])
            self.assertTrue(all(t["state"] == "CACHED" for t in second["lineage"]["tasks"]))


class TestMcpJsonRpcServer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.orch = PipelineOrchestrator(runs_dir=self.tmp_dir.name, retry_delay_sec=0.001)
        self.server = EquityResearchMCPServer(orchestrator=self.orch)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_initialize_and_tools_list(self) -> None:
        init_resp = self.server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "us-equity-research-mcp")
        notif_resp = self.server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertIsNone(notif_resp)

        list_resp = self.server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertEqual(
            names,
            [
                "get_company_filings",
                "extract_financial_metrics",
                "compare_peer_fundamentals",
                "inspect_pipeline_lineage",
            ],
        )

    def test_all_four_tools_call_roundtrip(self) -> None:
        r1 = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "get_company_filings", "arguments": {"ticker": "AAPL", "limit": 3}},
            }
        )
        self.assertFalse(r1["result"]["isError"])
        self.assertEqual(r1["result"]["structuredContent"]["count"], 3)

        r2 = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "extract_financial_metrics", "arguments": {"ticker": "NVDA", "period_type": "annual"}},
            }
        )
        self.assertFalse(r2["result"]["isError"])
        self.assertEqual(r2["result"]["structuredContent"]["ticker"], "NVDA")

        r3 = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "compare_peer_fundamentals",
                    "arguments": {"tickers": ["AAPL", "MSFT"], "metric": "revenue"},
                },
            }
        )
        self.assertFalse(r3["result"]["isError"])
        self.assertEqual(r3["result"]["structuredContent"]["peer_count"], 2)

        r4 = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "inspect_pipeline_lineage", "arguments": {"limit": 5}},
            }
        )
        self.assertFalse(r4["result"]["isError"])
        self.assertGreaterEqual(r4["result"]["structuredContent"]["returned"], 3)

    def test_error_codes_and_stdio_stream(self) -> None:
        bad_method = self.server.handle_request({"jsonrpc": "2.0", "id": 99, "method": "unknown/method"})
        self.assertEqual(bad_method["error"]["code"], -32601)

        bad_tool = self.server.handle_request(
            {"jsonrpc": "2.0", "id": 100, "method": "tools/call", "params": {"name": "nonexistent_tool"}}
        )
        self.assertEqual(bad_tool["error"]["code"], -32602)

        bad_ticker = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {"name": "get_company_filings", "arguments": {"ticker": "ZZZZ"}},
            }
        )
        self.assertTrue(bad_ticker["result"]["isError"])

        stdin = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
        )
        stdout = io.StringIO()
        self.server.serve_stdio(stdin=stdin, stdout=stdout)
        out_msg = json.loads(stdout.getvalue().strip())
        self.assertEqual(out_msg["result"], {})

    def test_subprocess_stdio_mcp_server_smoke(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        requests = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "compare_peer_fundamentals", "arguments": {"period_type": "annual"}},
                    }
                ),
            ]
        ) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "us_equity_research_mcp.cli", "serve"],
            input=requests,
            text=True,
            capture_output=True,
            env=env,
            timeout=15,
            check=True,
        )
        lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["id"], 1)
        self.assertEqual(len(lines[1]["result"]["tools"]), 4)
        self.assertEqual(lines[2]["result"]["structuredContent"]["peer_count"], 4)


if __name__ == "__main__":
    unittest.main()
