"""Unit tests validating real sentry-sdk AI Agent spans and Before/After fixes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sentry_sdk.consts import OP  # noqa: E402
from us_equity_research_mcp.sentry_agent import (  # noqa: E402
    MODEL_NAME,
    _attr_val,
    run_before_after_experiment,
)


class TestSentryAgentTracingBeforeAfter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Fast time_scale keeps CI snappy while preserving full span tree and causal ordering.
        cls.result = run_before_after_experiment(dsn="", time_scale=0.05)
        cls.spans = cls.result["captured_spans"]

    def test_captured_sentry_span_v2_tree_structure(self) -> None:
        self.assertEqual(self.result["mode"], "offline_local_transport")
        self.assertGreaterEqual(len(self.spans), 30)

        ops = [_attr_val(sp, "sentry.op") for sp in self.spans]
        self.assertEqual(ops.count(OP.GEN_AI_INVOKE_AGENT), 4)
        self.assertEqual(ops.count(OP.GEN_AI_CHAT), 8)
        self.assertGreaterEqual(ops.count(OP.GEN_AI_EXECUTE_TOOL), 18)

        # Verify every child chat/tool span has a valid parent invoke_agent span in the same trace.
        by_id = {sp["span_id"]: sp for sp in self.spans}
        for sp in self.spans:
            op = _attr_val(sp, "sentry.op")
            if op in (OP.GEN_AI_CHAT, OP.GEN_AI_EXECUTE_TOOL):
                parent_id = sp.get("parent_span_id")
                self.assertIn(parent_id, by_id)
                parent = by_id[parent_id]
                self.assertEqual(_attr_val(parent, "sentry.op"), OP.GEN_AI_INVOKE_AGENT)
                self.assertEqual(sp["trace_id"], parent["trace_id"])

    def test_conversation_ids_and_gen_ai_attributes(self) -> None:
        conv_ids = {_attr_val(sp, "gen_ai.conversation.id") for sp in self.spans}
        self.assertIn("conv_equity_before_q3_2026", conv_ids)
        self.assertIn("conv_equity_after_q3_2026", conv_ids)

        chat_spans = [sp for sp in self.spans if _attr_val(sp, "sentry.op") == OP.GEN_AI_CHAT]
        for sp in chat_spans:
            self.assertEqual(_attr_val(sp, "gen_ai.request.model"), MODEL_NAME)
            self.assertGreater(_attr_val(sp, "gen_ai.usage.input_tokens", 0), 0)
            self.assertGreater(_attr_val(sp, "gen_ai.usage.output_tokens", 0), 0)
            self.assertIsNotNone(_attr_val(sp, "gen_ai.input.messages"))
            self.assertIsNotNone(_attr_val(sp, "gen_ai.output.messages"))

        tool_spans = [sp for sp in self.spans if _attr_val(sp, "sentry.op") == OP.GEN_AI_EXECUTE_TOOL]
        for sp in tool_spans:
            self.assertTrue(_attr_val(sp, "gen_ai.tool.name"))
            self.assertIsNotNone(_attr_val(sp, "gen_ai.tool.call.arguments"))
            self.assertIsNotNone(_attr_val(sp, "gen_ai.tool.call.result"))
            # Ensure local host paths were stripped by before_send_span.
            self.assertIsNone(_attr_val(sp, "process.command_args"))

    def test_failure_1_token_and_cost_reduction_exceeds_95_percent(self) -> None:
        before = self.result["before"]
        after = self.result["after"]
        deltas = self.result["deltas"]

        self.assertGreater(before["total_input_tokens"], 250_000)
        self.assertLess(after["total_input_tokens"], 2_000)
        self.assertGreater(deltas["input_token_reduction_pct"], 95.0)
        self.assertGreater(deltas["cost_reduction_pct"], 95.0)
        self.assertGreater(deltas["token_compression_ratio"], 100.0)

    def test_failure_2_retry_storm_and_latency_cascade_fixed(self) -> None:
        before = self.result["before"]
        after = self.result["after"]
        deltas = self.result["deltas"]

        self.assertEqual(before["total_retries"], 8)
        self.assertEqual(after["total_retries"], 2)
        self.assertEqual(before["total_cache_hits"], 0)
        self.assertEqual(after["total_cache_hits"], 2)
        self.assertGreater(deltas["end_to_end_latency_reduction_pct"], 70.0)

        # Verify Sentry tool error spans accurately reflect 503 retries in both variants.
        before_err_tools = [
            sp
            for sp in self.spans
            if _attr_val(sp, "gen_ai.agent.name") == "equity_research_agent_v1_before"
            and _attr_val(sp, "sentry.op") == OP.GEN_AI_EXECUTE_TOOL
            and sp.get("status") == "error"
        ]
        after_err_tools = [
            sp
            for sp in self.spans
            if _attr_val(sp, "gen_ai.agent.name") == "equity_research_agent_v2_after"
            and _attr_val(sp, "sentry.op") == OP.GEN_AI_EXECUTE_TOOL
            and sp.get("status") == "error"
        ]
        self.assertEqual(len(before_err_tools), 8)
        self.assertEqual(len(after_err_tools), 2)

    def test_failure_3_xbrl_tag_drift_and_ytd_ocf_misattribution_eliminated(self) -> None:
        before = self.result["before"]
        after = self.result["after"]

        # Before: NVDA revenue silently null due to XBRL tag drift; AAPL/NVDA/TSLA OCF overstated via YTD.
        self.assertGreater(before["silent_null_count"], 0)
        self.assertIsNone(before["ticker_diagnostics"]["NVDA"]["extracted"]["revenue"])
        self.assertEqual(
            before["ticker_diagnostics"]["NVDA"]["extracted"]["operating_cash_flow"],
            122_675_000_000,
        )
        self.assertGreater(before["ytd_misattribution_count"], 0)

        # After: 0% silent nulls, 0% YTD misattribution, exact standalone NVDA CY2026Q3 OCF = $48.254B.
        self.assertEqual(after["silent_null_count"], 0)
        self.assertEqual(after["silent_null_rate_pct"], 0.0)
        self.assertEqual(after["ytd_misattribution_count"], 0)
        self.assertEqual(after["ytd_misattribution_rate_pct"], 0.0)
        nvda_after = after["ticker_diagnostics"]["NVDA"]["extracted"]
        self.assertEqual(nvda_after["revenue_usd"], 115_844_000_000)
        self.assertEqual(nvda_after["xbrl_revenue_tag"], "Revenues")
        self.assertEqual(nvda_after["operating_cash_flow_usd"], 48_254_000_000)
        self.assertTrue(nvda_after["ocf_derived_from_ytd"])


if __name__ == "__main__":
    unittest.main()
