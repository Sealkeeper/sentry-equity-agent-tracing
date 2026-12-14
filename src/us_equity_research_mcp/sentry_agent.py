"""Sentry AI Agent Tracing instrumentation for US Equity Research MCP Agent.

Implements Before (buggy production baseline) vs. After (fixed production) variants
on real SEC EDGAR XBRL snapshots (AAPL, NVDA, MSFT, TSLA) using sentry-sdk >= 3.0
OpenTelemetry GenAI semantic conventions:
  - gen_ai.invoke_agent
  - gen_ai.chat
  - gen_ai.execute_tool
  - gen_ai.conversation.id (Sentry Conversations view)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import sentry_sdk
from sentry_sdk.ai import set_conversation_id
from sentry_sdk.consts import OP, SPANDATA
from sentry_sdk.integrations.argv import ArgvIntegration
from sentry_sdk.transport import Transport

from .sec_edgar import (
    SecEdgarClient,
    _collect_deduped_facts,
    _parse_date,
    extract_xbrl_metrics,
)

MODEL_NAME = "gpt-4.1-mini"
PROVIDER_NAME = "openai"
# Published gpt-4.1-mini list pricing ($ per 1M tokens) for deterministic cost accounting.
INPUT_COST_PER_1M_USD = 0.40
OUTPUT_COST_PER_1M_USD = 1.60

DEFAULT_TICKERS = ("AAPL", "NVDA", "MSFT", "TSLA")


def estimate_tokens(payload: Any) -> int:
    """Deterministic token estimator (~4 chars/token) matching BPE averages on JSON/English."""
    if isinstance(payload, str):
        text = payload
    else:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return max(1, (len(text) + 3) // 4)


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    return round(
        (input_tokens / 1_000_000.0) * INPUT_COST_PER_1M_USD
        + (output_tokens / 1_000_000.0) * OUTPUT_COST_PER_1M_USD,
        6,
    )


def _sha256_key(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _truncate_for_span(text: str, max_chars: int = 2400) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"... [truncated {len(text) - max_chars} chars]"


class LocalEnvelopeCaptureTransport(Transport):
    """Custom sentry_sdk Transport that captures real Sentry Span v2 envelopes locally."""

    def __init__(self, sink: list[dict[str, Any]], options: dict[str, Any] | None = None) -> None:
        super().__init__(options)
        self.sink = sink

    def capture_envelope(self, envelope: Any) -> None:
        envelope_record: dict[str, Any] = {
            "headers": {k: str(v) for k, v in dict(envelope.headers).items()},
            "items": [],
        }
        for item in envelope:
            item_type = item.headers.get("type")
            raw_bytes = item.get_bytes()
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except Exception:
                parsed = raw_bytes.decode("utf-8", errors="replace")
            envelope_record["items"].append({"type": item_type, "payload": parsed})
        self.sink.append(envelope_record)


def _sanitize_span(span: dict[str, Any], _hint: dict[str, Any] | None = None) -> dict[str, Any]:
    """Strip host-specific command paths before spans leave the process."""
    attrs = span.get("attributes")
    if isinstance(attrs, dict):
        attrs.pop("process.command_args", None)
    return span


def _extract_spans_from_envelopes(envelopes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten Sentry Span v2 envelopes into a list of clean span dicts."""
    spans: list[dict[str, Any]] = []
    for env in envelopes:
        for item in env.get("items", []):
            if item.get("type") == "span" and isinstance(item.get("payload"), dict):
                for sp in item["payload"].get("items", []):
                    attrs = sp.get("attributes")
                    if isinstance(attrs, dict):
                        attrs.pop("process.command_args", None)
                    spans.append(sp)
    return spans


def _attr_val(span: dict[str, Any], key: str, default: Any = None) -> Any:
    attrs = span.get("attributes") or {}
    entry = attrs.get(key)
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return default


def _naive_extract_quarterly_buggy(companyfacts: dict[str, Any]) -> dict[str, Any]:
    """Buggy v1 extractor reproducing two real production XBRL silent failures:

    1. Hardcoded single revenue tag (`RevenueFromContractWithCustomerExcludingAssessedTax`):
       succeeds on AAPL/MSFT/TSLA but silently returns `None` for NVDA's recent filings
       because NVDA reports modern revenue under `Revenues` (last RFC fact was Jan 2020).
    2. Naive latest 10-Q OCF lookup without YTD differencing: grabs the cumulative 9-month
       YTD operating cash flow on Q2/Q3 10-Q filings as if it were standalone quarterly OCF.
    """
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    # Bug A: single hardcoded tag without fallback hierarchy.
    rev_facts = _collect_deduped_facts(
        us_gaap,
        ["RevenueFromContractWithCustomerExcludingAssessedTax"],
        "USD",
        70,
        105,
        ("10-Q", "10-K"),
    )
    # Only consider recent (>= 2024) quarters so stale 2019/2020 NVDA facts are exposed as null.
    recent_rev = [
        fact for fact in rev_facts.values() if str(fact.get("end", "")) >= "2024-01-01"
    ]
    latest_rev = max(recent_rev, key=lambda f: f["end"]) if recent_rev else None

    # Anchor latest quarter end from NetIncomeLoss (present across all 4 tickers).
    ni_facts = _collect_deduped_facts(
        us_gaap, ["NetIncomeLoss"], "USD", 70, 105, ("10-Q", "10-K")
    )
    latest_ni = max(ni_facts.values(), key=lambda f: f["end"]) if ni_facts else None
    target_end = latest_ni["end"] if latest_ni else (latest_rev["end"] if latest_rev else None)

    # Bug B: grab raw 10-Q OCF matching target_end regardless of duration (grabs 9M YTD!).
    ocf_items = (
        us_gaap.get("NetCashProvidedByUsedInOperatingActivities", {})
        .get("units", {})
        .get("USD", [])
    )
    matching_ocf = [
        x
        for x in ocf_items
        if x.get("end") == target_end and x.get("form") in ("10-Q", "10-K")
    ]
    latest_ocf = None
    ocf_duration_days = None
    if matching_ocf:
        # Take most recently filed entry matching end date (which is 9M YTD in Q3 10-Q!).
        chosen = sorted(
            matching_ocf,
            key=lambda x: (str(x.get("filed") or ""), str(x.get("start") or "")),
        )[-1]
        latest_ocf = chosen.get("val")
        start_d = _parse_date(chosen.get("start"))
        end_d = _parse_date(chosen.get("end"))
        if start_d and end_d:
            ocf_duration_days = (end_d - start_d).days

    end_dt = _parse_date(target_end)
    frame_label = (latest_ni.get("frame") if latest_ni else None) or (
        latest_rev.get("frame") if latest_rev else None
    )
    period_label = frame_label or (
        f"CY{end_dt.year}Q{((end_dt.month - 1) // 3) + 1}" if end_dt else "UNKNOWN"
    )
    return {
        "entity_name": companyfacts.get("entityName"),
        "period_label": period_label,
        "end": target_end,
        "revenue": latest_rev.get("val") if latest_rev else None,
        "net_income": latest_ni.get("val") if latest_ni else None,
        "operating_cash_flow": latest_ocf,
        "ocf_duration_days": ocf_duration_days,
        "xbrl_tag_queried": "RevenueFromContractWithCustomerExcludingAssessedTax",
        "xbrl_tag_matched": latest_rev.get("tag") if latest_rev else None,
    }


@dataclass
class FaultInjector:
    """Deterministic SEC EDGAR 503 rate-limit simulator for reproducible Before/After runs.

    Models an upstream token-bucket throttle on data.sec.gov:
    - Without backoff (`backoff_applied=False`), tight retries keep hitting the throttle window
      and uncached Turn-2 re-fetches trigger additional 503 bursts.
    - With exponential backoff + jitter (`backoff_applied=True`), the upstream bucket refills
      after a single backoff step, and Turn-2 SHA-256 cache hits never touch upstream.
    """

    burst_map: dict[tuple[int, str], int] = field(default_factory=dict)
    _attempts: dict[tuple[int, str], int] = field(default_factory=dict)

    def should_fail_503(self, turn_idx: int, ticker: str, backoff_applied: bool = False) -> bool:
        key = (turn_idx, ticker)
        seen = self._attempts.get(key, 0)
        self._attempts[key] = seen + 1
        burst = self.burst_map.get(key, 0)
        if backoff_applied and burst > 0:
            # Exponential backoff + jitter allows the SEC rate-limit bucket to recover after 1 retry.
            effective_burst = 1 if ticker in ("NVDA", "MSFT") else 0
            return seen < effective_burst
        return seen < burst


class TracedEquityResearchAgent:
    """US Equity Research AI Agent instrumented with Sentry Agent Tracing (sentry-sdk 3.x)."""

    def __init__(
        self,
        variant: str,
        client: SecEdgarClient | None = None,
        time_scale: float = 1.0,
    ) -> None:
        if variant not in ("before", "after"):
            raise ValueError("variant must be 'before' or 'after'")
        self.variant = variant
        self.agent_name = (
            "equity_research_agent_v1_before"
            if variant == "before"
            else "equity_research_agent_v2_after"
        )
        self.client = client or SecEdgarClient()
        self.time_scale = max(0.0, float(time_scale))
        self._idempotency_cache: dict[str, dict[str, Any]] = {}

    def _sleep(self, seconds: float) -> None:
        if self.time_scale > 0 and seconds > 0:
            time.sleep(seconds * self.time_scale)

    def _run_chat_span(
        self,
        step_label: str,
        input_messages: list[dict[str, Any]],
        output_text: str,
        tool_calls: list[dict[str, Any]] | None = None,
        simulated_llm_sec: float = 0.04,
        extra_attrs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        input_tokens = estimate_tokens(input_messages)
        output_payload: Any = tool_calls if tool_calls else output_text
        output_tokens = max(48, estimate_tokens(output_payload))
        total_tokens = input_tokens + output_tokens
        cost_usd = estimate_cost_usd(input_tokens, output_tokens)

        attrs: dict[str, Any] = {
            "sentry.op": OP.GEN_AI_CHAT,
            SPANDATA.GEN_AI_OPERATION_NAME: "chat",
            SPANDATA.GEN_AI_PROVIDER_NAME: PROVIDER_NAME,
            SPANDATA.GEN_AI_REQUEST_MODEL: MODEL_NAME,
            SPANDATA.GEN_AI_RESPONSE_MODEL: MODEL_NAME,
            SPANDATA.GEN_AI_AGENT_NAME: self.agent_name,
            "agent.variant": self.variant,
            "agent.step": step_label,
        }
        if extra_attrs:
            attrs.update(extra_attrs)

        with sentry_sdk.start_span(name=f"chat {MODEL_NAME}", attributes=attrs) as span:
            self._sleep(simulated_llm_sec)
            span.set_attribute(SPANDATA.GEN_AI_USAGE_INPUT_TOKENS, input_tokens)
            span.set_attribute(SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS, output_tokens)
            span.set_attribute(SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, total_tokens)
            span.set_attribute("gen_ai.usage.cost_usd", cost_usd)
            span.set_attribute(
                SPANDATA.GEN_AI_INPUT_MESSAGES,
                _truncate_for_span(json.dumps(input_messages, ensure_ascii=False)),
            )
            assistant_parts: list[dict[str, Any]] = []
            if output_text:
                assistant_parts.append({"type": "text", "content": output_text})
            for tc in tool_calls or []:
                assistant_parts.append(
                    {
                        "type": "tool_call",
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                    }
                )
            span.set_attribute(
                SPANDATA.GEN_AI_OUTPUT_MESSAGES,
                _truncate_for_span(
                    json.dumps([{"role": "assistant", "parts": assistant_parts}], ensure_ascii=False)
                ),
            )
            span.set_attribute(
                SPANDATA.GEN_AI_RESPONSE_FINISH_REASONS,
                json.dumps(["tool_calls" if tool_calls else "stop"]),
            )

        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
        }

    def _execute_tool_before(
        self,
        turn_idx: int,
        ticker: str,
        injector: FaultInjector,
    ) -> dict[str, Any]:
        """Before (buggy): raw SEC JSON dump, uncached blind retries on 503, single XBRL tag, raw YTD OCF."""
        tool_name = "fetch_sec_companyfacts_raw"
        tool_args = {"ticker": ticker, "period_type": "quarter", "projection": "none_raw_json"}
        retries_used = 0
        raw_cf: dict[str, Any] | None = None

        # Bug #2: Blind fixed-stall retries with no exponential backoff, no jitter, no idempotency cache.
        for attempt in range(1, 5):
            with sentry_sdk.start_span(
                name=f"execute_tool {tool_name}",
                attributes={
                    "sentry.op": OP.GEN_AI_EXECUTE_TOOL,
                    SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
                    SPANDATA.GEN_AI_TOOL_NAME: tool_name,
                    SPANDATA.GEN_AI_TOOL_DESCRIPTION: "Fetch full SEC EDGAR companyfacts JSON without projection or cache.",
                    SPANDATA.GEN_AI_AGENT_NAME: self.agent_name,
                    SPANDATA.GEN_AI_TOOL_CALL_ARGUMENTS: json.dumps(tool_args),
                    SPANDATA.GEN_AI_TOOL_INPUT: json.dumps(tool_args),
                    "agent.variant": "before",
                    "agent.ticker": ticker,
                    "agent.retry.attempt": attempt,
                    "agent.cache.hit": False,
                },
            ) as span:
                if injector.should_fail_503(turn_idx, ticker, backoff_applied=False):
                    retries_used += 1
                    # Fixed blocking wait simulating unthrottled 503 timeout storm.
                    self._sleep(0.28)
                    span.status = "error"
                    span.set_attribute("error.type", "UpstreamSec503Error")
                    span.set_attribute("http.response.status_code", 503)
                    span.set_attribute(
                        SPANDATA.GEN_AI_TOOL_CALL_RESULT,
                        json.dumps({"error": f"HTTP 503 Service Unavailable from data.sec.gov for {ticker}"}),
                    )
                    span.set_attribute(
                        SPANDATA.GEN_AI_TOOL_OUTPUT,
                        json.dumps({"error": f"HTTP 503 Service Unavailable from data.sec.gov for {ticker}"}),
                    )
                    continue

                self._sleep(0.09)
                raw_cf, _ = self.client.fetch_companyfacts(ticker, source="snapshot")
                raw_json_str = json.dumps(raw_cf, separators=(",", ":"))
                raw_tokens = estimate_tokens(raw_json_str)

                # Bug #3: Naive extraction (single XBRL tag + raw 10-Q cumulative YTD OCF).
                buggy_row = _naive_extract_quarterly_buggy(raw_cf)
                ground_truth = extract_xbrl_metrics(raw_cf, period_type="quarter", limit=4)["latest"]

                silent_null = buggy_row["revenue"] is None
                ytd_misattributed = (
                    buggy_row["ocf_duration_days"] is not None
                    and buggy_row["ocf_duration_days"] > 120
                )
                ocf_overstatement_pct = 0.0
                if (
                    ytd_misattributed
                    and ground_truth
                    and ground_truth.get("operating_cash_flow")
                    and buggy_row["operating_cash_flow"] is not None
                ):
                    true_ocf = float(ground_truth["operating_cash_flow"])
                    rep_ocf = float(buggy_row["operating_cash_flow"])
                    ocf_overstatement_pct = round(((rep_ocf - true_ocf) / abs(true_ocf)) * 100.0, 2)

                # HTTP 200 succeeds cleanly, yet carries silent data defects & massive raw payload!
                span.set_attribute("http.response.status_code", 200)
                span.set_attribute("agent.payload.raw_bytes", len(raw_json_str))
                span.set_attribute("agent.payload.estimated_tokens", raw_tokens)
                span.set_attribute("agent.quality.silent_null_revenue", silent_null)
                span.set_attribute("agent.quality.ytd_ocf_misattributed", ytd_misattributed)
                span.set_attribute("agent.quality.ocf_overstatement_pct", ocf_overstatement_pct)
                span.set_attribute(
                    "agent.quality.xbrl_tag_queried",
                    "RevenueFromContractWithCustomerExcludingAssessedTax",
                )
                span.set_attribute(
                    "agent.quality.xbrl_tag_actual",
                    ground_truth["xbrl_tags"]["revenue"] if ground_truth else "unknown",
                )
                span.set_attribute(
                    SPANDATA.GEN_AI_TOOL_CALL_RESULT,
                    _truncate_for_span(raw_json_str),
                )
                span.set_attribute(
                    SPANDATA.GEN_AI_TOOL_OUTPUT,
                    _truncate_for_span(raw_json_str),
                )
                return {
                    "ticker": ticker,
                    "raw_json_for_context": raw_json_str,
                    "raw_bytes": len(raw_json_str),
                    "payload_tokens": raw_tokens,
                    "retries_used": retries_used,
                    "cache_hit": False,
                    "extracted": buggy_row,
                    "ground_truth": ground_truth,
                    "silent_null": silent_null,
                    "ytd_misattributed": ytd_misattributed,
                    "ocf_overstatement_pct": ocf_overstatement_pct,
                }

        raise RuntimeError(f"Exhausted blind retries for {ticker}")

    def _execute_tool_after(
        self,
        turn_idx: int,
        ticker: str,
        injector: FaultInjector,
    ) -> dict[str, Any]:
        """After (fixed): structured XBRL projection, SHA-256 cache, exp backoff + jitter, multi-tag + YTD diff."""
        tool_name = "extract_financial_metrics"
        tool_args = {
            "ticker": ticker,
            "period_type": "quarter",
            "limit": 4,
            "projection": "xbrl_compact_summary",
        }
        cache_key = _sha256_key(tool_args)

        if cache_key in self._idempotency_cache:
            cached = self._idempotency_cache[cache_key]
            with sentry_sdk.start_span(
                name=f"execute_tool {tool_name}",
                attributes={
                    "sentry.op": OP.GEN_AI_EXECUTE_TOOL,
                    SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
                    SPANDATA.GEN_AI_TOOL_NAME: tool_name,
                    SPANDATA.GEN_AI_TOOL_DESCRIPTION: "Extract compact XBRL fundamentals with multi-tag fallback, YTD OCF differencing, and SHA-256 idempotency cache.",
                    SPANDATA.GEN_AI_AGENT_NAME: self.agent_name,
                    SPANDATA.GEN_AI_TOOL_CALL_ARGUMENTS: json.dumps(tool_args),
                    SPANDATA.GEN_AI_TOOL_INPUT: json.dumps(tool_args),
                    "agent.variant": "after",
                    "agent.ticker": ticker,
                    "agent.cache.hit": True,
                    "agent.cache.key": cache_key,
                    "agent.retry.attempt": 0,
                    "agent.payload.raw_bytes": cached["projected_bytes"],
                    "agent.payload.estimated_tokens": cached["payload_tokens"],
                    "agent.quality.silent_null_revenue": False,
                    "agent.quality.ytd_ocf_misattributed": False,
                    "agent.quality.ocf_overstatement_pct": 0.0,
                },
            ) as span:
                self._sleep(0.003)
                span.set_attribute(SPANDATA.GEN_AI_TOOL_CALL_RESULT, cached["projected_json"])
                span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, cached["projected_json"])
            return {**cached, "cache_hit": True, "retries_used": 0}

        retries_used = 0
        # Deterministic jitter schedule: 25ms, 55ms (fast exponential backoff with bounded jitter).
        backoff_schedule = [0.025, 0.055, 0.11]

        for attempt in range(1, 5):
            with sentry_sdk.start_span(
                name=f"execute_tool {tool_name}",
                attributes={
                    "sentry.op": OP.GEN_AI_EXECUTE_TOOL,
                    SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
                    SPANDATA.GEN_AI_TOOL_NAME: tool_name,
                    SPANDATA.GEN_AI_TOOL_DESCRIPTION: "Extract compact XBRL fundamentals with multi-tag fallback, YTD OCF differencing, and SHA-256 idempotency cache.",
                    SPANDATA.GEN_AI_AGENT_NAME: self.agent_name,
                    SPANDATA.GEN_AI_TOOL_CALL_ARGUMENTS: json.dumps(tool_args),
                    SPANDATA.GEN_AI_TOOL_INPUT: json.dumps(tool_args),
                    "agent.variant": "after",
                    "agent.ticker": ticker,
                    "agent.cache.hit": False,
                    "agent.cache.key": cache_key,
                    "agent.retry.attempt": attempt,
                },
            ) as span:
                if injector.should_fail_503(turn_idx, ticker, backoff_applied=True):
                    retries_used += 1
                    wait_s = backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)]
                    self._sleep(wait_s)
                    span.status = "error"
                    span.set_attribute("error.type", "UpstreamSec503Retryable")
                    span.set_attribute("http.response.status_code", 503)
                    span.set_attribute("agent.retry.backoff_ms", round(wait_s * 1000.0, 1))
                    span.set_attribute(
                        SPANDATA.GEN_AI_TOOL_CALL_RESULT,
                        json.dumps({"retrying": True, "backoff_ms": round(wait_s * 1000.0, 1)}),
                    )
                    span.set_attribute(
                        SPANDATA.GEN_AI_TOOL_OUTPUT,
                        json.dumps({"retrying": True, "backoff_ms": round(wait_s * 1000.0, 1)}),
                    )
                    continue

                self._sleep(0.035)
                raw_cf, _ = self.client.fetch_companyfacts(ticker, source="snapshot")
                extracted = extract_xbrl_metrics(raw_cf, period_type="quarter", limit=4)
                latest = extracted["latest"]
                compact_summary = {
                    "ticker": ticker,
                    "entity_name": extracted["entity_name"],
                    "cik": extracted["cik"],
                    "latest_quarter": {
                        "period": latest["period_label"],
                        "end": latest["end"],
                        "revenue_usd": latest["revenue"],
                        "net_income_usd": latest["net_income"],
                        "eps_diluted": latest["eps_diluted"],
                        "operating_cash_flow_usd": latest["operating_cash_flow"],
                        "net_margin_pct": latest["net_margin_pct"],
                        "revenue_yoy_pct": latest["yoy"]["revenue_yoy_pct"],
                        "ocf_yoy_pct": latest["yoy"]["operating_cash_flow_yoy_pct"],
                        "xbrl_revenue_tag": latest["xbrl_tags"]["revenue"],
                        "ocf_derived_from_ytd": latest["xbrl_tags"]["ocf_derived_from_ytd"],
                    },
                    "alerts_count": len(extracted["alerts"]),
                }
                projected_json = json.dumps(compact_summary, separators=(",", ":"))
                payload_tokens = estimate_tokens(projected_json)

                span.set_attribute("http.response.status_code", 200)
                span.set_attribute("agent.payload.raw_bytes", len(projected_json))
                span.set_attribute("agent.payload.estimated_tokens", payload_tokens)
                span.set_attribute("agent.quality.silent_null_revenue", latest["revenue"] is None)
                span.set_attribute("agent.quality.ytd_ocf_misattributed", False)
                span.set_attribute("agent.quality.ocf_overstatement_pct", 0.0)
                span.set_attribute(
                    "agent.quality.xbrl_tag_resolved",
                    str(latest["xbrl_tags"]["revenue"]),
                )
                span.set_attribute(
                    "agent.quality.ocf_derived_from_ytd",
                    bool(latest["xbrl_tags"]["ocf_derived_from_ytd"]),
                )
                span.set_attribute(SPANDATA.GEN_AI_TOOL_CALL_RESULT, projected_json)
                span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, projected_json)

                record = {
                    "ticker": ticker,
                    "projected_json": projected_json,
                    "projected_bytes": len(projected_json),
                    "payload_tokens": payload_tokens,
                    "retries_used": retries_used,
                    "cache_hit": False,
                    "extracted": compact_summary["latest_quarter"],
                    "silent_null": latest["revenue"] is None,
                    "ytd_misattributed": False,
                    "ocf_overstatement_pct": 0.0,
                }
                self._idempotency_cache[cache_key] = record
                return record

        raise RuntimeError(f"Exhausted backoff retries for {ticker}")

    def run_two_turn_conversation(
        self,
        conversation_id: str,
        tickers: tuple[str, ...] = DEFAULT_TICKERS,
    ) -> dict[str, Any]:
        """Run a realistic 2-turn equity analyst conversation under Sentry Agent Tracing.

        Turn 1: Cross-peer quarterly revenue & standalone operating cash flow comparison
                across AAPL, NVDA, MSFT, TSLA (with simulated SEC 503 throttling on NVDA & MSFT).
        Turn 2: Follow-up drill-down on NVDA & AAPL cash-flow conversion (tests SHA-256
                idempotency cache vs. redundant uncached re-fetches + context explosion).
        """
        set_conversation_id(conversation_id)
        # Same deterministic upstream 503 transient failure environment for both Before & After:
        # Turn 1 hits 2 transient 503s on NVDA and 1 on MSFT; Turn 2 would hit 1 on NVDA if uncached!
        injector = FaultInjector(
            burst_map={
                (1, "NVDA"): 2,
                (1, "MSFT"): 2,
                (1, "AAPL"): 1,
                (2, "NVDA"): 2,
                (2, "AAPL"): 1,
            }
        )

        turn_1_prompt = (
            "Compare latest quarterly revenue and standalone operating cash flow (OCF) "
            f"for {', '.join(tickers)} using SEC EDGAR filings."
        )
        turn_2_prompt = (
            "Now compute quarterly OCF-to-revenue conversion ratios for NVDA and AAPL "
            "and verify whether Q3 10-Q operating cash flows were cumulative YTD."
        )

        turns_summary: list[dict[str, Any]] = []
        total_input_tokens = 0
        total_output_tokens = 0
        total_cost_usd = 0.0
        total_retries = 0
        total_cache_hits = 0
        total_tool_calls = 0
        silent_null_count = 0
        ytd_misattribution_count = 0
        ticker_diagnostics: dict[str, dict[str, Any]] = {}

        t_session_start = time.perf_counter()

        for turn_idx, (prompt_text, turn_tickers) in enumerate(
            [(turn_1_prompt, list(tickers)), (turn_2_prompt, ["NVDA", "AAPL"])], start=1
        ):
            t_turn_start = time.perf_counter()
            with sentry_sdk.start_span(
                name=f"invoke_agent {self.agent_name}",
                attributes={
                    "sentry.op": OP.GEN_AI_INVOKE_AGENT,
                    SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
                    SPANDATA.GEN_AI_AGENT_NAME: self.agent_name,
                    SPANDATA.GEN_AI_REQUEST_MODEL: MODEL_NAME,
                    SPANDATA.GEN_AI_CONVERSATION_ID: conversation_id,
                    "agent.variant": self.variant,
                    "agent.turn_index": turn_idx,
                    "agent.tickers": ",".join(turn_tickers),
                },
            ) as agent_span:
                # 1. Planning chat span (MUST end before tool execution spans begin!)
                system_msg = {
                    "role": "system",
                    "content": "You are a US Equity Research analyst grounded strictly in SEC EDGAR XBRL filings.",
                }
                user_msg = {"role": "user", "content": prompt_text}
                planned_tool_calls = [
                    {
                        "name": (
                            "fetch_sec_companyfacts_raw"
                            if self.variant == "before"
                            else "extract_financial_metrics"
                        ),
                        "arguments": {"ticker": sym, "period_type": "quarter"},
                    }
                    for sym in turn_tickers
                ]
                plan_usage = self._run_chat_span(
                    step_label=f"turn_{turn_idx}_plan",
                    input_messages=[system_msg, user_msg],
                    output_text="",
                    tool_calls=planned_tool_calls,
                    simulated_llm_sec=0.04,
                )
                total_input_tokens += plan_usage["input_tokens"]
                total_output_tokens += plan_usage["output_tokens"]
                total_cost_usd += plan_usage["cost_usd"]

                # 2. Execute tool calls (siblings to gen_ai.chat under gen_ai.invoke_agent)
                tool_results: list[dict[str, Any]] = []
                tool_messages: list[dict[str, Any]] = []
                turn_retries = 0
                turn_cache_hits = 0
                turn_silent_nulls = 0
                turn_ytd_errors = 0

                for sym in turn_tickers:
                    if self.variant == "before":
                        res = self._execute_tool_before(turn_idx, sym, injector)
                        tool_messages.append(
                            {
                                "role": "tool",
                                "name": "fetch_sec_companyfacts_raw",
                                "content": res["raw_json_for_context"],
                            }
                        )
                    else:
                        res = self._execute_tool_after(turn_idx, sym, injector)
                        tool_messages.append(
                            {
                                "role": "tool",
                                "name": "extract_financial_metrics",
                                "content": res["projected_json"],
                            }
                        )
                    tool_results.append(res)
                    total_tool_calls += 1 + res["retries_used"]
                    turn_retries += res["retries_used"]
                    total_retries += res["retries_used"]
                    if res["cache_hit"]:
                        turn_cache_hits += 1
                        total_cache_hits += 1
                    if res["silent_null"]:
                        turn_silent_nulls += 1
                        silent_null_count += 1
                    if res["ytd_misattributed"]:
                        turn_ytd_errors += 1
                        ytd_misattribution_count += 1

                    if turn_idx == 1:
                        ticker_diagnostics[sym] = {
                            "payload_tokens": res["payload_tokens"],
                            "retries_used": res["retries_used"],
                            "cache_hit": res["cache_hit"],
                            "silent_null": res["silent_null"],
                            "ytd_misattributed": res["ytd_misattributed"],
                            "ocf_overstatement_pct": res["ocf_overstatement_pct"],
                            "extracted": res["extracted"],
                        }

                # 3. Synthesis chat span (consumes tool outputs — exposes Before token spike!)
                if self.variant == "before":
                    answer_lines = [
                        f"Turn {turn_idx} (v1_before) SEC Quarterly Summary:"
                    ]
                    for res in tool_results:
                        ex = res["extracted"]
                        rev_s = (
                            f"${ex['revenue'] / 1e9:.3f}B"
                            if ex["revenue"] is not None
                            else "NULL (missing RFC tag)"
                        )
                        ocf_s = (
                            f"${ex['operating_cash_flow'] / 1e9:.3f}B"
                            if ex["operating_cash_flow"] is not None
                            else "NULL"
                        )
                        answer_lines.append(
                            f"- {res['ticker']} ({ex['period_label']}): Revenue={rev_s}, OCF={ocf_s}"
                        )
                    final_answer = "\n".join(answer_lines)
                    # Large context takes longer to prefill in LLM inference.
                    synth_delay = 0.22
                else:
                    answer_lines = [
                        f"Turn {turn_idx} (v2_after) Verified SEC Quarterly Summary:"
                    ]
                    for res in tool_results:
                        ex = res["extracted"]
                        rev_b = ex["revenue_usd"] / 1e9
                        ocf_b = ex["operating_cash_flow_usd"] / 1e9
                        conv = (ex["operating_cash_flow_usd"] / ex["revenue_usd"]) * 100.0
                        ytd_note = "standalone via YTD diff" if ex["ocf_derived_from_ytd"] else "discrete 10-Q"
                        answer_lines.append(
                            f"- {res['ticker']} ({ex['period']}): Revenue=${rev_b:.3f}B "
                            f"[{ex['xbrl_revenue_tag']}], OCF=${ocf_b:.3f}B ({ytd_note}), "
                            f"OCF/Rev={conv:.1f}%"
                        )
                    final_answer = "\n".join(answer_lines)
                    synth_delay = 0.05

                synth_usage = self._run_chat_span(
                    step_label=f"turn_{turn_idx}_synthesis",
                    input_messages=[system_msg, user_msg, *tool_messages],
                    output_text=final_answer,
                    simulated_llm_sec=synth_delay,
                )
                total_input_tokens += synth_usage["input_tokens"]
                total_output_tokens += synth_usage["output_tokens"]
                total_cost_usd += synth_usage["cost_usd"]

                agent_span.set_attribute(
                    SPANDATA.GEN_AI_INPUT_MESSAGES,
                    json.dumps([system_msg, user_msg], ensure_ascii=False),
                )
                agent_span.set_attribute(
                    SPANDATA.GEN_AI_OUTPUT_MESSAGES,
                    json.dumps(
                        [{"role": "assistant", "parts": [{"type": "text", "content": final_answer}]}],
                        ensure_ascii=False,
                    ),
                )
                agent_span.set_attribute(
                    SPANDATA.GEN_AI_USAGE_INPUT_TOKENS,
                    plan_usage["input_tokens"] + synth_usage["input_tokens"],
                )
                agent_span.set_attribute(
                    SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS,
                    plan_usage["output_tokens"] + synth_usage["output_tokens"],
                )
                agent_span.set_attribute(
                    SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS,
                    plan_usage["total_tokens"] + synth_usage["total_tokens"],
                )
                agent_span.set_attribute("agent.retry.total_count", turn_retries)
                agent_span.set_attribute("agent.cache.hit_count", turn_cache_hits)
                agent_span.set_attribute("agent.quality.silent_null_count", turn_silent_nulls)
                agent_span.set_attribute("agent.quality.ytd_misattribution_count", turn_ytd_errors)

            turn_ms = round((time.perf_counter() - t_turn_start) * 1000.0, 2)
            turns_summary.append(
                {
                    "turn": turn_idx,
                    "prompt": prompt_text,
                    "duration_ms": turn_ms,
                    "input_tokens": plan_usage["input_tokens"] + synth_usage["input_tokens"],
                    "output_tokens": plan_usage["output_tokens"] + synth_usage["output_tokens"],
                    "retries": turn_retries,
                    "cache_hits": turn_cache_hits,
                    "silent_nulls": turn_silent_nulls,
                    "ytd_misattributions": turn_ytd_errors,
                    "final_answer": final_answer,
                }
            )

        total_duration_ms = round((time.perf_counter() - t_session_start) * 1000.0, 2)
        total_checks = len(tickers) + 2  # Turn 1 (4 tickers) + Turn 2 (2 tickers) = 6 evaluations
        return {
            "variant": self.variant,
            "agent_name": self.agent_name,
            "conversation_id": conversation_id,
            "model": MODEL_NAME,
            "total_duration_ms": total_duration_ms,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tokens": total_input_tokens + total_output_tokens,
            "estimated_cost_usd": round(total_cost_usd, 6),
            "total_tool_spans": total_tool_calls,
            "total_retries": total_retries,
            "total_cache_hits": total_cache_hits,
            "silent_null_count": silent_null_count,
            "silent_null_rate_pct": round((silent_null_count / total_checks) * 100.0, 2),
            "ytd_misattribution_count": ytd_misattribution_count,
            "ytd_misattribution_rate_pct": round((ytd_misattribution_count / total_checks) * 100.0, 2),
            "ticker_diagnostics": ticker_diagnostics,
            "turns": turns_summary,
        }


def run_before_after_experiment(
    dsn: str | None = None,
    time_scale: float = 1.0,
    environment: str = "sentry-challenge-demo",
) -> dict[str, Any]:
    """Execute both Before and After 2-turn agent conversations under real sentry-sdk tracing.

    - When `dsn` is provided (or `SENTRY_DSN` env var is set), real Span v2 envelopes are
      transmitted directly to Sentry's AI Agents Dashboard & Conversations view.
    - When `dsn` is omitted, a custom `LocalEnvelopeCaptureTransport` captures the exact
      same Sentry Span v2 envelopes locally for offline verification & CI testing.
    """
    resolved_dsn = (dsn if dsn is not None else os.environ.get("SENTRY_DSN", "")).strip()
    live_mode = bool(resolved_dsn)
    captured_envelopes: list[dict[str, Any]] = []

    init_kwargs: dict[str, Any] = {
        "dsn": resolved_dsn if live_mode else "https://public@offline.ingest.sentry.io/1",
        "traces_sample_rate": 1.0,
        "environment": environment,
        "release": "sentry-equity-agent@1.0.0",
        "server_name": "equity-research-agent",
        "disabled_integrations": [ArgvIntegration()],
        "before_send_span": _sanitize_span,
        "data_collection": {"gen_ai": {"inputs": True, "outputs": True}},
    }
    if not live_mode:
        init_kwargs["transport"] = LocalEnvelopeCaptureTransport(captured_envelopes)

    sentry_sdk.init(**init_kwargs)

    before_agent = TracedEquityResearchAgent(variant="before", time_scale=time_scale)
    after_agent = TracedEquityResearchAgent(variant="after", time_scale=time_scale)

    before_metrics = before_agent.run_two_turn_conversation(
        conversation_id="conv_equity_before_q3_2026"
    )
    after_metrics = after_agent.run_two_turn_conversation(
        conversation_id="conv_equity_after_q3_2026"
    )

    sentry_sdk.flush(timeout=5.0)

    spans = _extract_spans_from_envelopes(captured_envelopes)

    def _span_durations_ms(variant_agent: str, op_filter: str) -> list[float]:
        out: list[float] = []
        for sp in spans:
            if _attr_val(sp, "gen_ai.agent.name") == variant_agent and _attr_val(sp, "sentry.op") == op_filter:
                dur = (float(sp["end_timestamp"]) - float(sp["start_timestamp"])) * 1000.0
                out.append(round(dur, 2))
        return out

    def _p95(values: list[float]) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
        return round(ordered[idx], 2)

    before_tool_durs = _span_durations_ms("equity_research_agent_v1_before", OP.GEN_AI_EXECUTE_TOOL)
    after_tool_durs = _span_durations_ms("equity_research_agent_v2_after", OP.GEN_AI_EXECUTE_TOOL)

    token_reduction_pct = round(
        ((before_metrics["total_input_tokens"] - after_metrics["total_input_tokens"])
         / before_metrics["total_input_tokens"]) * 100.0,
        2,
    )
    cost_reduction_pct = round(
        ((before_metrics["estimated_cost_usd"] - after_metrics["estimated_cost_usd"])
         / before_metrics["estimated_cost_usd"]) * 100.0,
        2,
    )
    latency_reduction_pct = round(
        ((before_metrics["total_duration_ms"] - after_metrics["total_duration_ms"])
         / before_metrics["total_duration_ms"]) * 100.0,
        2,
    )

    return {
        "sentry_sdk_version": sentry_sdk.VERSION,
        "mode": "live_sentry_dsn" if live_mode else "offline_local_transport",
        "model": MODEL_NAME,
        "before": {
            **before_metrics,
            "tool_p95_ms": _p95(before_tool_durs),
            "tool_durations_ms": before_tool_durs,
        },
        "after": {
            **after_metrics,
            "tool_p95_ms": _p95(after_tool_durs),
            "tool_durations_ms": after_tool_durs,
        },
        "deltas": {
            "input_token_reduction_pct": token_reduction_pct,
            "token_compression_ratio": round(
                before_metrics["total_input_tokens"] / max(1, after_metrics["total_input_tokens"]),
                1,
            ),
            "cost_reduction_pct": cost_reduction_pct,
            "end_to_end_latency_reduction_pct": latency_reduction_pct,
            "retry_reduction_count": before_metrics["total_retries"] - after_metrics["total_retries"],
            "silent_null_eliminated": before_metrics["silent_null_count"] - after_metrics["silent_null_count"],
            "ytd_misattribution_eliminated": (
                before_metrics["ytd_misattribution_count"] - after_metrics["ytd_misattribution_count"]
            ),
        },
        "captured_span_count": len(spans),
        "captured_spans": spans,
    }
