# Sentry Equity Agent Tracing

[![CI](https://github.com/Sealkeeper/sentry-equity-agent-tracing/actions/workflows/ci.yml/badge.svg)](https://github.com/Sealkeeper/sentry-equity-agent-tracing/actions/workflows/ci.yml)

Production **Sentry AI Agent Tracing** (`sentry-sdk >= 3.0`) instrumentation for a US Equity Research MCP Agent grounded in real **SEC EDGAR XBRL** filings (`AAPL`, `NVDA`, `MSFT`, `TSLA`).

Built for the [DEV × Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02), this repository reproduces **three silent production AI agent failure modes** and quantifies their **Before vs. After** fixes using real OpenTelemetry GenAI spans (`gen_ai.invoke_agent`, `gen_ai.chat`, `gen_ai.execute_tool`) and multi-turn `gen_ai.conversation.id` session stitching.

---

## Quantified Before vs. After Results (`sentry-sdk 3.1.0`)

| Metric (2-Turn Analyst Conversation) | Before (`v1_before`) | After (`v2_after`) | Improvement |
| --- | ---: | ---: | ---: |
| **Input Tokens** (`gen_ai.usage.input_tokens`) | 295,642 | 1,045 | **-99.65% (282.9× smaller)** |
| **Estimated LLM Cost** (`gpt-4.1-mini` / 1k sessions) | $118.66 | $0.99 | **-99.16%** |
| **End-to-End Session Latency** | 3,361.7 ms | 403.9 ms | **-87.99%** |
| **Tool Span p95 Latency** (`gen_ai.execute_tool`) | 280.6 ms | 41.1 ms | **-85.35%** |
| **Upstream SEC 503 Retries** | 8 | 2 | **-75.00%** |
| **Turn-2 SHA-256 Cache Hits** | 0 / 2 | 2 / 2 | **100% cache hit** |
| **Silent XBRL Null Revenue Rate** (HTTP 200) | 33.3% (NVDA `null`) | **0.0%** | **Eliminated** |
| **10-Q YTD OCF Misattribution Rate** (HTTP 200) | 83.3% (+138% to +240%) | **0.0%** | **Eliminated** |

---

## Three Production Agent Failures Exposed by Sentry Traces

### 1. Raw SEC `companyfacts` JSON Context Explosion (282.9× Token Spike)

Dumping unprojected SEC EDGAR `companyfacts` JSON (131 KB – 180 KB per ticker) directly into `gen_ai.execute_tool` outputs inflates the two-turn synthesis context to **295,642 input tokens**. Replacing raw dumps with a deterministic 12-field XBRL summary schema drops session prompt tokens to **1,045 (-99.65%)**.

![Token Usage and Cost Drop](assets/01_token_cost_drop.png)

### 2. Upstream SEC 503 Silent Retry Storm & Tail-Latency Cascade

Unthrottled fixed retries without backoff or idempotency caching cause **8 cascading HTTP 503 error spans** across two turns, including redundant uncached re-fetches of `NVDA` and `AAPL` on Turn 2. Adding exponential backoff with jitter plus a SHA-256 idempotency cache cuts end-to-end latency by **88.0%** and drops Turn-2 latency from **1,303.9 ms to 99.0 ms**.

![Latency Waterfall and Retry Storm Fix](assets/02_latency_waterfall_retry_fix.png)

### 3. Cross-Company XBRL Tag Drift & 10-Q Cumulative YTD OCF Misattribution (HTTP 200 Hallucinations)

- **XBRL Tag Drift:** `AAPL`, `MSFT`, and `TSLA` report modern quarterly revenue under `RevenueFromContractWithCustomerExcludingAssessedTax`, whereas **`NVDA` stopped using that tag in Jan 2020 and reports modern revenue under `Revenues`**. Single-tag queries return `null` with HTTP 200 OK.
- **10-Q Cumulative YTD Cash Flows:** SEC Form 10-Q reports `NetCashProvidedByUsedInOperatingActivities` cumulatively (9M YTD on Q3 filings). Without YTD differencing, `NVDA CY2026Q3` is overstated by **+154.2%** (`$122.675B` raw YTD vs. `$122.675B - $74.421B = $48.254B` standalone Q3), `AAPL CY2026Q2` by **+240.4%**, and `TSLA CY2026Q3` by **+137.9%**.

![XBRL Tag Drift and YTD OCF Elimination](assets/03_silent_null_xbrl_drift_fix.png)

---

## Quickstart (Zero API Keys Required)

### 1. Install Dependencies

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install "sentry-sdk>=3.0.0"
```

### 2. Offline Mode (Captures Real Sentry Span v2 Envelopes Locally)

```bash
python run_before_after.py
```

Writes real `sentry-sdk` Span v2 envelopes and full Before/After diagnostics to `artifacts/before_after_telemetry.json`.

### 3. Live Sentry AI Agents Dashboard Mode (Free Sentry Developer Plan)

```bash
# Linux / macOS:
SENTRY_DSN="https://<key>@<org>.ingest.sentry.io/<project>" python run_before_after.py

# Windows PowerShell:
$env:SENTRY_DSN="https://<key>@<org>.ingest.sentry.io/<project>"; python run_before_after.py
```

Within ~30 seconds, open **Sentry → Dashboards → AI Agents** to inspect:
- **Overview:** Side-by-side comparison of `equity_research_agent_v1_before` vs. `equity_research_agent_v2_after`
- **Models & Tools:** Token consumption drop and 503 error rate reduction
- **AI Spans Waterfall:** Exact sibling `gen_ai.chat` and `gen_ai.execute_tool` spans
- **Conversations:** Multi-turn replay for `conv_equity_before_q3_2026` and `conv_equity_after_q3_2026`

### 4. Run Unit & Telemetry Verification Suite

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## Repository Structure

```text
├── run_before_after.py                     # Dual-mode offline/live Sentry tracing runner
├── src/us_equity_research_mcp/
│   ├── sentry_agent.py                     # sentry-sdk 3.x AI Agent instrumentation & Before/After harness
│   ├── sec_edgar.py                        # SEC EDGAR client, multi-tag XBRL fallback & YTD OCF differencing
│   ├── pipeline.py                         # Prefect-style DAG orchestrator with SHA-256 idempotency & lineage
│   ├── mcp_server.py                       # Pure-stdlib JSON-RPC 2.0 MCP server (4 equity research tools)
│   └── cli.py                              # CLI entrypoint
├── data/snapshots/                         # Real SEC EDGAR XBRL snapshots (AAPL, NVDA, MSFT, TSLA)
├── artifacts/before_after_telemetry.json   # Captured Span v2 envelopes + Before/After summary
├── assets/                                 # High-resolution Before/After engineering charts
└── tests/
    ├── test_sentry_agent_tracing.py        # Verifies Span v2 tree, conversation IDs, and all 3 fixes
    └── test_pipeline_and_mcp.py            # Verifies XBRL extraction, DAG retries, and MCP stdio protocol
```

## License

MIT
