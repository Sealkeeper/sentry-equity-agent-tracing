"""SEC EDGAR API client, deterministic snapshot loader, and XBRL financial extractor."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any


DEFAULT_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT", "USEquityResearchMCP research@example.com"
)
DEFAULT_SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "data" / "snapshots"

TICKER_REGISTRY: dict[str, dict[str, str]] = {
    "AAPL": {"cik": "0000320193", "name": "Apple Inc.", "sector": "Consumer Technology"},
    "NVDA": {"cik": "0001045810", "name": "NVIDIA CORP", "sector": "Semiconductors & AI"},
    "MSFT": {"cik": "0000789019", "name": "MICROSOFT CORP", "sector": "Enterprise Software & Cloud"},
    "TSLA": {"cik": "0001318605", "name": "Tesla, Inc.", "sector": "EV & Energy Storage"},
}

METRIC_TAGS: dict[str, tuple[str, list[str]]] = {
    "revenue": (
        "USD",
        [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
        ],
    ),
    "net_income": ("USD", ["NetIncomeLoss"]),
    "eps_diluted": ("USD/shares", ["EarningsPerShareDiluted"]),
    "operating_cash_flow": ("USD", ["NetCashProvidedByUsedInOperatingActivities"]),
}


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _period_days(item: dict[str, Any]) -> int | None:
    start = _parse_date(item.get("start"))
    end = _parse_date(item.get("end"))
    if start is None or end is None:
        return None
    return (end - start).days


def compute_yoy_change(
    current_val: float | int | None,
    prior_val: float | int | None,
    metric_name: str,
    period_label: str,
    spike_threshold_pct: float = 50.0,
) -> tuple[float | None, list[dict[str, Any]]]:
    """Compute YoY percentage change with divide-by-zero and anomaly jump alerts."""
    alerts: list[dict[str, Any]] = []
    if current_val is None:
        alerts.append(
            {
                "code": "MISSING_CURRENT_VALUE",
                "severity": "warn",
                "metric": metric_name,
                "period": period_label,
                "message": f"{metric_name} missing value for {period_label}.",
            }
        )
        return None, alerts

    if prior_val is None:
        return None, alerts

    if prior_val == 0:
        alerts.append(
            {
                "code": "DIVIDE_BY_ZERO_PREV_PERIOD",
                "severity": "warn",
                "metric": metric_name,
                "period": period_label,
                "message": f"Prior period base is 0 for {metric_name} at {period_label}; YoY omitted.",
            }
        )
        return None, alerts

    yoy_pct = round(((float(current_val) - float(prior_val)) / abs(float(prior_val))) * 100.0, 2)

    if (current_val > 0 and prior_val < 0) or (current_val < 0 and prior_val > 0):
        alerts.append(
            {
                "code": "ANOMALY_SIGN_FLIP",
                "severity": "warn",
                "metric": metric_name,
                "period": period_label,
                "yoy_pct": yoy_pct,
                "message": f"{metric_name} flipped sign at {period_label} ({prior_val} -> {current_val}).",
            }
        )
    elif abs(yoy_pct) >= spike_threshold_pct:
        alerts.append(
            {
                "code": "ANOMALY_YOY_SPIKE",
                "severity": "info" if yoy_pct > 0 else "warn",
                "metric": metric_name,
                "period": period_label,
                "yoy_pct": yoy_pct,
                "message": f"{metric_name} moved {yoy_pct:+.2f}% YoY at {period_label}.",
            }
        )
    return yoy_pct, alerts


def compute_yoy_series(
    records: list[dict[str, Any]],
    metric_keys: tuple[str, ...] = ("revenue", "net_income", "eps_diluted", "operating_cash_flow"),
    period_type: str = "annual",
    spike_threshold_pct: float = 50.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Attach YoY metrics and anomaly alerts across an ascending period series."""
    enriched = [dict(row) for row in records]
    all_alerts: list[dict[str, Any]] = []

    for idx, row in enumerate(enriched):
        curr_end = _parse_date(row.get("end"))
        prior_row: dict[str, Any] | None = None

        if period_type == "annual" and idx > 0:
            prior_row = enriched[idx - 1]
        elif period_type == "quarter" and curr_end is not None:
            best_diff = 9999
            for prev_idx in range(idx):
                prev_end = _parse_date(enriched[prev_idx].get("end"))
                if prev_end is None:
                    continue
                delta_days = (curr_end - prev_end).days
                if 320 <= delta_days <= 410 and abs(delta_days - 365) < best_diff:
                    best_diff = abs(delta_days - 365)
                    prior_row = enriched[prev_idx]

        yoy_map: dict[str, float | None] = {}
        period_label = str(row.get("period_label") or row.get("end") or f"idx-{idx}")
        for key in metric_keys:
            yoy_val, alerts = compute_yoy_change(
                row.get(key),
                prior_row.get(key) if prior_row else None,
                key,
                period_label,
                spike_threshold_pct=spike_threshold_pct,
            )
            yoy_map[f"{key}_yoy_pct"] = yoy_val
            all_alerts.extend(alerts)

        rev = row.get("revenue")
        ni = row.get("net_income")
        if rev not in (None, 0) and ni is not None:
            row["net_margin_pct"] = round((float(ni) / float(rev)) * 100.0, 2)
        else:
            row["net_margin_pct"] = None
            if rev == 0 and ni is not None:
                all_alerts.append(
                    {
                        "code": "DIVIDE_BY_ZERO_REVENUE",
                        "severity": "warn",
                        "metric": "net_margin_pct",
                        "period": period_label,
                        "message": f"Revenue is 0 at {period_label}; net margin omitted.",
                    }
                )
        row["yoy"] = yoy_map
    return enriched, all_alerts


def _collect_deduped_facts(
    us_gaap: dict[str, Any],
    tag_names: list[str],
    unit: str,
    min_days: int,
    max_days: int,
    allowed_forms: tuple[str, ...],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Collect XBRL facts within a duration window, keeping latest filed per (start, end)."""
    by_period: dict[tuple[str, str], dict[str, Any]] = {}
    # Iterate lowest-priority tags first so higher-priority tags override on tie/same period.
    for priority_idx, tag in enumerate(reversed(tag_names)):
        items = us_gaap.get(tag, {}).get("units", {}).get(unit, [])
        for item in items:
            if item.get("form") not in allowed_forms:
                continue
            days = _period_days(item)
            if days is None or not (min_days <= days <= max_days):
                continue
            start_str = str(item.get("start"))
            end_str = str(item.get("end"))
            key = (start_str, end_str)
            candidate_rank = (
                str(item.get("filed") or ""),
                priority_idx,
                int(item.get("fy") or 0),
            )
            existing = by_period.get(key)
            if existing is None or candidate_rank > existing["_rank"]:
                by_period[key] = {
                    "val": item.get("val"),
                    "start": start_str,
                    "end": end_str,
                    "filed": item.get("filed"),
                    "form": item.get("form"),
                    "fy": item.get("fy"),
                    "fp": item.get("fp"),
                    "frame": item.get("frame"),
                    "tag": tag,
                    "accn": item.get("accn"),
                    "_rank": candidate_rank,
                }
    return by_period


def _derive_quarterly_ocf(us_gaap: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract discrete quarterly OCF or derive standalone quarters from YTD 10-Q cash flows."""
    discrete = _collect_deduped_facts(
        us_gaap,
        METRIC_TAGS["operating_cash_flow"][1],
        "USD",
        70,
        105,
        ("10-Q", "10-K"),
    )
    by_end: dict[str, dict[str, Any]] = {}
    for (_, end_str), fact in discrete.items():
        fact_copy = {k: v for k, v in fact.items() if k != "_rank"}
        fact_copy["derived_from_ytd"] = False
        by_end[end_str] = fact_copy

    ytd = _collect_deduped_facts(
        us_gaap,
        METRIC_TAGS["operating_cash_flow"][1],
        "USD",
        150,
        295,
        ("10-Q",),
    )
    # Combine Q1 (70-105d) and YTD (150-295d) by start date to compute standalone Q2/Q3.
    by_start: dict[str, list[dict[str, Any]]] = {}
    for fact in list(discrete.values()) + list(ytd.values()):
        by_start.setdefault(fact["start"], []).append(fact)

    for start_str, rows in by_start.items():
        ordered = sorted(rows, key=lambda r: r["end"])
        for idx in range(1, len(ordered)):
            prev_row = ordered[idx - 1]
            curr_row = ordered[idx]
            end_str = curr_row["end"]
            if end_str in by_end:
                continue
            prev_end = _parse_date(prev_row["end"])
            curr_end = _parse_date(end_str)
            if prev_end is None or curr_end is None:
                continue
            gap = (curr_end - prev_end).days
            if 70 <= gap <= 105:
                by_end[end_str] = {
                    "val": curr_row["val"] - prev_row["val"],
                    "start": prev_row["end"],
                    "end": end_str,
                    "filed": curr_row.get("filed"),
                    "form": curr_row.get("form"),
                    "fy": curr_row.get("fy"),
                    "fp": curr_row.get("fp"),
                    "frame": curr_row.get("frame"),
                    "tag": curr_row.get("tag"),
                    "accn": curr_row.get("accn"),
                    "derived_from_ytd": True,
                }
    return by_end


def _pick_closest_by_end(
    facts_by_end: dict[str, dict[str, Any]], target_end: str, tolerance_days: int = 6
) -> dict[str, Any] | None:
    if target_end in facts_by_end:
        return facts_by_end[target_end]
    target_date = _parse_date(target_end)
    if target_date is None:
        return None
    best: dict[str, Any] | None = None
    best_dist = tolerance_days + 1
    for end_str, fact in facts_by_end.items():
        cand = _parse_date(end_str)
        if cand is None:
            continue
        dist = abs((cand - target_date).days)
        if dist < best_dist:
            best_dist = dist
            best = fact
    return best


def extract_xbrl_metrics(
    companyfacts: dict[str, Any],
    period_type: str = "annual",
    limit: int = 4,
    spike_threshold_pct: float = 50.0,
) -> dict[str, Any]:
    """Extract revenue, net income, diluted EPS, OCF, and YoY series from SEC companyfacts JSON."""
    if period_type not in ("annual", "quarter"):
        raise ValueError(f"Unsupported period_type '{period_type}'. Expected 'annual' or 'quarter'.")

    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    min_days, max_days = (330, 385) if period_type == "annual" else (70, 105)
    allowed_forms = ("10-K",) if period_type == "annual" else ("10-Q", "10-K")

    metric_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for metric_name, (unit, tags) in METRIC_TAGS.items():
        if metric_name == "operating_cash_flow" and period_type == "quarter":
            metric_maps[metric_name] = _derive_quarterly_ocf(us_gaap)
            continue
        collected = _collect_deduped_facts(us_gaap, tags, unit, min_days, max_days, allowed_forms)
        by_end: dict[str, dict[str, Any]] = {}
        for (_, end_str), fact in sorted(collected.items(), key=lambda kv: kv[1]["_rank"]):
            by_end[end_str] = {k: v for k, v in fact.items() if k != "_rank"}
        metric_maps[metric_name] = by_end

    # Anchor periods on revenue end dates so rows align cleanly.
    anchor_ends = sorted(metric_maps["revenue"].keys())
    records: list[dict[str, Any]] = []
    for end_str in anchor_ends:
        rev_fact = metric_maps["revenue"][end_str]
        ni_fact = _pick_closest_by_end(metric_maps["net_income"], end_str)
        eps_fact = _pick_closest_by_end(metric_maps["eps_diluted"], end_str)
        ocf_fact = _pick_closest_by_end(metric_maps["operating_cash_flow"], end_str)

        end_dt = _parse_date(end_str)
        if period_type == "annual":
            period_label = rev_fact.get("frame") or f"FY{end_str[:4]}"
        else:
            frame = rev_fact.get("frame")
            if frame:
                period_label = frame
            elif end_dt is not None:
                q_num = ((end_dt.month - 1) // 3) + 1
                period_label = f"CY{end_dt.year}Q{q_num}"
            else:
                period_label = end_str

        records.append(
            {
                "period_label": period_label,
                "start": rev_fact.get("start"),
                "end": end_str,
                "filed": rev_fact.get("filed"),
                "form": rev_fact.get("form"),
                "revenue": rev_fact.get("val"),
                "net_income": ni_fact.get("val") if ni_fact else None,
                "eps_diluted": eps_fact.get("val") if eps_fact else None,
                "operating_cash_flow": ocf_fact.get("val") if ocf_fact else None,
                "xbrl_tags": {
                    "revenue": rev_fact.get("tag"),
                    "net_income": ni_fact.get("tag") if ni_fact else None,
                    "eps_diluted": eps_fact.get("tag") if eps_fact else None,
                    "operating_cash_flow": ocf_fact.get("tag") if ocf_fact else None,
                    "ocf_derived_from_ytd": bool(ocf_fact.get("derived_from_ytd")) if ocf_fact else False,
                },
            }
        )

    # Fetch 1 extra prior period before trimming to `limit` so oldest displayed row still has YoY.
    window_records = records[-(limit + 1) :] if limit > 0 else records
    enriched, alerts = compute_yoy_series(
        window_records, period_type=period_type, spike_threshold_pct=spike_threshold_pct
    )
    trimmed = enriched[-limit:] if limit > 0 else enriched
    visible_labels = {row["period_label"] for row in trimmed}
    visible_alerts = [a for a in alerts if a.get("period") in visible_labels]

    return {
        "entity_name": companyfacts.get("entityName"),
        "cik": str(companyfacts.get("cik", "")).zfill(10),
        "period_type": period_type,
        "periods": trimmed,
        "latest": trimmed[-1] if trimmed else None,
        "alerts": visible_alerts,
    }


def extract_recent_filings(
    submissions: dict[str, Any],
    form_types: list[str] | tuple[str, ...] = ("10-K", "10-Q"),
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Parse recent SEC EDGAR submissions into structured filing records."""
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    report_dates = recent.get("reportDate", [])
    accns = recent.get("accessionNumber", [])
    docs = recent.get("primaryDocument", [])
    descs = recent.get("primaryDocDescription", [])
    cik_num = str(submissions.get("cik", "")).lstrip("0") or "0"
    allowed = set(form_types)

    results: list[dict[str, Any]] = []
    for idx, form in enumerate(forms):
        if allowed and form not in allowed:
            continue
        accn = accns[idx] if idx < len(accns) else ""
        doc = docs[idx] if idx < len(docs) else ""
        accn_no_dash = accn.replace("-", "")
        edgar_url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik_num}/{accn_no_dash}/{doc}"
            if accn_no_dash and doc
            else None
        )
        results.append(
            {
                "form": form,
                "filing_date": dates[idx] if idx < len(dates) else None,
                "report_date": report_dates[idx] if idx < len(report_dates) else None,
                "accession_number": accn,
                "primary_document": doc,
                "description": descs[idx] if idx < len(descs) else "",
                "edgar_url": edgar_url,
            }
        )
        if len(results) >= limit:
            break
    return results


class SecEdgarClient:
    """Client supporting both live SEC EDGAR REST calls and deterministic local snapshots."""

    def __init__(
        self,
        snapshot_dir: Path | str | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        min_interval_sec: float = 0.2,
    ) -> None:
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else DEFAULT_SNAPSHOT_DIR
        self.user_agent = user_agent
        self.min_interval_sec = min_interval_sec
        self._last_request_ts = 0.0

    def resolve_ticker(self, ticker: str) -> dict[str, str]:
        """Resolve ticker symbol to zero-padded 10-digit SEC CIK and metadata."""
        sym = ticker.strip().upper()
        if sym in TICKER_REGISTRY:
            meta = dict(TICKER_REGISTRY[sym])
            meta["ticker"] = sym
            return meta
        raise ValueError(
            f"Ticker '{ticker}' is not in the built-in registry ({', '.join(TICKER_REGISTRY)})."
        )

    def _http_get_json(self, url: str, timeout: float = 20.0) -> dict[str, Any]:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                self._last_request_ts = time.monotonic()
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"SEC EDGAR HTTP {exc.code} for {url}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"SEC EDGAR network error for {url}: {exc.reason}") from exc

    def _load_snapshot(self, ticker: str, kind: str) -> dict[str, Any]:
        path = self.snapshot_dir / f"{ticker.upper()}_{kind}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing SEC snapshot fixture: {path}")
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def fetch_submissions(self, ticker: str, source: str = "snapshot") -> tuple[dict[str, Any], str]:
        """Fetch SEC submissions metadata from snapshot, live SEC EDGAR, or auto fallback."""
        meta = self.resolve_ticker(ticker)
        sym = meta["ticker"]
        cik = meta["cik"]
        if source == "snapshot":
            return self._load_snapshot(sym, "submissions"), "snapshot"
        if source == "live":
            url = f"https://data.sec.gov/submissions/CIK{cik}.json"
            return self._http_get_json(url), "live_sec_edgar"
        if source == "auto":
            try:
                url = f"https://data.sec.gov/submissions/CIK{cik}.json"
                return self._http_get_json(url, timeout=8.0), "live_sec_edgar"
            except Exception:
                return self._load_snapshot(sym, "submissions"), "snapshot_fallback"
        raise ValueError(f"Unsupported source '{source}'. Expected 'snapshot', 'live', or 'auto'.")

    def fetch_companyfacts(self, ticker: str, source: str = "snapshot") -> tuple[dict[str, Any], str]:
        """Fetch SEC XBRL companyfacts JSON from snapshot, live SEC EDGAR, or auto fallback."""
        meta = self.resolve_ticker(ticker)
        sym = meta["ticker"]
        cik = meta["cik"]
        if source == "snapshot":
            return self._load_snapshot(sym, "companyfacts"), "snapshot"
        if source == "live":
            url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
            return self._http_get_json(url), "live_sec_edgar"
        if source == "auto":
            try:
                url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
                return self._http_get_json(url, timeout=10.0), "live_sec_edgar"
            except Exception:
                return self._load_snapshot(sym, "companyfacts"), "snapshot_fallback"
        raise ValueError(f"Unsupported source '{source}'. Expected 'snapshot', 'live', or 'auto'.")
