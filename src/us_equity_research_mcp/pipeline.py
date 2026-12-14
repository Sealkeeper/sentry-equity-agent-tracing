"""Prefect-style DAG orchestrator with idempotent execution, retries, and lineage audit."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .sec_edgar import SecEdgarClient, extract_recent_filings, extract_xbrl_metrics


DEFAULT_RUNS_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "runs"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class TransientPipelineError(RuntimeError):
    """Simulated or network transient error eligible for DAG task retry."""


class PipelineOrchestrator:
    """Executes SEC EDGAR research DAGs with Prefect-style retries, idempotency, and lineage."""

    DAG_EDGES: list[tuple[str, str]] = [
        ("resolve_cik", "fetch_submissions"),
        ("resolve_cik", "fetch_companyfacts"),
        ("fetch_submissions", "extract_xbrl_metrics"),
        ("fetch_companyfacts", "extract_xbrl_metrics"),
        ("extract_xbrl_metrics", "persist_lineage_audit"),
    ]

    def __init__(
        self,
        client: SecEdgarClient | None = None,
        runs_dir: Path | str | None = None,
        retry_delay_sec: float = 0.02,
    ) -> None:
        self.client = client or SecEdgarClient()
        self.runs_dir = Path(runs_dir) if runs_dir else DEFAULT_RUNS_DIR
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.retry_delay_sec = retry_delay_sec
        self._idempotency_cache: dict[str, dict[str, Any]] = {}
        self._runs_memory: list[dict[str, Any]] = []

    def _run_task(
        self,
        task_name: str,
        fn: Callable[[], Any],
        upstream: list[str],
        max_retries: int = 2,
    ) -> tuple[Any, dict[str, Any]]:
        """Execute a DAG node with retry state tracking and millisecond timing."""
        attempts: list[dict[str, Any]] = []
        started_at = _utc_now_iso()
        t0 = time.perf_counter()
        last_exc: Exception | None = None

        for attempt_num in range(1, max_retries + 2):
            a_t0 = time.perf_counter()
            try:
                result = fn()
                a_ms = round((time.perf_counter() - a_t0) * 1000.0, 3)
                attempts.append(
                    {
                        "attempt": attempt_num,
                        "state": "COMPLETED",
                        "duration_ms": a_ms,
                    }
                )
                total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                task_record = {
                    "task": task_name,
                    "upstream": upstream,
                    "state": "COMPLETED",
                    "attempts": attempt_num,
                    "retries_used": attempt_num - 1,
                    "started_at": started_at,
                    "duration_ms": total_ms,
                    "attempt_history": attempts,
                    "output_sha256": _sha256_json(result)[:16],
                }
                return result, task_record
            except Exception as exc:
                last_exc = exc
                a_ms = round((time.perf_counter() - a_t0) * 1000.0, 3)
                is_final = attempt_num > max_retries
                attempts.append(
                    {
                        "attempt": attempt_num,
                        "state": "FAILED" if is_final else "RETRYING",
                        "duration_ms": a_ms,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                if not is_final and self.retry_delay_sec > 0:
                    time.sleep(self.retry_delay_sec * attempt_num)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        failed_record = {
            "task": task_name,
            "upstream": upstream,
            "state": "FAILED",
            "attempts": len(attempts),
            "retries_used": max(0, len(attempts) - 1),
            "started_at": started_at,
            "duration_ms": total_ms,
            "attempt_history": attempts,
            "error": f"{type(last_exc).__name__}: {last_exc}" if last_exc else "Unknown failure",
        }
        raise RuntimeError(json.dumps(failed_record))

    def run_equity_flow(
        self,
        ticker: str,
        period_type: str = "annual",
        limit: int = 4,
        source: str = "snapshot",
        max_retries: int = 2,
        simulate_transient_failures: int = 0,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Run the full equity research DAG for a ticker with idempotency and lineage persistence."""
        sym = ticker.strip().upper()
        idem_payload = {
            "flow": "us_equity_edgar_flow",
            "ticker": sym,
            "period_type": period_type,
            "limit": limit,
            "source": source,
        }
        idempotency_key = _sha256_json(idem_payload)[:20]

        if not force_refresh and simulate_transient_failures == 0 and idempotency_key in self._idempotency_cache:
            cached = dict(self._idempotency_cache[idempotency_key])
            cached_run_id = f"run-{uuid.uuid4().hex[:12]}"
            audit_copy = dict(cached["lineage"])
            audit_copy["run_id"] = cached_run_id
            audit_copy["cache_hit"] = True
            audit_copy["cached_from_run_id"] = cached["lineage"]["run_id"]
            audit_copy["finished_at"] = _utc_now_iso()
            audit_copy["tasks"] = [
                {**t, "state": "CACHED", "duration_ms": 0.0} for t in cached["lineage"]["tasks"]
            ]
            self._persist_run_record(audit_copy)
            return {
                **cached,
                "cache_hit": True,
                "lineage": audit_copy,
            }

        run_id = f"run-{uuid.uuid4().hex[:12]}"
        flow_started = _utc_now_iso()
        flow_t0 = time.perf_counter()
        tasks_log: list[dict[str, Any]] = []
        remaining_failures = max(0, int(simulate_transient_failures))

        try:
            meta, t_resolve = self._run_task(
                "resolve_cik",
                lambda: self.client.resolve_ticker(sym),
                upstream=[],
                max_retries=0,
            )
            tasks_log.append(t_resolve)

            sub_res, t_sub = self._run_task(
                "fetch_submissions",
                lambda: self.client.fetch_submissions(sym, source=source),
                upstream=["resolve_cik"],
                max_retries=max_retries,
            )
            submissions, sub_origin = sub_res
            tasks_log.append(t_sub)

            def _fetch_cf_with_fault_injection() -> tuple[dict[str, Any], str]:
                nonlocal remaining_failures
                if remaining_failures > 0:
                    remaining_failures -= 1
                    raise TransientPipelineError(
                        f"Simulated upstream 503 throttling for {sym} companyfacts"
                    )
                return self.client.fetch_companyfacts(sym, source=source)

            cf_res, t_cf = self._run_task(
                "fetch_companyfacts",
                _fetch_cf_with_fault_injection,
                upstream=["resolve_cik"],
                max_retries=max_retries,
            )
            companyfacts, cf_origin = cf_res
            tasks_log.append(t_cf)

            metrics_bundle, t_extract = self._run_task(
                "extract_xbrl_metrics",
                lambda: {
                    "metrics": extract_xbrl_metrics(
                        companyfacts, period_type=period_type, limit=limit
                    ),
                    "recent_filings": extract_recent_filings(submissions, limit=6),
                },
                upstream=["fetch_submissions", "fetch_companyfacts"],
                max_retries=0,
            )
            tasks_log.append(t_extract)

            flow_duration_ms = round((time.perf_counter() - flow_t0) * 1000.0, 3)
            lineage_record: dict[str, Any] = {
                "run_id": run_id,
                "flow_name": "us_equity_edgar_flow",
                "ticker": sym,
                "cik": meta["cik"],
                "period_type": period_type,
                "source_requested": source,
                "source_resolved": {"submissions": sub_origin, "companyfacts": cf_origin},
                "idempotency_key": idempotency_key,
                "cache_hit": False,
                "state": "COMPLETED",
                "started_at": flow_started,
                "finished_at": _utc_now_iso(),
                "duration_ms": flow_duration_ms,
                "dag_edges": self.DAG_EDGES,
                "tasks": tasks_log,
                "input_sha256": _sha256_json(idem_payload)[:16],
                "output_sha256": _sha256_json(metrics_bundle["metrics"])[:16],
                "alert_count": len(metrics_bundle["metrics"].get("alerts", [])),
            }

            audit_path, t_persist = self._run_task(
                "persist_lineage_audit",
                lambda: self._persist_run_record(lineage_record),
                upstream=["extract_xbrl_metrics"],
                max_retries=0,
            )
            tasks_log.append(t_persist)
            # Re-persist once so persist_lineage_audit's own task log is included on disk.
            lineage_record["audit_file"] = str(audit_path)
            self._write_run_file(lineage_record)

            output = {
                "ticker": sym,
                "company_name": meta["name"],
                "sector": meta["sector"],
                "cik": meta["cik"],
                "cache_hit": False,
                "metrics": metrics_bundle["metrics"],
                "recent_filings": metrics_bundle["recent_filings"],
                "lineage": lineage_record,
            }
            self._idempotency_cache[idempotency_key] = output
            return output
        except Exception as exc:
            # Record failed task into lineage audit for observability before re-raising.
            try:
                failed_task = json.loads(str(exc))
                if isinstance(failed_task, dict) and "task" in failed_task:
                    tasks_log.append(failed_task)
            except Exception:
                pass
            failed_lineage = {
                "run_id": run_id,
                "flow_name": "us_equity_edgar_flow",
                "ticker": sym,
                "period_type": period_type,
                "source_requested": source,
                "idempotency_key": idempotency_key,
                "cache_hit": False,
                "state": "FAILED",
                "started_at": flow_started,
                "finished_at": _utc_now_iso(),
                "duration_ms": round((time.perf_counter() - flow_t0) * 1000.0, 3),
                "dag_edges": self.DAG_EDGES,
                "tasks": tasks_log,
                "error": str(exc),
            }
            self._persist_run_record(failed_lineage)
            raise RuntimeError(f"Flow {run_id} failed for {sym}: {exc}") from exc

    def _write_run_file(self, record: dict[str, Any]) -> Path:
        file_path = self.runs_dir / f"{record['run_id']}.json"
        with file_path.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, ensure_ascii=False)
        return file_path

    def _persist_run_record(self, record: dict[str, Any]) -> str:
        path = self._write_run_file(record)
        self._runs_memory.append(record)
        return str(path)

    def inspect_lineage(
        self,
        run_id: str | None = None,
        ticker: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Query persisted DAG lineage runs by run_id or ticker."""
        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for item in reversed(self._runs_memory):
            rid = item.get("run_id")
            if rid and rid not in seen_ids:
                records.append(item)
                seen_ids.add(rid)

        if self.runs_dir.exists():
            files = sorted(
                self.runs_dir.glob("run-*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for path in files:
                try:
                    with path.open("r", encoding="utf-8") as handle:
                        data = json.load(handle)
                    rid = data.get("run_id")
                    if rid and rid not in seen_ids:
                        records.append(data)
                        seen_ids.add(rid)
                except Exception:
                    continue

        if run_id:
            records = [r for r in records if r.get("run_id") == run_id]
        if ticker:
            sym = ticker.strip().upper()
            records = [r for r in records if r.get("ticker") == sym]

        sliced = records[: max(1, limit)]
        return {
            "total_matched": len(records),
            "returned": len(sliced),
            "runs": sliced,
        }
