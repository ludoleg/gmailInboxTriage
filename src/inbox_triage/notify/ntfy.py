"""Lightweight ntfy.sh push notification client for Morning Brief and failure alerts."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from inbox_triage.models import TriageCategory, TriageRunReport

logger = logging.getLogger(__name__)


def build_brief_notification(report: TriageRunReport) -> tuple[str, str, str, str]:
    """Return (title, body, priority, tags) for an ntfy push notification."""
    if report.total_threads_fetched == 0:
        title = "Morning Brief: Inbox Zero"
        body = "No new unread emails since the last triage run."
        if report.muted_skipped_count:
            body += f" ({report.muted_skipped_count} muted skipped.)"
        return title, body, "2", "sparkles"

    urgent = report.by_category(TriageCategory.URGENT)
    action = report.by_category(TriageCategory.ACTION_REQUIRED)
    tech = report.by_category(TriageCategory.TECHNICAL_ALERT)
    fyi = report.by_category(TriageCategory.FYI)
    filtered = (
        len(report.by_category(TriageCategory.NEWSLETTER))
        + len(report.by_category(TriageCategory.PROMO_NOISE))
        + report.muted_skipped_count
    )

    if urgent:
        title = f"Morning Brief: {len(urgent)} Urgent"
        if action:
            title += f", {len(action)} Action"
        priority = "4"
        tags = "rotating_light"
    elif action:
        title = f"Morning Brief: {len(action)} Action Required"
        priority = "3"
        tags = "mailbox_with_mail"
    else:
        title = f"Morning Brief: {report.total_threads_fetched} Triaged"
        priority = "3"
        tags = "mailbox_with_mail"

    summary_parts = [
        f"{len(urgent)} Urgent",
        f"{len(action)} Action",
        f"{len(tech)} Tech",
        f"{len(fyi)} FYI",
        f"{filtered} Filtered",
    ]
    counts_line = " · ".join(summary_parts)

    if report.briefing and report.briefing.headline:
        body = f"{report.briefing.headline}\n{counts_line}"
    else:
        body = counts_line

    return title, body, priority, tags


class NtfyClient:
    """Posts push notifications to ntfy.sh (or a self-hosted ntfy server)."""

    def __init__(
        self,
        topic: str,
        *,
        server_url: str = "https://ntfy.sh",
        token: str | None = None,
        timeout_s: float = 15.0,
        max_retries: int = 3,
        http_client: httpx.Client | None = None,
    ) -> None:
        cleaned = topic.strip().strip("/")
        if not cleaned:
            raise ValueError("NTFY_TOPIC must not be empty.")
        self.topic = cleaned
        self.server_url = server_url.rstrip("/")
        self.token = token.strip() if token else None
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._http_client = http_client

    @property
    def endpoint(self) -> str:
        return f"{self.server_url}/{self.topic}"

    def _post(self, *, title: str, body: str, priority: str, tags: str, click_url: str | None = None) -> None:
        headers: dict[str, str] = {
            "Title": title,
            "Priority": priority,
            "Tags": tags,
        }
        if click_url:
            headers["Click"] = click_url
            headers["Actions"] = f"view, Open Brief, {click_url}"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        client = self._http_client or httpx.Client(timeout=self.timeout_s)
        close_after = self._http_client is None
        backoff = 1.0
        try:
            for attempt in range(1, self.max_retries + 1):
                resp = client.post(self.endpoint, content=body.encode("utf-8"), headers=headers)
                if 200 <= resp.status_code < 300:
                    logger.info("Sent ntfy notification to topic %s (title=%r).", self.topic, title)
                    return
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    retry_after = float(resp.headers.get("Retry-After", backoff))
                    time.sleep(retry_after)
                    backoff *= 2.0
                    continue
                raise RuntimeError(f"ntfy HTTP {resp.status_code}: {resp.text[:300]}")
        finally:
            if close_after:
                client.close()

    def send_brief_notification(
        self,
        report: TriageRunReport,
        *,
        brief_url: str | None = None,
    ) -> dict[str, Any]:
        """Send a Morning Brief summary push notification linking directly to the Web Brief."""
        title, body, priority, tags = build_brief_notification(report)
        self._post(title=title, body=body, priority=priority, tags=tags, click_url=brief_url)
        return {"title": title, "body": body, "priority": priority, "tags": tags, "click_url": brief_url}

    def send_error_notification(self, error_message: str) -> None:
        """Send a high-priority push alert when a scheduled triage run fails."""
        snippet = error_message.strip()
        if len(snippet) > 400:
            snippet = snippet[:399].rstrip() + "…"
        self._post(
            title="Morning Brief failed",
            body=f"Scheduled triage run failed: {snippet}",
            priority="4",
            tags="warning",
        )
