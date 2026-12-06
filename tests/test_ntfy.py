"""Unit tests for the ntfy.sh push notification client."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import httpx
import pytest

from inbox_triage.models import (
    ExecutiveBriefing,
    TriageCategory,
    TriagedThread,
    TriageRunReport,
)
from inbox_triage.notify.ntfy import NtfyClient, build_brief_notification
from tests.conftest import make_email_thread


def _make_report(*, categories: list[TriageCategory], headline: str | None = None, muted: int = 0) -> TriageRunReport:
    started = datetime(2026, 12, 6, 13, 30, 0, tzinfo=UTC)
    items = [
        TriagedThread(
            thread=make_email_thread(thread_id=f"thr-{idx}", subject=f"Subject {idx}"),
            category=cat,
            confidence=0.95,
            summary=f"Summary {idx}",
        )
        for idx, cat in enumerate(categories)
    ]
    return TriageRunReport(
        run_id="run-ntfy-1",
        started_at=started,
        completed_at=started + timedelta(seconds=15),
        timezone="America/Los_Angeles",
        total_threads_fetched=len(items),
        muted_skipped_count=muted,
        triaged_threads=items,
        briefing=ExecutiveBriefing(headline=headline, executive_summary="Summary.") if headline else None,
    )


class TestBuildBriefNotification:
    def test_inbox_zero_low_priority(self) -> None:
        report = _make_report(categories=[], muted=3)
        title, body, priority, tags = build_brief_notification(report)

        assert title == "Morning Brief: Inbox Zero"
        assert "No new unread emails" in body
        assert "3 muted skipped" in body
        assert priority == "2"
        assert tags == "sparkles"

    def test_urgent_escalates_priority_and_includes_headline(self) -> None:
        report = _make_report(
            categories=[TriageCategory.URGENT, TriageCategory.ACTION_REQUIRED, TriageCategory.FYI],
            headline="Contract deadline at noon",
            muted=1,
        )
        title, body, priority, tags = build_brief_notification(report)

        assert title == "Morning Brief: 1 Urgent, 1 Action"
        assert "Contract deadline at noon" in body
        assert "1 Urgent · 1 Action · 0 Tech · 1 FYI · 1 Filtered" in body
        assert priority == "4"
        assert tags == "rotating_light"

    def test_action_only_uses_default_priority(self) -> None:
        report = _make_report(categories=[TriageCategory.ACTION_REQUIRED])
        title, _body, priority, tags = build_brief_notification(report)

        assert title == "Morning Brief: 1 Action Required"
        assert priority == "3"
        assert tags == "mailbox_with_mail"


class TestNtfyClient:
    def test_empty_topic_raises(self) -> None:
        with pytest.raises(ValueError, match="NTFY_TOPIC"):
            NtfyClient("   ")

    def test_send_brief_notification_sets_headers_and_click_url(self) -> None:
        captured: list[httpx.Request] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, text="ok")

        http_client = httpx.Client(transport=httpx.MockTransport(_handler))
        client = NtfyClient(
            "gmail-brief-secret123",
            server_url="https://ntfy.sh/",
            token="tk_test",
            http_client=http_client,
        )
        report = _make_report(categories=[TriageCategory.URGENT], headline="Urgent wire approval")

        result = client.send_brief_notification(
            report, brief_url="https://bot.example.run.app/brief?token=xyz"
        )

        assert len(captured) == 1
        req = captured[0]
        assert str(req.url) == "https://ntfy.sh/gmail-brief-secret123"
        assert req.headers["Title"] == "Morning Brief: 1 Urgent"
        assert req.headers["Priority"] == "4"
        assert req.headers["Tags"] == "rotating_light"
        assert req.headers["Click"] == "https://bot.example.run.app/brief?token=xyz"
        assert "Open Brief" in req.headers["Actions"]
        assert req.headers["Authorization"] == "Bearer tk_test"
        assert "Urgent wire approval" in req.content.decode("utf-8")
        assert result["priority"] == "4"
        http_client.close()

    def test_retries_on_429_and_503_and_sends_error_alert(self) -> None:
        responses = [
            httpx.Response(429, headers={"Retry-After": "0.5"}, text="slow down"),
            httpx.Response(503, text="unavailable"),
            httpx.Response(200, text="ok"),
        ]
        captured: list[httpx.Request] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return responses.pop(0)

        http_client = httpx.Client(transport=httpx.MockTransport(_handler))
        client = NtfyClient("gmail-brief-test", max_retries=3, http_client=http_client)

        with patch("inbox_triage.notify.ntfy.time.sleep") as mock_sleep:
            client.send_error_notification("RefreshError: invalid_grant")

        assert len(captured) == 3
        assert [c.args[0] for c in mock_sleep.call_args_list] == [0.5, 2.0]
        assert captured[-1].headers["Title"] == "Morning Brief failed"
        assert captured[-1].headers["Priority"] == "4"
        assert captured[-1].headers["Tags"] == "warning"
        http_client.close()
