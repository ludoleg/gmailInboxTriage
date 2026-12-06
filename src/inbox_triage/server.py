"""FastAPI server for the Morning Brief web UI and triage action endpoints."""

from __future__ import annotations

import hmac
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from inbox_triage.config import Settings
from inbox_triage.gmail.client import GmailClient
from inbox_triage.gmail.workspace import GoogleWorkspaceClient
from inbox_triage.pipeline.actions import ActionService
from inbox_triage.state import StateStore, create_state_store


class BriefActionRequest(BaseModel):
    action: str
    thread_id: str = ""
    sender_email: str = ""


_BRIEF_HTML_PATH = Path(__file__).resolve().parent / "web" / "brief.html"


def _default_cloud_run_job_trigger(settings: Settings, since_hours: int | None) -> str:
    """Trigger the Cloud Run Job asynchronously via Cloud Run Jobs API."""
    from google.cloud import run_v2

    client = run_v2.JobsClient()
    job_name = (
        f"projects/{settings.gcp_project_id}/locations/{settings.gcp_region}"
        f"/jobs/{settings.cloud_run_job_name}"
    )
    overrides = None
    if since_hours is not None:
        overrides = run_v2.RunJobRequest.Overrides(
            container_overrides=[
                run_v2.RunJobRequest.Overrides.ContainerOverride(
                    args=["run", "--since-hours", str(since_hours), "--ignore-watermark"]
                )
            ]
        )
    req = run_v2.RunJobRequest(name=job_name, overrides=overrides)
    op = client.run_job(request=req)
    op_name = getattr(op, "operation", None)
    return str(getattr(op_name, "name", "triggered"))


def create_app(
    *,
    settings: Settings | None = None,
    store: StateStore | None = None,
    action_service: ActionService | None = None,
    job_trigger: Callable[[int | None], str] | None = None,
) -> FastAPI:
    """Build the FastAPI application with injectable dependencies for clean testing."""
    cfg = settings or Settings()
    state_store = store or create_state_store(cfg)
    actions = action_service or ActionService(
        settings=cfg,
        store=state_store,
        gmail=GmailClient(cfg),
        workspace=GoogleWorkspaceClient(cfg),
    )

    app = FastAPI(title="Gmail Inbox Triage Morning Brief", version="0.3.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    def _require_brief_auth(token_query: str | None, token_header: str | None) -> None:
        """Gate private live brief endpoints behind INTERNAL_TASK_SECRET when configured."""
        expected = cfg.internal_task_secret
        if not expected:
            return
        supplied = token_header or token_query or ""
        if not supplied or not hmac.compare_digest(expected, supplied):
            raise HTTPException(status_code=401, detail="Brief access token required.")

    @app.get("/", response_class=HTMLResponse)
    @app.get("/brief", response_class=HTMLResponse)
    def brief_page() -> HTMLResponse:
        return HTMLResponse(_BRIEF_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api/brief/latest")
    def api_brief_latest(
        token: str | None = Query(default=None),
        x_brief_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_brief_auth(token, x_brief_token)
        report = state_store.get_latest_report()
        muted = state_store.list_muted_senders()
        return {
            "is_sample": False,
            "report": report.model_dump(mode="json") if report is not None else None,
            "muted_senders": [m.model_dump(mode="json") for m in muted],
        }

    @app.post("/api/brief/action")
    def api_brief_action(
        req: BriefActionRequest,
        token: str | None = Query(default=None),
        x_brief_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_brief_auth(token, x_brief_token)
        act = req.action.strip().lower()
        if act == "archive":
            outcome = actions.handle_archive(req.thread_id)
        elif act == "delete":
            outcome = actions.handle_delete(req.thread_id)
        elif act == "mute":
            outcome = actions.handle_mute(req.sender_email)
        elif act == "draft_reply":
            outcome = actions.handle_draft_reply(req.thread_id)
        elif act == "task_event":
            outcome = actions.handle_create_task_or_event(req.thread_id)
        elif act == "unmute":
            removed = state_store.unmute_sender(req.sender_email)
            return {
                "ok": True,
                "removed": removed,
                "status_badge": f"Unmuted {req.sender_email}",
            }
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported action: {req.action}")

        return {
            "ok": True,
            "action": outcome.action,
            "status_badge": outcome.status_badge,
            "message": outcome.message,
            "link_url": outcome.link_url,
            "resource_id": outcome.resource_id,
        }

    @app.post("/api/brief/trigger")
    def api_brief_trigger(
        token: str | None = Query(default=None),
        x_brief_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_brief_auth(token, x_brief_token)
        trigger_fn = job_trigger or (lambda h: _default_cloud_run_job_trigger(cfg, h))
        op = trigger_fn(None)
        return {"ok": True, "operation": op}

    return app
