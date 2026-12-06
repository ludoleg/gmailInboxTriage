"""Unit tests for the FastAPI Morning Brief server (/healthz, /brief, /api/brief/*)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from inbox_triage.config import Settings
from inbox_triage.pipeline.actions import ActionOutcome
from inbox_triage.server import create_app
from inbox_triage.state import SQLiteStateStore

INTERNAL_SECRET = "test-internal-task-secret"


def _server_settings(test_settings: Settings) -> Settings:
    return test_settings.model_copy(
        update={
            "internal_task_secret": INTERNAL_SECRET,
            "cloud_run_service_url": None,
        }
    )


class TestHealthz:
    def test_healthz_returns_ok(self, test_settings: Settings, tmp_path: Path) -> None:
        cfg = _server_settings(test_settings)
        app = create_app(
            settings=cfg,
            store=SQLiteStateStore(tmp_path / "state.db"),
            action_service=MagicMock(),
        )
        client = TestClient(app)

        resp = client.get("/healthz")

        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestMorningBriefWebUI:
    def test_brief_html_renders_at_root_and_brief(
        self, test_settings: Settings, tmp_path: Path
    ) -> None:
        cfg = _server_settings(test_settings)
        app = create_app(
            settings=cfg,
            store=SQLiteStateStore(tmp_path / "state.db"),
            action_service=MagicMock(),
        )
        client = TestClient(app)

        for path in ("/", "/brief"):
            resp = client.get(path)
            assert resp.status_code == 200
            assert "text/html" in resp.headers["content-type"]
            assert "Morning Brief" in resp.text

    def test_brief_api_requires_token_when_secret_configured(
        self, test_settings: Settings, tmp_path: Path
    ) -> None:
        cfg = _server_settings(test_settings)
        actions = MagicMock()
        actions.handle_delete.return_value = ActionOutcome(
            action="delete",
            status_badge="🗑️ Moved to Trash",
            message="🗑️ Moved to Trash",
            resource_id="thr-del-9",
        )
        app = create_app(
            settings=cfg,
            store=SQLiteStateStore(tmp_path / "state.db"),
            action_service=actions,
        )
        client = TestClient(app)

        assert client.get("/api/brief/latest").status_code == 401
        assert (
            client.post("/api/brief/action", json={"action": "delete", "thread_id": "thr-del-9"}).status_code
            == 401
        )

        ok_latest = client.get("/api/brief/latest", headers={"X-Brief-Token": INTERNAL_SECRET})
        assert ok_latest.status_code == 200
        assert ok_latest.json()["report"] is None

        ok_del = client.post(
            "/api/brief/action",
            json={"action": "delete", "thread_id": "thr-del-9"},
            headers={"X-Brief-Token": INTERNAL_SECRET},
        )
        assert ok_del.status_code == 200
        assert ok_del.json()["action"] == "delete"
        assert ok_del.json()["message"] == "🗑️ Moved to Trash"
        actions.handle_delete.assert_called_once_with("thr-del-9")

    def test_brief_trigger_dispatches_job(
        self, test_settings: Settings, tmp_path: Path
    ) -> None:
        cfg = _server_settings(test_settings)
        triggered: list[int | None] = []
        app = create_app(
            settings=cfg,
            store=SQLiteStateStore(tmp_path / "state.db"),
            action_service=MagicMock(),
            job_trigger=lambda h: (triggered.append(h), "op-123")[1],
        )
        client = TestClient(app)

        assert client.post("/api/brief/trigger").status_code == 401

        resp = client.post("/api/brief/trigger", headers={"X-Brief-Token": INTERNAL_SECRET})
        assert resp.status_code == 200
        assert resp.json() == {"ok": True, "operation": "op-123"}
        assert triggered == [None]
