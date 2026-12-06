# Gmail Inbox Triage Service (GCP Serverless · Morning Brief)

A serverless Gmail inbox triage & Morning Brief web assistant on **Google Cloud Platform**:
- **5:30 AM Pacific Scheduled Triage (`Cloud Run Job` + `Cloud Scheduler`)**: Triages unread Gmail threads through a concurrent 3-tier `google-genai` funnel (**`gemini-3.5-flash-lite` → `gemini-4-carbon` → `gemini-4-neon`**), persists the latest report to Firestore, and sends a mobile push notification via `ntfy.sh`.
- **Morning Brief Web UI & 1-Click Actions (`Cloud Run Service` + `Firestore`)**:
  - **✅ Archive**: Removes `INBOX` + `UNREAD` in Gmail.
  - **🗑️ Delete**: Moves the thread to Gmail Trash.
  - **📝 Draft Reply**: Uses `gemini-4-neon` to save a ready-to-send reply in **Gmail Drafts** (never auto-sends).
  - **📅 Task / Event**: Uses `gemini-4-carbon` to create a **Google Calendar Event** or **Google Task**.
  - **🔇 Mute Sender**: Adds the sender to Firestore `triage_muted_senders` so future runs filter them with zero LLM tokens.

*(Looking for the local GPU `barcalinux` edition with Inkling-2-Mini + Ollama? Check out branch `barcalinux` or tag `v0.1.0-local`.)*

## Setup & Deploy

### 1. Authorize Google Workspace OAuth (`gmail.modify`, `calendar.events`, `tasks`)
```bash
cd /home/ludo/projects/gmailInboxTriage
uv sync
uv run triage auth
```

### 2. Deploy to GCP (`gmail-inbox-triage-515705`)
```bash
export GEMINI_API_KEY=...
# Optional: set NTFY_TOPIC=... (otherwise a private random topic is generated automatically)
./deploy/gcp/deploy.sh
```
The script deploys **both** the `gmail-inbox-triage` Cloud Run Job and the `gmail-inbox-triage-bot` Cloud Run Service, and prints the Morning Brief URL.

### 3. Local Development & Testing
```bash
uv run triage check-health --local-state
uv run triage run --dry-run --local-state --since-hours 48
uv run triage serve --port 8080
uv run ruff check src tests && uv run pytest -v
```
