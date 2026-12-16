# Name That LLM — GitHub Pages front end

This is a static GitHub Pages interface backed by the repository's **Temporary 6-hour model server** GitHub Actions workflow.

## How inference works

1. Manually start **Actions → Temporary 6-hour model server → Run workflow**.
2. The GitHub-hosted runner downloads the two serialized scikit-learn classifier artifacts, loads them on the runner's CPU, and serves predictions from `backend/app.py`.
3. The workflow publishes a temporary Cloudflare Tunnel URL in `backend.json`; this page sends prediction requests directly to that runner while the workflow is active.

Inference does **not** call the Hugging Face Space. Hugging Face is currently only the source from which the workflow downloads the small classifier artifacts at startup. This is a stylometric classifier that compares writing patterns; it does not download or run the underlying GPT, Claude, Gemini, or other proprietary LLMs.

If the workflow is stopped or expires, the page shows that the Actions backend is offline. It does not silently fall back to Hugging Face. Start the workflow again to restore service. GitHub-hosted runners are temporary and do not provide a permanent 24/7 server; the tunnel is public while active, so do not submit sensitive text.

## Publish

1. In **Settings → Pages**, choose **GitHub Actions** as the source.
2. The `Deploy Name That LLM to GitHub Pages` workflow publishes `name-that-llm/`.
3. Start the temporary model-server workflow whenever inference is needed. It publishes the current endpoint and refreshes the Pages deployment.

## Preview locally

From the repository root:

```bash
python3 -m http.server 8000 --directory name-that-llm
```

Open `http://localhost:8000`. Inference still requires an active Actions backend configured in `backend.json`.
