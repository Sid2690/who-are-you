# Name That LLM — GitHub Pages front end

This is a static GitHub Pages interface backed by the repository's GitHub Actions model server.

## How inference works

1. Start **Actions → Temporary 6-hour model server → Run workflow** once. The same workflow is then scheduled to rotate at `00:00`, `06:00`, `12:00`, and `18:00` UTC. Scheduled runs wait for an active runner rather than canceling it.
2. The GitHub-hosted runner loads the serialized scikit-learn classifier on CPU and serves predictions from `backend/app.py` through a temporary Cloudflare Tunnel.
3. The workflow writes the live tunnel URL to `backend.json` and republishes the static page. The page sends predictions to that Actions runner, not to a Hugging Face inference Space.

The model artifacts are about 40 MB total. The workflow caches them in GitHub Actions after the first successful download; Hugging Face Hub is used only to populate a cache miss, not to handle inference. This is a stylometric classifier trained to distinguish 18 language-model candidates from writing-style patterns; it does not download or run the underlying GPT, Claude, Gemini, or other proprietary LLMs.

GitHub-hosted runners are temporary, so a scheduled restart can create a short handoff while the next runner starts and Cloudflare publishes its new tunnel hostname. The schedule may be delayed by GitHub. The tunnel is public while active; do not submit sensitive text. When no active endpoint is configured, the page reports that the Actions backend is offline rather than falling back to Hugging Face.

## Publish

1. In **Settings → Pages**, choose **GitHub Actions** as the source.
2. The `Deploy Name That LLM to GitHub Pages` workflow publishes `name-that-llm/`.
3. Start the temporary model-server workflow once. It updates the endpoint and keeps rotating automatically every six hours.

## Preview locally

From the repository root:

```bash
python3 -m http.server 8000 --directory name-that-llm
```

Open `http://localhost:8000`. Inference still requires an active Actions backend configured in `backend.json`.
