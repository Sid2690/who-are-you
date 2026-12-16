# Name That LLM — GitHub Pages front end

This directory is a static HTML/CSS/JavaScript interface. It calls the public Gradio API of the original Space for inference:

`https://youssef-bakir-name-that-llm.hf.space/gradio_api/call/predict`

The model and its feature pipeline stay on that Hugging Face Space, so the UI returns the same model results without running Python on GitHub Pages. Text entered here is sent to that public Space; do not submit sensitive passages.

## Publish from this repository

1. Push the repository to the `main` branch.
2. In **Settings → Pages**, choose **GitHub Actions** as the source.
3. The `Deploy Name That LLM to GitHub Pages` workflow publishes this folder as the Pages site. After the first successful workflow, use the deployment URL shown under **Settings → Pages** or in the workflow’s deployment environment.
4. Future pushes that change `name-that-llm/` redeploy the static page.

The normal Pages workflow publishes only static files and uses the original Hugging Face API. The separate **Temporary 6-hour model server** workflow is a proof of concept: it downloads the same model artifacts, runs the API on a GitHub-hosted runner, exposes it through a temporary Cloudflare Quick Tunnel, and updates this page’s `backend.json`. It is manual-only, not a 24/7 service; the tunnel is public and temporary, so do not submit sensitive text. GitHub may cancel or delay a run, and Cloudflare Quick Tunnel availability is not guaranteed.

## Preview locally

From the repository root:

```bash
python3 -m http.server 8000 --directory name-that-llm
```

Open `http://localhost:8000`. The page requires internet access to call the Hugging Face Space.
