# who-are-you

## Name That LLM

A clean static front end for the Who Are You authorship classifier. It calls a temporary GitHub Actions
model server for inference; GitHub Pages serves only the UI.

- [Open the app source](./name-that-llm/)
- [GitHub Pages setup](./name-that-llm/README.md)
- Model weights and card: [Sidhu2690/Who_Are_You](https://huggingface.co/Sidhu2690/Who_Are_You)

The workflow deploys the static interface. It does not run GitHub Actions as a prediction server.

## What changed

The demo used to load a 40 MB TF-IDF + stylometry logistic regression (`youssef-bakir/name-that-llm`)
that knew 18 model names. It now runs **Who Are You**: a fine-tuned ModernBERT-large with four heads —
**41 model classes**, **20 labs**, and a **frontier yes/no** head.

| | Before | Now |
|---|---|---|
| Classifier | TF-IDF + 135 stylometric features + logistic regression | ModernBERT-large (396M params), 4 heads |
| Model classes | 18 | 41 |
| Labs | 6 (implicit, by label prefix) | 20 (from the model's lab head) |
| Frontier detection | none | yes |
| Artifacts | 40 MB `model.joblib` pair | 758 MB safetensors on the HF Hub |
| Runtime | scikit-learn, CPU | torch + transformers, CPU |
| Reported accuracy | — | 71.6% top-1 / 90.2% top-3 on 30,903 held-out texts |

The classifier still never queries GPT, Claude, Gemini or any other proprietary model: it reads
writing-style features from the text and returns probabilities.

## Layout

| Path | What it is |
|---|---|
| `name-that-llm/` | static UI (HTML/CSS/JS) deployed to GitHub Pages |
| `name-that-llm/assets/logos/` | one SVG per lab — 21 files, see the README in that folder for attribution |
| `backend/app.py` | Gradio API that the Pages UI calls through a Cloudflare tunnel |
| `backend/model.py` | Who Are You wrapper: lazy load, `classify()` → model/lab/frontier payload |
| `backend/who_are_you.py` | vendored copy of the loader published in the HF repo |
| `backend/download_models.py` | fetches the 758 MB of artifacts once per Actions-cache miss |
| `backend/artifacts/` | download target (git-ignored, cached by the workflow) |
| `.github/workflows/temporary-model-server.yml` | 6-hour rotating inference server |

## Verify the backend locally

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt
python backend/download_models.py        # 758 MB from Sidhu2690/Who_Are_You
SKIP_WARMUP=0 python backend/app.py      # Gradio on http://127.0.0.1:7860
```

On a laptop CPU one 320-token window takes about 1–3 s; the model is warmed before the UI opens.

## Licence

MIT — see [LICENSE](./LICENSE). The model weights are MIT too: [Sidhu2690/Who_Are_You](https://huggingface.co/Sidhu2690/Who_Are_You).

Lab logos in `name-that-llm/assets/logos/` remain the trademarks of their owners and are used only to
identify each lab; see the README in that folder for sources.
