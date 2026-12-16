"""Fetch model artifacts once per Actions-cache miss; inference runs locally."""
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "youssef-bakir/name-that-llm"
BACKEND_DIR = Path(__file__).resolve().parent

for filename in ("model.joblib", "logreg_222k_bundle.joblib"):
    destination = BACKEND_DIR / filename
    if destination.is_file() and destination.stat().st_size > 0:
        print(f"Using cached classifier artifact {filename} ({destination.stat().st_size:,} bytes)", flush=True)
        continue

    print(f"Downloading classifier artifact {filename} from {REPO}", flush=True)
    hf_hub_download(
        repo_id=REPO,
        repo_type="space",
        filename=filename,
        local_dir=str(BACKEND_DIR),
    )
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"The classifier artifact did not download correctly: {destination}")
