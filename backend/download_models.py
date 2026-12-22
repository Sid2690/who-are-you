"""Fetch the Peregrine-1 artifacts once per Actions-cache miss; inference runs locally.

The artifacts are the files published in https://huggingface.co/Sidhu2690/Who_Are_You
(model weights, config, tokenizer, taxonomy and calibration). They total about 758 MB.
"""
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "Sidhu2690/Who_Are_You"
BACKEND_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"

FILES = (
    "model.safetensors",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "taxonomy.json",
    "calibration.json",
)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        destination = ARTIFACTS_DIR / filename
        if destination.is_file() and destination.stat().st_size > 0:
            print(f"Using cached artifact {filename} ({destination.stat().st_size:,} bytes)", flush=True)
            continue

        print(f"Downloading artifact {filename} from {REPO}", flush=True)
        hf_hub_download(
            repo_id=REPO,
            repo_type="model",
            filename=filename,
            local_dir=str(ARTIFACTS_DIR),
        )
        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError(f"The classifier artifact did not download correctly: {destination}")

    total = sum(f.stat().st_size for f in ARTIFACTS_DIR.iterdir() if f.is_file())
    print(f"All {len(FILES)} artifacts present, {total:,} bytes in {ARTIFACTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
