from huggingface_hub import hf_hub_download

REPO = "youssef-bakir/name-that-llm"
for filename in ("model.joblib", "logreg_222k_bundle.joblib"):
    print(f"Downloading {filename} from {REPO}", flush=True)
    hf_hub_download(repo_id=REPO, repo_type="space", filename=filename, local_dir="backend")
