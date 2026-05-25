"""Upload adapter files to HuggingFace Hub."""
import os
os.environ["HF_HUB_TIMEOUT"] = "600"
os.environ["PYTHONIOENCODING"] = "utf-8"

from huggingface_hub import HfApi

REPO_ID = "AhmedRizk14/arabic-llama3-8b-qlora"
LOCAL_DIR = "arabic_model"

api = HfApi()

files = [
    "adapter_config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "README.md",
    "tokenizer.json",
    "adapter_model.safetensors",
]

for f in files:
    path = os.path.join(LOCAL_DIR, f)
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(f"Uploading {f} ({size_mb:.1f} MB) ...", flush=True)
        try:
            api.upload_file(
                path_or_fileobj=path,
                path_in_repo=f,
                repo_id=REPO_ID,
            )
            print(f"  OK: {f}", flush=True)
        except Exception as e:
            print(f"  FAIL: {f}: {e}", flush=True)

print("Done!")
