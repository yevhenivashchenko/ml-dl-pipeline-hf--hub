import os
from pathlib import Path
from typing import Optional


def push_file_to_hf(
    local_path: str,
    repo_id: str,
    repo_type: str = "model",
    path_in_repo: Optional[str] = None,
    commit_message: str = "Sync pipeline artifact",
) -> bool:
    token = os.getenv("HF_TOKEN")
    if not token:
        print("[INFO] HF_TOKEN not set -> skipping remote Hugging Face upload (safe fallback).")
        return False
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        target_name = path_in_repo or Path(local_path).name
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=target_name,
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=commit_message,
        )
        print(f"[OK] Uploaded {local_path} -> {repo_type}:{repo_id}/{target_name}")
        return True
    except Exception as exc:
        print(f"[WARN] Hugging Face sync fallback triggered: {exc}")
        return False
