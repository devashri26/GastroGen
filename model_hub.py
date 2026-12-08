"""Shared checkpoint resolver with Hugging Face Hub fallback."""

import os
from typing import Iterable, Optional

HF_MODEL_REPO = os.environ.get("GASTROGEN_MODEL_REPO", "Devashri26/GastroGen-Models")


def resolve_checkpoint(
    local_candidates: Iterable[str],
    hf_filename: str,
    repo_id: str = HF_MODEL_REPO,
) -> Optional[str]:
    """Return an existing local checkpoint path, or download it from Hugging Face Hub."""
    for path in local_candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None

    token = os.environ.get("HF_TOKEN") or None
    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=hf_filename,
            repo_type="model",
            token=token,
        )
    except Exception as e:
        print(f"[-] Hub download skipped/failed for {repo_id}/{hf_filename}: {e}")
        return None
