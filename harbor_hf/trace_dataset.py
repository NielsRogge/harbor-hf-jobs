"""Shared dataset setup for live results and final trace archives."""

import os
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError


def ensure_private_dataset(api: HfApi, repo: str) -> None:
    """Check only visibility, without fetching the dataset's growing file list."""
    try:
        info = api.repo_info(repo, repo_type="dataset", expand=["private"])
    except GatedRepoError:  # a subclass of RepositoryNotFoundError, but the repo exists
        raise
    except RepositoryNotFoundError:
        # Keep exist_ok=False so a concurrent creator cannot bypass the privacy check.
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=False)
        return
    if info.private is not True:
        raise SystemExit(f"{repo} is not confirmed private. Refusing to upload benchmark traces.")


def card_for(repo: str) -> Path:
    """Dataset card added to a new traces repo: the benchmark profile's card (HF_TRACES_CARD, set
    by harbor_hf.run); otherwise LHTB repos get the LHTB card, others the PLE one."""
    if os.environ.get("HF_TRACES_CARD"):
        return Path(os.environ["HF_TRACES_CARD"])
    name = "dataset_card_lhtb.md" if "lhtb" in repo.lower() else "dataset_card.md"
    return Path(__file__).with_name(name)
