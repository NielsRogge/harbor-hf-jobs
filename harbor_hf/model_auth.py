"""Which token the model relay (harbor_hf/relay.py) sends to its upstream. Stdlib only."""
from __future__ import annotations

import os
import re

_HF_HOST = re.compile(r"router\.huggingface\.co|[a-z0-9-]+\.hf\.jobs", re.I)


def relay_token(host: str) -> str:
    """The HF token for the HF router and HF Jobs' exposed ports only. A plain-http upstream is local to the orchestrator
    (docs/MLX.md) and gets none; any other host needs its own key in MODEL_RELAY_TOKEN."""
    if _HF_HOST.fullmatch(host):
        from huggingface_hub import get_token

        return get_token() or ""
    token = os.environ.get("MODEL_RELAY_TOKEN", "")
    if token:
        return token
    if host.startswith("http://"):
        return "none"
    raise RuntimeError(f"{host} is not a Hugging Face host: set MODEL_RELAY_TOKEN to that server's own key (the HF token "
                       "is not sent there)")
