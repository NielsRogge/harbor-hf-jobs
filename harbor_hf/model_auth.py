"""Which token the in-sandbox model relay (harbor_hf/relay.py) sends to its upstream. Stdlib only."""

from __future__ import annotations

import os
import re

_HF_HOST = re.compile(r"router\.huggingface\.co|[a-z0-9-]+\.hf\.jobs", re.I)


def relay_token(host: str) -> str:
    """The HF token for the HF router and HF Jobs' exposed ports; MODEL_RELAY_TOKEN for any other
    host (e.g. a tunnel to a Mac, scripts/serve_omlx.sh). The HF token never goes to another host."""
    if _HF_HOST.fullmatch(host):
        from huggingface_hub import get_token

        return get_token() or ""
    token = os.environ.get("MODEL_RELAY_TOKEN", "")
    if not token:
        raise RuntimeError(f"{host} is not a Hugging Face host: set MODEL_RELAY_TOKEN to that server's own "
                           "key (the HF token is not sent there)")
    return token
