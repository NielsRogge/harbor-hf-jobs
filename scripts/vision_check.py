#!/usr/bin/env python3
"""Check at server start that a served model reads images, before an image benchmark runs (HLE-Diamond).

Sends one chat message twice, without and with a small PNG, asking for a single token, and compares the prompt token
counts: the image has to add tokens. A server without image input refuses the image (vLLM --language-model-only,
llama-server without --mmproj) and TabbyAPI with vision off may drop it silently; either way this exits 1, so the job
fails at start instead of grading every image question wrong. Standard library only (runs in every serve image).

  python3 scripts/vision_check.py --url http://127.0.0.1:8080/v1 --model <served model name>
"""
import argparse
import base64
import json
import struct
import sys
import urllib.error
import urllib.request
import zlib

MIN_IMAGE_TOKENS = 16


def png(side: int = 256) -> str:
    """A side x side RGB PNG (red left half, blue right half) as a data URI."""
    row = b"\x00" + (b"\xff\x00\x00" * (side // 2) + b"\x00\x00\xff" * (side - side // 2))
    raw = zlib.compress(row * side)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    body = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", raw) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(body).decode()


def prompt_tokens(url: str, model: str, content) -> int:
    body = {"model": model, "max_tokens": 1, "temperature": 0,
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        usage = json.load(r).get("usage") or {}
    n = usage.get("prompt_tokens")
    if not isinstance(n, int):
        raise ValueError(f"no usage.prompt_tokens in the response ({usage})")
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="OpenAI-compatible base URL, ending in /v1")
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    text = "What colours does this image show? Answer in two words."
    try:
        plain = prompt_tokens(args.url, args.model, [{"type": "text", "text": text}])
        with_image = prompt_tokens(args.url, args.model, [{"type": "text", "text": text},
                                                          {"type": "image_url", "image_url": {"url": png()}}])
    except urllib.error.HTTPError as e:
        print(f"VISION CHECK FAILED: the server refused an image request: HTTP {e.code} "
              f"{e.read().decode(errors='replace')[:400]}", flush=True)
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"VISION CHECK FAILED: {type(e).__name__}: {str(e)[:400]}", flush=True)
        return 1
    added = with_image - plain
    if added < MIN_IMAGE_TOKENS:
        print(f"VISION CHECK FAILED: the image added {added} prompt tokens ({plain} -> {with_image}): the server "
              "ignores images (vision off?)", flush=True)
        return 1
    print(f"VISION CHECK OK: the image added {added} prompt tokens ({plain} -> {with_image})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
