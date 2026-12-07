"""Fetch files out of a public container image without Docker: ``COPY --from=<image> ...``.

Terminal-Bench Dockerfiles pull single binaries out of published images, e.g.
``COPY --from=ghcr.io/astral-sh/uv@sha256:... /uv /uvx /root/.local/bin/``. A sandbox
has no Docker, so the orchestrator downloads the image's layers from the registry
(OCI distribution API, anonymous pull), extracts the requested paths into a local cache,
and the environment uploads them. Pinned digests make the cache safe to share between
trials; tag references are re-resolved per process.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

_ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])
_CACHE = Path(os.environ.get("HF_JOBS_IMAGE_CACHE", Path(tempfile.gettempdir()) / "hf-jobs-image-files"))
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def is_image_ref(source: str) -> bool:
    """True if a ``--from=`` value names an image rather than a build stage.

    Stage names can't contain ``/``, ``:`` or ``@``; image references nearly always
    do (``alpine`` alone is ambiguous, and treated as a stage, as Docker would if a
    stage of that name existed).
    """
    return any(c in source for c in "/:@")


def parse_ref(ref: str) -> tuple[str, str, str]:
    """``[registry/]repo[:tag][@digest]`` -> (registry host, repository, tag or digest)."""
    name, _, digest = ref.partition("@")
    tag = "latest"
    last = name.rsplit("/", 1)[-1]
    if ":" in last:
        name, tag = name.rsplit(":", 1)
    first = name.split("/", 1)[0]
    if "/" in name and ("." in first or ":" in first or first == "localhost"):
        registry, repo = name.split("/", 1)
    else:
        registry, repo = "registry-1.docker.io", name
        if "/" not in repo:
            repo = f"library/{repo}"
    if registry == "docker.io":
        registry = "registry-1.docker.io"
    return registry, repo, digest or tag


class _StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Blob downloads redirect to pre-signed storage URLs, which reject a second auth
    mechanism; don't forward the registry token to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_StripAuthOnRedirect)


class _Registry:
    def __init__(self, registry: str, repo: str):
        self.base = f"https://{registry}/v2/{repo}"
        self.repo = repo
        self.token: str | None = None

    def _auth(self, challenge: str) -> None:
        params = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
        url = f"{params['realm']}?service={params.get('service', '')}&scope=repository:{self.repo}:pull"
        with urllib.request.urlopen(url, timeout=60) as r:
            body = json.load(r)
        self.token = body.get("token") or body.get("access_token")

    def get(self, path: str, accept: str | None = None):
        """GET with anonymous token auth; transient errors (Docker Hub 400/429/5xx) retried."""
        for attempt in range(5):
            try:
                return self._get(path, accept)
            except urllib.error.HTTPError as e:
                body = e.read()[:300].decode(errors="replace")
                if attempt == 4 or e.code not in (400, 408, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"GET {self.base}/{path}: HTTP {e.code}: {body}") from e
                self.token = None  # a stale token can also be the cause
                time.sleep(min(60, 5 * 2 ** attempt))
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 4:
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))

    def _get(self, path: str, accept: str | None = None):
        for _ in range(2):
            req = urllib.request.Request(f"{self.base}/{path}")
            if accept:
                req.add_header("Accept", accept)
            if self.token:
                req.add_header("Authorization", f"Bearer {self.token}")
            try:
                return _OPENER.open(req, timeout=300)
            except urllib.error.HTTPError as e:
                challenge = e.headers.get("WWW-Authenticate", "")
                if e.code == 401 and challenge.lower().startswith("bearer") and not self.token:
                    self._auth(challenge)
                    continue
                raise
        raise RuntimeError(f"Registry auth failed for {self.base}")

    def manifest(self, reference: str, platform: tuple[str, str]) -> dict:
        with self.get(f"manifests/{reference}", _ACCEPT) as r:
            m = json.load(r)
        if "manifests" in m:  # index / manifest list: pick the platform
            for entry in m["manifests"]:
                p = entry.get("platform", {})
                if (p.get("os"), p.get("architecture")) == platform:
                    return self.manifest(entry["digest"], platform)
            raise ValueError(f"{self.base}: no {platform[0]}/{platform[1]} image")
        return m


def _layer_tar(fileobj, media_type: str) -> tarfile.TarFile:
    if "zstd" in media_type:
        raise ValueError(f"zstd layers are not supported ({media_type})")
    data = fileobj.read()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return tarfile.open(fileobj=io.BytesIO(data), mode="r:")


def fetch_image_paths(ref: str, paths: list[str], platform=("linux", "amd64")) -> Path:
    """Extract ``paths`` from image ``ref`` into a cached rootfs dir and return it.

    The returned dir mirrors the image filesystem for the requested paths only
    (later layers win; whiteouts are honoured for the requested paths).
    """
    key = hashlib.sha256(json.dumps([ref, sorted(paths), platform]).encode()).hexdigest()[:24]
    root = _CACHE / key
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(key, threading.Lock())
    with lock:
        if (root / ".complete").exists():
            return root
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        wanted = [str(PurePosixPath("/") / p).lstrip("/").rstrip("/") for p in paths]

        def selected(name: str) -> bool:
            name = name.lstrip("./").rstrip("/")
            return any(name == w or name.startswith(w + "/") for w in wanted)

        registry, repo, reference = parse_ref(ref)
        reg = _Registry(registry, repo)
        manifest = reg.manifest(reference, platform)
        for layer in manifest["layers"]:
            with reg.get(f"blobs/{layer['digest']}") as blob:
                tf = _layer_tar(blob, layer.get("mediaType", ""))
            for m in tf.getmembers():
                name = m.name.lstrip("./")
                base = PurePosixPath(name).name
                if base.startswith(".wh."):  # whiteout: drop the earlier file
                    gone = str(PurePosixPath(name).parent / base[4:])
                    if selected(gone):
                        target = root / gone
                        if target.is_dir() and not target.is_symlink():
                            shutil.rmtree(target)
                        elif target.exists() or target.is_symlink():
                            target.unlink()
                    continue
                if not selected(name) or m.isdev():
                    continue
                target = root / name
                if (target.exists() or target.is_symlink()) and not target.is_dir():
                    target.unlink()
                tf.extract(m, root, set_attrs=True, filter="tar")
        missing = [p for p in wanted if not (root / p).exists() and not (root / p).is_symlink()]
        if missing:
            raise FileNotFoundError(f"{ref}: not in image: {missing}")
        (root / ".complete").touch()
        return root


def image_config(ref: str, platform=("linux", "amd64")) -> dict:
    """The image's runtime config (``Env``, ``User``, ``WorkingDir``, ...) from its config blob."""
    registry, repo, reference = parse_ref(ref)
    reg = _Registry(registry, repo)
    manifest = reg.manifest(reference, platform)
    with reg.get(f"blobs/{manifest['config']['digest']}") as r:
        return json.load(r).get("config") or {}


def image_user(ref: str, platform=("linux", "amd64")) -> str:
    """The image's default ``USER`` ("" means root), from its config blob."""
    registry, repo, reference = parse_ref(ref)
    reg = _Registry(registry, repo)
    manifest = reg.manifest(reference, platform)
    with reg.get(f"blobs/{manifest['config']['digest']}") as r:
        config = json.load(r)
    return (config.get("config") or {}).get("User") or ""
