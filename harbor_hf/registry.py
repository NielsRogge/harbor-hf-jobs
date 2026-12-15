"""Run a private cr.hf.co image in an HF sandbox, which can't pull it.

HF Jobs pull public images (and Spaces) but take no registry credentials, so a sandbox
can't start from a private `cr.hf.co/<ns>/<repo>:<tag>` image. Kaniko builds
(scripts/build_world_image.sh, `--single-snapshot`) are the public base image's layers
plus a few build layers, so instead:

1. On the orchestrator: get a short-lived *pull-only* registry token for that one repo
   (never the HF token), the image manifest + config; the build layers are the ones the
   config history attributes to kaniko (`plan()`).
2. Start the sandbox from the public base image.
3. In the sandbox, stream each non-base layer into `/` with tar and apply OCI whiteouts
   (`LAYER_SCRIPT`, reads the plan from a file it deletes first).
4. Use the image config's Env / WorkingDir / User for every exec.

No harbor imports: the probe (harbor_hf.probe_world) uses this too.
"""

from __future__ import annotations

import json
import urllib.request

from huggingface_hub import get_token, whoami

_ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])


def _get(url: str, token: str | None = None, accept: str | None = _ACCEPT) -> dict:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    if accept:
        req.add_header("Accept", accept)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def _platform_manifest(base_url: str, ref: str, token: str | None) -> dict:
    m = _get(f"{base_url}/manifests/{ref}", token)
    if "manifests" in m:  # index / manifest list: pick linux/amd64
        d = next(x["digest"] for x in m["manifests"]
                 if x.get("platform", {}).get("os") == "linux"
                 and x.get("platform", {}).get("architecture") == "amd64")
        m = _get(f"{base_url}/manifests/{d}", token)
    return m


def split_image(image: str) -> tuple[str, str, str]:
    """'cr.hf.co/ns/repo:tag' -> (host, 'ns/repo', 'tag')."""
    host, _, rest = image.partition("/")
    repo, _, tag = rest.rpartition(":") if ":" in rest.split("/")[-1] else (rest, "", "latest")
    return host, repo, tag or "latest"


def _docker_hub_layers(image: str) -> set[str]:
    name, _, tag = image.partition("@") if "@" in image else image.partition(":")
    if "/" not in name:
        name = f"library/{name}"
    tok = _get(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{name}:pull",
               accept=None)["token"]
    m = _platform_manifest(f"https://registry-1.docker.io/v2/{name}", tag or "latest", tok)
    return {layer["digest"] for layer in m["layers"]}


def is_private_hf_image(image: str) -> bool:
    return image.startswith("cr.hf.co/")


def plan(image: str, base_image: str) -> dict:
    """Everything the sandbox needs to materialize `image` on top of `base_image`."""
    host, repo, tag = split_image(image)
    hf_token = get_token()
    user = whoami(token=hf_token)["name"]
    req = urllib.request.Request(
        f"https://huggingface.co/api/registry/token?service=https://{host}"
        f"&scope=repository:{repo}:pull")
    import base64
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{user}:{hf_token}".encode()).decode())
    with urllib.request.urlopen(req, timeout=60) as r:
        tok = json.loads(r.read())
    bearer = tok.get("token") or tok["access_token"]
    base_url = f"https://{host}/v2/{repo}"
    manifest = _platform_manifest(base_url, tag, bearer)
    config = _get(f"{base_url}/blobs/{manifest['config']['digest']}", bearer, accept=None)
    # Non-empty history entries map 1:1 to layers; kaniko marks its own (author "kaniko"),
    # everything before is the base image (no Docker Hub lookup: it rate-limits).
    hist = [h for h in config.get("history") or [] if not h.get("empty_layer")]
    if len(hist) == len(manifest["layers"]) and any(h.get("author") == "kaniko" for h in hist):
        n_base = next(i for i, h in enumerate(hist) if h.get("author") == "kaniko")
        layers = manifest["layers"][n_base:]
    else:
        base_layers = _docker_hub_layers(base_image)
        layers = [layer for layer in manifest["layers"] if layer["digest"] not in base_layers]
    cfg = config.get("config") or {}
    return {
        "image": image,
        "base_image": base_image,
        "bearer": bearer,
        "blob_url": f"{base_url}/blobs/",
        "layers": [{"digest": layer["digest"], "size": layer["size"],
                    "media_type": layer.get("mediaType", "")} for layer in layers],
        "env": dict(e.split("=", 1) for e in cfg.get("Env") or [] if "=" in e),
        "workdir": cfg.get("WorkingDir") or "/",
        "user": (cfg.get("User") or "").split(":")[0] or None,
    }


PLAN_PATH = "/root/.hf-jobs-layers.json"
SCRIPT_PATH = "/root/.hf-jobs-layers.py"
# Runs as root in the sandbox (python3 is in the base image; curl may not be).
LAYER_SCRIPT = r'''import json, os, shutil, subprocess, sys, time, urllib.error, urllib.request
plan = json.load(open(sys.argv[1])); os.unlink(sys.argv[1])  # the token never stays on disk
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None
opener = urllib.request.build_opener(NoRedirect)
SKIP = ("proc", "sys", "dev", "etc/hosts", "etc/hostname", "etc/resolv.conf", "tmp/termination-log",
        "tmp/.sbx-server", ".hf-sbx-server")
def stream(digest):
    req = urllib.request.Request(plan["blob_url"] + digest)
    req.add_header("Authorization", "Bearer " + plan["bearer"])
    try:
        return opener.open(req, timeout=120)
    except urllib.error.HTTPError as e:  # 307 to storage: follow without our token
        if e.code in (301, 302, 303, 307, 308):
            return urllib.request.urlopen(e.headers["Location"], timeout=120)
        raise
t0 = time.time()
for layer in plan["layers"]:
    mt = layer["media_type"]
    comp = "--zstd" if "zstd" in mt else ("-z" if "gzip" in mt or mt.endswith("tar.gz") else "-z")
    excl = [f"--exclude={p}{s}" for s in SKIP for p in ("", "./", "/")]
    names_path = f"/root/.hf-jobs-layer-names"
    with open(names_path, "w") as names:
        tar = subprocess.Popen([os.environ.get("HF_JOBS_TAR", "tar"), "-x", "-v", comp, "-f", "-", "-C", "/", "--numeric-owner",
                                "--same-owner", "-p", "--overwrite", "--anchored", *excl],
                               stdin=subprocess.PIPE, stdout=names)
        src = stream(layer["digest"])
        while chunk := src.read(1 << 20):
            tar.stdin.write(chunk)
        tar.stdin.close()
        if tar.wait() != 0:
            sys.exit(f"tar failed for {layer['digest']}")
    wh = 0
    for n in open(names_path).read().splitlines():
        n = n.strip().lstrip("./")
        base = os.path.basename(n.rstrip("/"))
        if not base.startswith(".wh."):
            continue
        d = os.path.join("/", os.path.dirname(n.rstrip("/")))
        os.unlink(os.path.join(d, base)) if os.path.lexists(os.path.join(d, base)) else None
        if base == ".wh..wh..opq":  # opaque dir: rare in kaniko snapshots; lower leftovers stay
            continue
        target = os.path.join(d, base[4:])
        if os.path.isdir(target) and not os.path.islink(target):
            shutil.rmtree(target, ignore_errors=True)
        elif os.path.lexists(target):
            os.unlink(target)
        wh += 1
    os.unlink(names_path)
    print(f"layer {layer['digest'][7:19]} {layer['size']/1e6:.0f} MB ({wh} whiteouts) "
          f"done at {time.time()-t0:.0f}s", flush=True)
print("ALL LAYERS APPLIED", flush=True)
'''


# python-build-standalone CPython for base images without python3 (pinned, checksummed).
_PBS_URL = ("https://releases.astral.sh/github/python-build-standalone/releases/download/20261021/"
            "cpython-3.12.15%2B20261021-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz")
_PBS_SHA256 = "6d7521138fd33afddc1ccd08abb007d9a2829e38117c2576f9efdc0ec73ce772"


def _standalone_python() -> bytes:
    import hashlib
    import os
    from pathlib import Path

    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "harbor_hf" / "cpython.tgz"
    if cache.exists() and hashlib.sha256(cache.read_bytes()).hexdigest() == _PBS_SHA256:
        return cache.read_bytes()
    # The release CDN rejects urllib's default User-Agent (403).
    req = urllib.request.Request(_PBS_URL, headers={"User-Agent": "harbor-hf-jobs"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != _PBS_SHA256:
        raise RuntimeError(f"Checksum mismatch for {_PBS_URL}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(cache)
    return data


def materialize(sbx, image_plan: dict, timeout: float = 3600) -> str:
    """Apply the plan's layers inside a running sandbox (as root). Returns the log.

    Runs in the background and is polled, so no single sandbox request stays open for
    the many minutes a multi-GB layer takes.
    """
    import time

    log_path = "/root/.hf-jobs-layers.log"
    sbx.files.write(SCRIPT_PATH, LAYER_SCRIPT)
    sbx.files.write(PLAN_PATH, json.dumps(image_plan))
    # Private copies of the interpreter and tar: the layers overwrite the originals, and a
    # running executable can't be replaced in place ("Text file busy").
    py = "/root/.hf-jobs-bin/python3"
    ssl_env = ""
    if sbx.run("command -v python3 >/dev/null 2>&1", shell=True, check=False).exit_code == 0:
        sbx.run("mkdir -p /root/.hf-jobs-bin && cp \"$(readlink -f \"$(command -v python3)\")\" "
                f"{py}", shell=True, check=False)
    else:
        # Base image without python3 (e.g. plain ubuntu): a self-contained CPython, plus a CA
        # bundle since such images often lack ca-certificates too.
        import certifi
        sbx.files.write("/root/.hf-jobs-bin/python.tgz", _standalone_python())
        sbx.files.write("/root/.hf-jobs-bin/cacert.pem", open(certifi.where(), "rb").read())
        sbx.run("cd /root/.hf-jobs-bin && tar -xzf python.tgz && rm python.tgz", shell=True, check=True)
        py = "/root/.hf-jobs-bin/python/bin/python3"
        ssl_env = "SSL_CERT_FILE=/root/.hf-jobs-bin/cacert.pem "
    sbx.run("mkdir -p /root/.hf-jobs-bin && cp \"$(command -v tar)\" /root/.hf-jobs-bin/tar",
            shell=True, check=False)
    pid_path = "/root/.hf-jobs-layers.pid"
    sbx.run(f"{ssl_env}HF_JOBS_TAR=/root/.hf-jobs-bin/tar nohup {py} {SCRIPT_PATH} "
            f"{PLAN_PATH} > {log_path} 2>&1 & echo $! > {pid_path}", shell=True, check=False)
    deadline = time.monotonic() + timeout
    log = ""
    while time.monotonic() < deadline:
        time.sleep(10)
        # Liveness by PID (a pattern match on the command line would match this shell).
        r = sbx.run(f"cat {log_path}; kill -0 \"$(cat {pid_path})\" 2>/dev/null || echo __EXITED__",
                    shell=True, check=False, timeout=60)
        log = r.stdout or ""
        if "ALL LAYERS APPLIED" in log:
            sbx.run(f"rm -rf {SCRIPT_PATH} {PLAN_PATH} {log_path} {pid_path} /root/.hf-jobs-bin", shell=True,
                    check=False)
            return log.replace("__EXITED__", "").strip()
        if "__EXITED__" in log:
            # The script may have finished between the cat and the liveness check.
            log = sbx.run(f"cat {log_path}", shell=True, check=False).stdout or log
            if "ALL LAYERS APPLIED" in log:
                continue
            break
    sbx.run(f"rm -f {PLAN_PATH}", shell=True, check=False)
    raise RuntimeError(f"Applying {image_plan['image']} layers failed: {log[-2000:]}")
