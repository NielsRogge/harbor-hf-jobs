"""Run a private cr.hf.co image in an HF sandbox, which can't pull it.

HF Jobs pull public images (and Spaces) but take no registry credentials, so a sandbox
can't start from a private `cr.hf.co/<ns>/<repo>:<tag>` image. Kaniko builds
(scripts/build_world_image.sh, `--single-snapshot`) are the public base image's layers
plus a few build layers, so instead:

1. On the orchestrator: get a short-lived *pull-only* registry token for that one repo
   (never the HF token), the image manifest + config, and the base image's layer digests
   from Docker Hub (`plan()`).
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
    name, _, tag = image.partition(":")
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
        f"https://huggingface.co/api/registry/token?service=container_registry"
        f"&scope=repository:{repo}:pull")
    import base64
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{user}:{hf_token}".encode()).decode())
    with urllib.request.urlopen(req, timeout=60) as r:
        tok = json.loads(r.read())
    bearer = tok.get("token") or tok["access_token"]
    base_url = f"https://{host}/v2/{repo}"
    manifest = _platform_manifest(base_url, tag, bearer)
    config = _get(f"{base_url}/blobs/{manifest['config']['digest']}", bearer, accept=None)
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
LAYER_SCRIPT = r'''import json, os, shutil, subprocess, sys, time, urllib.request
plan = json.load(open(sys.argv[1])); os.unlink(sys.argv[1])  # the token never stays on disk
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None
opener = urllib.request.build_opener(NoRedirect)
SKIP = ("proc/", "sys/", "dev/", "etc/hosts", "etc/hostname", "etc/resolv.conf", "tmp/termination-log")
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
    src = stream(layer["digest"])
    comp = "-z" if "gzip" in layer["media_type"] or layer["media_type"].endswith("tar.gz") else (
        "--zstd" if "zstd" in layer["media_type"] else "-z")
    tar = subprocess.Popen(["tar", "-x", comp, "-f", "-", "-C", "/", "--numeric-owner",
                            "--same-owner", "-p", "--overwrite", "--warning=no-unknown-keyword",
                            "--anchored", *[f"--exclude={p}{s.rstrip('/')}" for s in SKIP for p in ("", "./")],
                            "--exclude=*/.wh.*", "--exclude=.wh.*"],
                           stdin=subprocess.PIPE)
    # Whiteouts are recorded from the stream listing: run a second pass over the names.
    names = []
    lister = subprocess.Popen(["tar", "-t", comp, "-f", "-"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    import threading
    out = []
    th = threading.Thread(target=lambda: out.extend(lister.stdout.read().splitlines()))
    th.start()
    while chunk := src.read(1 << 20):
        tar.stdin.write(chunk); lister.stdin.write(chunk)
    tar.stdin.close(); lister.stdin.close()
    if tar.wait() != 0:
        sys.exit(f"tar failed for {layer['digest']}")
    lister.wait(); th.join()
    for n in out:
        n = n.lstrip("./")
        base = os.path.basename(n)
        if not base.startswith(".wh."):
            continue
        d = os.path.join("/", os.path.dirname(n))
        if base == ".wh..wh..opq":  # opaque dir: contents come only from this layer
            continue  # already extracted over; lower-layer leftovers are harmless here
        target = os.path.join(d, base[4:])
        if os.path.isdir(target) and not os.path.islink(target):
            shutil.rmtree(target, ignore_errors=True)
        elif os.path.lexists(target):
            os.unlink(target)
    print(f"layer {layer['digest'][7:19]} {layer['size']/1e6:.0f} MB done at {time.time()-t0:.0f}s", flush=True)
'''


def materialize(sbx, image_plan: dict, timeout: float = 3600) -> str:
    """Apply the plan's layers inside a running sandbox (as root). Returns the log."""
    sbx.files.write(SCRIPT_PATH, LAYER_SCRIPT)
    sbx.files.write(PLAN_PATH, json.dumps(image_plan))
    r = sbx.run(f"python3 {SCRIPT_PATH} {PLAN_PATH}; rc=$?; rm -f {PLAN_PATH} {SCRIPT_PATH}; exit $rc",
                shell=True, timeout=timeout, check=False)
    log = (r.stdout or "") + (r.stderr or "")
    if r.exit_code != 0:
        raise RuntimeError(f"Applying {image_plan['image']} layers failed ({r.exit_code}): {log[-2000:]}")
    return log
