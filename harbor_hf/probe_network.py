"""Probe huggingface_hub (>= 2.5.0) sandbox network policies for the PLE setups.

    python -m harbor_hf.probe_network [--only nonet,grader,relay,world]

Four sandboxes, each created with the policy the corresponding Harbor environment would need,
since a policy is fixed at creation:

- nonet:  a no-network task,      {"allow": ["127.0.0.1"]}  (+ a "none" control)
- grader: a judge-graded verifier, {"allow": ["api.anthropic.com"]}
- relay:  a codex sandbox,         {"allow": ["127.0.0.1", "router.huggingface.co"]}; our model relay
          (harbor_hf/relay.py) started in the background must reach the router
- world:  a world task,            {"allow": ["127.0.0.1", "cr.hf.co", <CDN host>]}; image layers are
          streamed in (harbor_hf/registry.py), the apps started, the MCP gateway checked

Every check runs inside the sandbox in plain Python and reports JSON. Sandboxes are killed at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.parse
from pathlib import Path

from huggingface_hub import Sandbox, get_token

from harbor_hf import registry

NS = os.environ.get("HF_JOBS_NAMESPACE", "huggingface")
WORLD_IMAGE = "cr.hf.co/huggingface/ple-world-engineers-estimate-check:e0c21fa"
WORLD_SLUG = "confirm-the-phase-3-engineer-s-estimate-ahead-of-the-bond-conversation-f38f3a26"
RELAY_PORT = 18444

CHECK = r'''import json, socket, sys, threading, time, urllib.request, urllib.error
out = {}
def tcp(host, port):
    try:
        socket.create_connection((host, port), timeout=6).close(); return "open"
    except Exception as e:
        return f"blocked ({type(e).__name__}: {str(e)[:60]})"
def udp_dns():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(4)
        q = b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x04pypi\x03org\x00\x00\x01\x00\x01"
        s.sendto(q, ("8.8.8.8", 53)); s.recvfrom(512); return "open"
    except Exception as e:
        return f"blocked ({type(e).__name__}: {str(e)[:60]})"
def resolve(h):
    try: return socket.gethostbyname(h)
    except Exception as e: return f"fails ({type(e).__name__})"
def https(url):
    try:
        r = urllib.request.urlopen(url, timeout=10); return f"reached (HTTP {r.status})"
    except urllib.error.HTTPError as e: return f"reached (HTTP {e.code})"
    except Exception as e: return f"blocked ({type(e).__name__}: {str(e)[:60]})"
def loopback():
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1); port = srv.getsockname()[1]
    t = threading.Thread(target=lambda: srv.accept()[0].sendall(b"hi"), daemon=True); t.start()
    try:
        c = socket.create_connection(("127.0.0.1", port), timeout=5); return "works" if c.recv(2) == b"hi" else "odd"
    except Exception as e: return f"blocked ({type(e).__name__}: {str(e)[:60]})"
args = json.loads(sys.argv[1])
for h, p in args.get("tcp", []): out[f"tcp {h}:{p}"] = tcp(h, p)
for u in args.get("https", []): out[f"https {u}"] = https(u)
for h in args.get("resolve", []): out[f"resolve {h}"] = resolve(h)
if args.get("udp"): out["udp dns 8.8.8.8:53"] = udp_dns()
if args.get("loopback"): out["loopback 127.0.0.1"] = loopback()
out["/etc/hosts tail"] = open("/etc/hosts").read().strip().splitlines()[-4:]
print(json.dumps(out, indent=1))
'''

OUTSIDE = {"tcp": [["1.1.1.1", 443], ["151.101.0.223", 443]], "resolve": ["pypi.org"], "udp": True,
           "https": ["https://pypi.org/simple/"]}


def run_check(sbx: Sandbox, spec: dict, env: dict | None = None) -> dict:
    sbx.files.write("/tmp/.netcheck.py", CHECK)
    r = sbx.run(f"python3 /tmp/.netcheck.py {json.dumps(json.dumps(spec))}", shell=True, check=False,
                timeout=180, env=env)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {"error": (r.stdout or "")[-500:] + (r.stderr or "")[-500:]}


def create(image: str, network, flavor="cpu-basic", label="net"):
    t = time.time()
    sbx = Sandbox.create(image=image, flavor=flavor, namespace=NS, idle_timeout="30m",
                         start_timeout=900.0, network=network, labels={"harbor-probe": label})
    return sbx, round(time.time() - t)


def probe_nonet(rep):
    for net in ({"allow": ["127.0.0.1"]}, "none"):
        sbx, s = create("python:3.12-slim", net, label="net-nonet")
        try:
            rep[f"nonet {json.dumps(net)}"] = {"started_s": s, **run_check(sbx, {**OUTSIDE, "loopback": True})}
        finally:
            sbx.kill()


def probe_grader(rep):
    sbx, s = create("python:3.12-slim", {"allow": ["api.anthropic.com"]}, label="net-grader")
    try:
        rep["grader"] = {"started_s": s, **run_check(sbx, {**OUTSIDE, "https": ["https://api.anthropic.com/v1/models",
                                                                               "https://pypi.org/simple/"],
                                                           "resolve": ["api.anthropic.com", "pypi.org"]})}
    finally:
        sbx.kill()


def probe_relay(rep):
    relay = (Path(__file__).parent / "relay.py").read_text()
    sbx, s = create("python:3.12-slim", {"allow": ["127.0.0.1", "router.huggingface.co"]}, label="net-relay")
    try:
        sbx.files.write("/opt/.relay.py", relay)
        sbx.files.write("/root/.relay-token", get_token() or "")
        sbx.run(f"exec python3 /opt/.relay.py {RELAY_PORT} router.huggingface.co zai-org/GLM-5.3-Flash:fireworks-ai "
                f"huggingface /root/.relay-token", shell=True, cwd="/", background=True)
        time.sleep(4)
        call = ("python3 -c \"import json,urllib.request as u;r=u.Request('http://127.0.0.1:%d/v1/chat/completions',"
                "data=json.dumps({'model':'x','messages':[{'role':'user','content':'Reply with: ok'}],'max_tokens':20})"
                ".encode(),headers={'Content-Type':'application/json'});d=json.load(u.urlopen(r,timeout=60));"
                "print('relay reply:', d['choices'][0]['message'].get('content'))\"" % RELAY_PORT)
        r = sbx.run(call, shell=True, check=False, timeout=120)
        rep["relay"] = {"started_s": s, "relay call": ((r.stdout or "") + (r.stderr or ""))[-300:].strip(),
                        "token file left": sbx.run("ls /root/.relay-token 2>&1", shell=True, check=False).stdout.strip(),
                        **run_check(sbx, {**OUTSIDE, "https": ["https://router.huggingface.co/v1/models",
                                                               "https://huggingface.co/api/whoami-v2"]})}
    finally:
        sbx.kill()


def probe_world(rep):
    plan = registry.plan(WORLD_IMAGE, "python:3.13-slim-trixie")
    # cr.hf.co answers blob requests with a 307 to the CDN; allow exactly that host
    import urllib.request
    req = urllib.request.Request(plan["blob_url"] + plan["layers"][0]["digest"], method="GET",
                                 headers={"Authorization": "Bearer " + plan["bearer"]})

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    try:
        urllib.request.build_opener(NoRedirect).open(req, timeout=30)
        cdn = None
    except urllib.error.HTTPError as e:
        cdn = urllib.parse.urlparse(e.headers.get("Location", "")).hostname
    net = {"allow": ["127.0.0.1", "cr.hf.co"] + ([cdn] if cdn else [])}
    sbx, s = create("python:3.13-slim-trixie", net, flavor="cpu-upgrade", label="net-world")
    out = {"started_s": s, "policy": net}
    try:
        t = time.time()
        try:
            registry.materialize(sbx, registry.plan(WORLD_IMAGE, "python:3.13-slim-trixie"))
            out["layers applied_s"] = round(time.time() - t)
        except Exception as e:
            out["layers"] = f"FAILED: {str(e)[-400:]}"
            return
        env = plan["env"]
        sbx.run(f"nohup /app/tools/start.sh {WORLD_SLUG} >/tmp/apps_start.log 2>&1 </dev/null &", shell=True,
                check=False, env=env)
        t = time.time()
        while time.time() - t < 600:
            if "Startup complete!" in sbx.run("cat /tmp/apps_start.log", shell=True, check=False).stdout:
                break
            time.sleep(10)
        out["world startup_s"] = round(time.time() - t)
        out["startup complete"] = "Startup complete!" in sbx.run("cat /tmp/apps_start.log", shell=True,
                                                                  check=False).stdout
        mcp = ("python3 -c \"import urllib.request as u,urllib.error as e\nr=u.Request('http://127.0.0.1:8000/mcp/',"
               "data=b'{}',method='POST',headers={'Content-Type':'application/json','Accept':'application/json, "
               "text/event-stream'})\ntry:\n print(u.urlopen(r,timeout=5).status)\nexcept e.HTTPError as x:\n print(x.code)\"")
        out["mcp gateway"] = sbx.run(mcp, shell=True, check=False, env=env).stdout.strip()
        out.update(run_check(sbx, {**OUTSIDE, "https": ["https://pypi.org/simple/", f"https://{cdn}/"] if cdn else
                                   ["https://pypi.org/simple/"], "loopback": True}, env=env))
    finally:
        rep["world"] = out
        sbx.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="nonet,grader,relay,world")
    a = ap.parse_args()
    rep: dict = {}
    fns = {"nonet": probe_nonet, "grader": probe_grader, "relay": probe_relay, "world": probe_world}

    def guard(name):
        try:
            fns[name](rep)
        except Exception as e:
            rep[name + " ERROR"] = f"{type(e).__name__}: {str(e)[:600]}"
    threads = [threading.Thread(target=guard, args=(n,)) for n in a.only.split(",")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
