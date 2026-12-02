"""Probe a prebuilt world image in an HF sandbox (no task data leaves the sandbox).

    python -m harbor_hf.probe_world IMAGE SLUG [--confine-ports 8000,...] [--flavor cpu-upgrade]

Reports: pull/start time, the image env as seen by exec, whether `start.sh SLUG` (launched
in the background, as the task healthcheck does) reaches "Startup complete!", whether the
MCP gateway on 127.0.0.1:8000 answers, and which TCP ports the services listen on. With
--confine-ports, start.sh runs under the same Landlock confinement the agent gets (outbound
TCP only to those ports), to check the services still come up. The sandbox is killed at the end.
"""

from __future__ import annotations

import argparse
import os
import time

from huggingface_hub import Sandbox

from harbor_hf import registry



def _hf_jobs_constants() -> tuple[str, str]:
    """The Landlock helper from hf_jobs.py, without importing harbor (not needed here)."""
    import ast
    from pathlib import Path

    tree = ast.parse((Path(__file__).parent / "hf_jobs.py").read_text())
    vals = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            for t in n.targets if isinstance(t, ast.Name) and t.id in ("_CONFINE_PATH", "_CONFINE_SCRIPT")}
    return vals["_CONFINE_PATH"], vals["_CONFINE_SCRIPT"]


_CONFINE_PATH, _CONFINE_SCRIPT = _hf_jobs_constants()

MCP_CHECK = (
    "python3 -c \"import sys,urllib.request as u,urllib.error as e\n"
    "r=u.Request('http://127.0.0.1:8000/mcp/',data=b'{}',method='POST',headers={'Content-Type':"
    "'application/json','Accept':'application/json, text/event-stream'})\n"
    "try:\n code=u.urlopen(r,timeout=5).status\n"
    "except e.HTTPError as x:\n code=x.code\n"
    "except Exception as x:\n code=repr(x)\n"
    "print('mcp', code)\""
)


LISTEN_SCRIPT = r"""import os
ports = {}
inode_port = {}
for f in ("/proc/net/tcp", "/proc/net/tcp6"):
    for line in open(f).read().splitlines()[1:]:
        p = line.split()
        if p[3] == "0A":  # LISTEN
            port = int(p[1].rsplit(":", 1)[1], 16)
            inode_port[p[9]] = port
            ports.setdefault(port, set())
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            t = os.readlink(f"/proc/{pid}/fd/{fd}")
            if t.startswith("socket:[") and t[8:-1] in inode_port:
                ports[inode_port[t[8:-1]]].add(open(f"/proc/{pid}/comm").read().strip())
    except OSError:
        pass
print(",".join(str(p) for p in sorted(ports)))
for p in sorted(ports):
    print(p, sorted(ports[p]))
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("slug")
    ap.add_argument("--flavor", default="cpu-upgrade")
    ap.add_argument("--confine-ports", default=None)
    ap.add_argument("--wait", type=int, default=1200)
    ap.add_argument("--base", default="python:3.13-slim-trixie",
                    help="public base the private image was built FROM")
    a = ap.parse_args()
    t0 = time.time()
    layer_plan = None
    image = a.image
    if registry.is_private_hf_image(a.image):
        layer_plan = registry.plan(a.image, a.base)
        print("layers to apply:", [(x["digest"][7:19], x["size"] // 10**6) for x in layer_plan["layers"]],
              "env:", sorted(layer_plan["env"]), "workdir:", layer_plan["workdir"],
              "user:", layer_plan["user"], flush=True)
        image = a.base
    sbx = Sandbox.create(image=image, flavor=a.flavor,
                         namespace=os.environ.get("HF_JOBS_NAMESPACE", "huggingface"),
                         idle_timeout="30m", start_timeout=1800.0,
                         labels={"harbor-probe": "world"})
    print(f"sandbox {sbx.id} ready after {time.time() - t0:.0f}s", flush=True)
    try:
        env = layer_plan["env"] if layer_plan else None
        if layer_plan:
            t1 = time.time()
            print(registry.materialize(sbx, layer_plan), f"(applied in {time.time() - t1:.0f}s)",
                  flush=True)

        def sh(cmd, timeout=120):
            r = sbx.run(cmd, shell=True, timeout=timeout, check=False, env=env)
            return (r.stdout or "") + (r.stderr or ""), r.exit_code

        print(sh("id; echo PATH=$PATH; echo PYTHONPATH=$PYTHONPATH; "
                 "echo CODE_EXEC_RUN_AS_USER=$CODE_EXEC_RUN_AS_USER; pwd; python3 -V; "
                 "uname -r; nproc; free -g | head -2; df -h / | tail -1")[0])
        start = f"nohup /app/tools/start.sh {a.slug} >/tmp/apps_start.log 2>&1 </dev/null &"
        if a.confine_ports is not None:
            sbx.files.write(_CONFINE_PATH, _CONFINE_SCRIPT)
            start = (f"exec python3 {_CONFINE_PATH} --ports={a.confine_ports} sh -c "
                     f"'mkdir -p /tests && chmod 700 /tests; {start}'")
            print("confined check:", sh(f"python3 {_CONFINE_PATH} --ports={a.confine_ports} "
                                        "python3 -c \"import socket;socket.create_connection(("
                                        "'pypi.org',443),timeout=8)\" 2>&1 | tail -1"))
        t1 = time.time()
        print("launch:", sh(start))
        ok = False
        while time.time() - t1 < a.wait:
            out, _ = sh("grep -cxF 'Startup complete!' /tmp/apps_start.log; "
                        "tail -1 /tmp/apps_start.log | cut -c1-160")
            if out.startswith("1"):
                ok = True
                break
            time.sleep(15)
        print(f"startup complete={ok} after {time.time() - t1:.0f}s", flush=True)
        print(sh("grep -iE 'error|fail|refused|denied' /tmp/apps_start.log | head -30 | cut -c1-200")[0])
        print(sh("tail -25 /tmp/apps_start.log | cut -c1-200")[0])
        print(sh(MCP_CHECK)[0])
        sbx.files.write("/tmp/.listen.py", LISTEN_SCRIPT)
        print("LISTEN", sh("python3 /tmp/.listen.py")[0])
    finally:
        sbx.kill()
        print("killed", sbx.id)


if __name__ == "__main__":
    main()
