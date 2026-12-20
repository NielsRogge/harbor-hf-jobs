"""Harbor environment backed by Hugging Face Jobs sandboxes.

Use with Harbor's custom-environment import path:

    harbor run ... --env harbor_hf.hf_jobs:HFJobsEnvironment

Each Harbor environment (agent or separate verifier) becomes one dedicated
``huggingface_hub.Sandbox`` (a Job running a small exec/file server).

There is no image build: the task's Dockerfile is *replayed* inside the sandbox.
The sandbox starts from the Dockerfile's ``FROM`` image and ``RUN``/``ENV``/
``ARG``/``WORKDIR``/``USER``/``COPY``/``ADD`` (local sources only) are applied in
order. ``COPY --from=<image>`` (e.g. the ``uv`` binary from ghcr.io/astral-sh/uv)
is served by pulling those paths from the registry on the orchestrator
(``harbor_hf.image_files``) and uploading them; ``SHELL`` changes how later ``RUN``s
are invoked. Anything else (multi-stage builds, ``COPY --from=<stage>``, remote
``ADD``, ``RUN --mount``, ...) raises, so a task is never silently built differently.

Network: HF sandboxes have no NET_ADMIN and cannot create network namespaces,
so ``no-network`` is enforced with Landlock (kernel >= 6.7, ABI >= 4): every
command is started under a ruleset that denies outbound TCP ``connect``. The
restriction is inherited by children and cannot be lifted, even by root.
Because terminus-2 starts its tmux shell during agent setup (a public phase), an
environment with *any* no-network phase is confined from the end of the build
onward, like ``docker build`` with network then ``docker run --network none``.
tmux is pre-installed during the build so agent setup needs no network.
Limits: UDP is not blocked (Landlock has no UDP control), and TCP to localhost
is blocked too. If Landlock is unavailable, ``start`` fails unless
``HF_JOBS_ALLOW_UNENFORCED_NETWORK=1`` is set.

Prebuilt images: a Dockerfile that can't be replayed (multi-stage) runs from a
prebuilt image when ``HF_JOBS_IMAGE_TEMPLATE`` is set, e.g.
``cr.hf.co/openevals/ple-world-{task}:e0c21fa`` (``{task}`` = the task dir name;
see scripts/build_world_image.sh; ``{env}`` = ``environment`` or ``tests``, the directory of
the Dockerfile, for tasks with a separate verifier image). Only the final stage's WORKDIR/USER are applied
(the image carries its own ENV). A ``verifier_image = "task"`` grader uses the same
image plus tests/ at /tests. Private ``cr.hf.co`` images (Jobs can't pull them) are
applied as layers on the public base image inside the sandbox (harbor_hf/registry.py).

Prebuilt task images (``HF_JOBS_REPLAY_IMAGE_TEMPLATE``): single-stage Dockerfiles that would
otherwise be replayed run from an image built ahead of time (scripts/build_task_image.sh), e.g.
``cr.hf.co/openevals/ple-{kind}-{task}:9ca4de8`` where ``{kind}`` is ``task`` for the agent
environment (and a ``verifier_image = "task"`` grader) and ``verifier`` for a tests/Dockerfile.
Its build layers are applied on the Dockerfile's base image like a private world image; if
no image exists for a task the Dockerfile is replayed as before.

Base images (``HF_JOBS_BASE_IMAGES``): a comma list of ``ref=replacement`` that swaps a
Dockerfile's base image for the sandbox's start image, e.g. ``python:3.12-slim=python@sha256:…``
(pin to the digest the prebuilt images were built on) or a mirror on cr.hf.co, so sandbox
starts don't depend on a moving tag or on Docker Hub's rate limits.

Task images (``[environment] docker_image``): like Harbor's docker environment, the
sandbox starts from the task's prebuilt image instead of building environment/Dockerfile
(unless ``force_build``). WORKDIR/USER come from the running image. Docker Hub can
rate-limit pulls (shared egress IPs), so starts are staggered (HF_JOBS_MAX_PARALLEL_STARTS)
and a failed start is retried with backoff (HF_JOBS_START_ATTEMPTS, default 4).

``network = false`` (task.toml schema 1.2, LHTB 2.0's reconstruction tasks) is not parsed by
Harbor 0.20.0, which runs such tasks with network. HF_JOBS_NETWORK_FALSE=no-network (default)
honours it here (agent env only, and only when no network_mode is set); "public" keeps
Harbor's behaviour.

Service tasks ("worlds"): a task with an [environment.healthcheck] starts services
inside the sandbox (PLE: MCP gateway on 8000, MCP servers, web apps, databases).
Docker's ``--network none`` still lets processes reach each other on loopback; with
Landlock that becomes a TCP port allowlist: the ports from the Dockerfile's EXPOSE,
the task's loopback MCP server URLs, environment/tools/{mcp,webapps}.json and
HF_JOBS_SERVICE_PORTS (the apps' internal ports: databases, app servers). Services
(started by the healthcheck) and the agent run under the same confinement, so the
agent reaches the services, and nothing reaches other hosts except on those ports.

Environment variables:
    HF_TOKEN                          token with job.write on the namespace
    HF_JOBS_NAMESPACE                 user or org to run and bill Jobs under
    HF_JOBS_FLAVOR                    force the flavor of CPU tasks instead of sizing from the task
    HF_JOBS_TASK_FLAVORS              per-task flavors, "task=flavor,task=flavor" (task dir names); wins
                                      over sizing and HF_JOBS_FLAVOR, for agent and verifier sandboxes alike
    HF_JOBS_GPU_FLAVOR                force the flavor of tasks that need GPUs (default: the cheapest
                                      GPU flavor matching the task's gpus/gpu_types; H100 -> h200)
    HF_JOBS_IDLE_TIMEOUT              sandbox idle timeout (default "8h": a slow self-served model can take over an hour per reply)
    HF_JOBS_ALLOW_UNENFORCED_NETWORK  "1" to run no-network tasks without confinement
    HF_JOBS_IMAGE_TEMPLATE            prebuilt image for non-replayable Dockerfiles ({task}, {kind}:
                                      "task" for environment/, "verifier" for tests/)
    HF_JOBS_TASK_IMAGE_TEMPLATE       mirror for prebuilt task images ([environment] docker_image), e.g.
                                      "cr.hf.co/openevals/lhtb-task-images-public:{task_lower}"
                                      ({task}, {task_lower}); a digest-pinned task image keeps its
                                      digest (repo@sha256:...). Must be public (Jobs can't pull private
                                      cr.hf.co images); a failed start falls back to the original image
    HF_JOBS_REPLAY_IMAGE_TEMPLATE     prebuilt image for replayable ones ({task}, {kind}); "off" = replay
    HF_JOBS_BASE_IMAGES               "ref=replacement,..." start-image substitutions for base images
    HF_JOBS_SERVICE_PORTS             extra loopback TCP ports allowed for service tasks
    HF_JOBS_START_TIMEOUT             seconds to wait for a sandbox to start (default 600;
                                      1800 for prebuilt images, which can be large)
    HF_JOBS_START_ATTEMPTS            sandbox start attempts (default 4; image pulls can 429)
    HF_JOBS_START_EXEC                shell command run in the agent's environment after it starts, before the
                                      agent (a benchmark's profile sets it; HF_JOBS_START_EXEC_TIMEOUT, 900 s)
    HF_JOBS_RUN_ATTEMPTS              attempts for a Dockerfile RUN step that failed on a download (default 3)
    HF_JOBS_MAX_PARALLEL_STARTS       concurrent sandbox starts per process (default 6)
    HF_JOBS_PREFIX_IMAGE_TEMPLATE     prebuilt image of a replayed Dockerfile's steps before its first
                                      COPY/ADD ({task}, {task_lower}, {hash}; harbor_hf/dockerfile.py):
                                      start from it and replay only the rest; falls back to a full replay
    HF_JOBS_NETWORK_FALSE             no-network (default) | public: meaning of `network = false`
    HF_JOBS_URL_DENYLIST              comma list of "host" / "host/substring": public agent envs
                                      get a filtering proxy that refuses these URLs (see _FILTER_SCRIPT)
    HF_JOBS_VERIFIER_NETWORK          confined (default) | public: "public" starts the verifier's
                                      commands without Landlock (from the upload of /tests on), so
                                      tests can reach localhost servers they start and download
                                      what test.sh fetches; processes the agent left running stay
                                      confined. DeepSWE needs it: its tests assume Docker-style
                                      loopback, which a port-based Landlock ruleset can't give.
"""

from __future__ import annotations

import ast
import asyncio
import glob
import json
import os
import random
import re
import shlex
import tempfile
import tomllib
import urllib.error
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import override

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import (
    EnvironmentCapabilities,
    EnvironmentResourceCapabilities,
)
from harbor.environments.definition import require_agent_environment_definition
from harbor.environments.tar_transfer import (
    extract_dir_from_file,
    pack_dir_to_file,
    remote_pack_command,
    remote_unpack_command,
)
from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.trial.paths import TrialPaths

from harbor_hf.image_files import fetch_image_paths, is_image_ref

from huggingface_hub import Sandbox

from harbor_hf import registry
from harbor_hf.dockerfile import _Instr, _parse_dockerfile, prefix_image, replayable, split_prefix

# Output of a Dockerfile RUN step that failed on a download rather than on the step itself.
_TRANSIENT_FETCH = re.compile(
    r"Failed to fetch|Mirror sync in progress|Hash Sum mismatch|unexpected size|"
    r"Temporary failure resolving|Could not resolve|Could not connect|Connection (?:timed out|reset|refused)|"
    r"Unable to connect|404\s+Not Found|503\s+Service Unavailable|Unable to fetch some archives|"
    r"Some index files failed to download", re.I)

# (name, vCPU, RAM GB), cheapest first. From `hf jobs hardware`.
_CPU_FLAVORS = [
    ("cpu-basic", 2, 16),
    ("cpu-upgrade", 8, 32),
    ("cpu-xl", 16, 124),
    ("cpu-performance", 32, 256),
]

# (name, vCPU, RAM GB, GPU model, GPU count), cheapest first per model. From `hf jobs hardware`.
_GPU_FLAVORS = [
    ("t4-small", 4, 15, "T4", 1), ("t4-medium", 8, 30, "T4", 1),
    ("l4x1", 8, 30, "L4", 1), ("l4x4", 48, 186, "L4", 4),
    ("a10g-small", 4, 15, "A10G", 1), ("a10g-large", 12, 46, "A10G", 1),
    ("a10g-largex2", 24, 92, "A10G", 2), ("a10g-largex4", 48, 184, "A10G", 4),
    ("l40sx1", 8, 62, "L40S", 1), ("l40sx4", 48, 382, "L40S", 4), ("l40sx8", 192, 1534, "L40S", 8),
    ("a100-large", 12, 142, "A100", 1), ("a100x4", 48, 568, "A100", 4), ("a100x8", 96, 1136, "A100", 8),
    ("rtx-pro-6000", 23, 256, "RTX-PRO-6000", 1), ("rtx-pro-6000x2", 46, 512, "RTX-PRO-6000", 2),
    ("rtx-pro-6000x4", 92, 1024, "RTX-PRO-6000", 4), ("rtx-pro-6000x8", 184, 2048, "RTX-PRO-6000", 8),
    ("h200", 23, 256, "H200", 1), ("h200x2", 46, 512, "H200", 2),
    ("h200x4", 92, 1024, "H200", 4), ("h200x8", 184, 2048, "H200", 8),
]
# A task's gpu_types entry -> the HF GPU models that can stand in for it. HF Jobs has no H100;
# the H200 is the same Hopper chip (sm_90, FP8) with more memory.
_GPU_EQUIVALENTS = {"H100": ("H200",), "A100": ("A100", "H200")}


def gpu_flavor(gpus: int, gpu_types: list[str] | None, cpus: float, mem_gb: float) -> str | None:
    """The cheapest HF Jobs GPU flavor with ``gpus`` GPUs of an accepted model, or None."""
    allowed = None
    if gpu_types:
        allowed = {m for t in gpu_types
                   for m in _GPU_EQUIVALENTS.get(t.upper(), (t.upper(),))}
    fits = [f for f in _GPU_FLAVORS
            if f[4] >= gpus and f[1] >= cpus and f[2] >= mem_gb
            and (allowed is None or f[3] in allowed)]
    # Fewest surplus GPUs first, then the list order (cheapest within a model).
    return min(fits, key=lambda f: (f[4], _GPU_FLAVORS.index(f)))[0] if fits else None

_CONFINE_PATH = "/opt/.hf-jobs-noconnect.py"
# Exec argv with outbound TCP connect denied (Landlock ABI >= 4), except to the TCP ports
# given as `--ports=p1,p2` (Landlock filters by port, not by address). Exits 111 if unsupported.
_CONFINE_SCRIPT = r"""import ctypes, os, struct, sys
libc = ctypes.CDLL(None, use_errno=True)
args = sys.argv[1:]
ports = []
if args and args[0].startswith("--ports="):
    ports = [int(p) for p in args.pop(0).split("=", 1)[1].split(",") if p]
abi = libc.syscall(444, None, 0, 1)  # landlock_create_ruleset(VERSION)
if abi < 4:
    sys.stderr.write(f"landlock ABI {abi} < 4\n"); sys.exit(111)
CONNECT_TCP = 1 << 1
attr = ctypes.create_string_buffer(struct.pack("QQ", 0, CONNECT_TCP))
fd = libc.syscall(444, attr, 16, 0)
if fd < 0:
    sys.stderr.write("landlock create failed\n"); sys.exit(111)
for p in ports:  # landlock_add_rule(fd, LANDLOCK_RULE_NET_PORT, {allowed_access, port})
    rule = ctypes.create_string_buffer(struct.pack("QQ", CONNECT_TCP, p))
    if libc.syscall(445, fd, 2, rule, 0) != 0:
        sys.stderr.write(f"landlock rule for port {p} failed\n"); sys.exit(111)
if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.syscall(446, fd, 0) != 0:
    sys.stderr.write("landlock setup failed\n"); sys.exit(111)
os.close(fd)
os.execvp(args[0], args)
"""
# The same in Perl, for images without python3 (perl-base is Essential on Debian/Ubuntu; e.g.
# rocker/r-ver verifier images). x86_64 syscall numbers, as above; prctl is 157.
_CONFINE_PL_PATH = "/opt/.hf-jobs-noconnect.pl"
_CONFINE_PL_SCRIPT = r"""use strict;
my @args = @ARGV; my @ports;
if (@args && $args[0] =~ /^--ports=(.*)$/) { shift @args; @ports = grep { length } split /,/, $1; }
my $abi = syscall(444, 0, 0, 1);
if ($abi < 4) { print STDERR "landlock ABI $abi < 4\n"; exit 111; }
my $CONNECT_TCP = 1 << 1;
my $attr = pack("QQ", 0, $CONNECT_TCP);
my $fd = syscall(444, $attr, 16, 0);
if ($fd < 0) { print STDERR "landlock create failed\n"; exit 111; }
for my $p (@ports) {
    my $rule = pack("QQ", $CONNECT_TCP, $p);
    if (syscall(445, $fd, 2, $rule, 0) != 0) { print STDERR "landlock rule for port $p failed\n"; exit 111; }
}
if (syscall(157, 38, 1, 0, 0, 0) != 0 || syscall(446, $fd, 0) != 0) { print STDERR "landlock setup failed\n"; exit 111; }
exec { $args[0] } @args or do { print STDERR "exec $args[0]: $!\n"; exit 127; };
"""
# Runs the Python helper, or the Perl one where the image has no python3.
_CONFINE_SH_PATH = "/opt/.hf-jobs-confine.sh"
_CONFINE_SH_SCRIPT = f"""if command -v python3 >/dev/null 2>&1; then exec python3 {_CONFINE_PATH} "$@"; fi
exec perl {_CONFINE_PL_PATH} "$@"
"""
# Commands that may run longer than this are run detached and polled (see _detached_exec).
_STREAM_EXEC_MAX_SEC = 300
_POLL_FAIL_MAX_SEC = 600  # give up on a sandbox that stays unreachable this long

_NET_CHECK = (
    "if command -v python3 >/dev/null 2>&1; then "
    "python3 -c \"import socket;socket.create_connection(('pypi.org',443),timeout=8)\"; else "
    "perl -MIO::Socket::INET -e "
    "'IO::Socket::INET->new(PeerAddr => q(pypi.org:443), Timeout => 8) or die qq(connect: $!\\n)'; fi"
)

# Allowlist mode: an HTTPS CONNECT proxy on loopback, started outside Landlock, forwards
# only to the allowed hosts; confined processes may connect only to its port (plus the
# loopback service ports in HF_JOBS_LOOPBACK_PORTS, e.g. PLE's judge relay on 8765).
_PROXY_PORT = 18443
_PROXY_PATH = "/opt/.hf-jobs-proxy.py"
_PROXY_SCRIPT = r"""import asyncio, sys
ALLOWED = set(h.lower() for h in sys.argv[2].split(",") if h)
async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data); await w.drain()
    except Exception:
        pass
    finally:
        w.close()
async def handle(r, w):
    try:
        line = (await r.readline()).decode("latin-1").split()
        while (await r.readline()) not in (b"\r\n", b"\n", b""):
            pass
        host, _, port = (line[1] if len(line) > 1 else "").rpartition(":")
        if len(line) < 2 or line[0] != "CONNECT" or host.lower() not in ALLOWED or port != "443":
            w.write(b"HTTP/1.1 403 Forbidden\r\n\r\n"); await w.drain(); w.close(); return
        ur, uw = await asyncio.open_connection(host, 443)
        w.write(b"HTTP/1.1 200 Connection established\r\n\r\n"); await w.drain()
        await asyncio.gather(pipe(r, uw), pipe(ur, w))
    except Exception:
        w.close()
async def main():
    srv = await asyncio.start_server(handle, "127.0.0.1", int(sys.argv[1]))
    async with srv:
        await srv.serve_forever()
asyncio.run(main())
"""


def _proxy_check(host: str, expect_ok: bool) -> str:
    """Shell command: CONNECT to host:443 through the proxy; exit 0 iff the outcome matches."""
    return (
        "python3 -c \"import socket,sys;s=socket.create_connection(('127.0.0.1',"
        f"{_PROXY_PORT}),timeout=10);s.sendall(b'CONNECT {host}:443 HTTP/1.1\\r\\n\\r\\n');"
        "ok=b' 200 ' in s.recv(200);"
        f"sys.exit(0 if ok=={expect_ok} else 1)\""
    )


# Filtered mode (public tasks with HF_JOBS_URL_DENYLIST): like allowlist mode, confined
# processes may only reach a loopback proxy, but this one forwards everything except denied
# URLs. Entries are "host" (refuse the host) or "host/substring" (refuse requests whose
# URL-decoded, lower-cased path+query contains the substring). Hosts with substring rules are
# intercepted: the proxy terminates TLS with a leaf certificate from a per-run CA installed in
# the sandbox's trust stores, checks every request (one request per connection: it forces
# `Connection: close`), and re-encrypts upstream. Everything else is a plain CONNECT tunnel.
# Non-HTTP protocols (ssh, raw TCP) are not available in this mode.
_FILTER_PORT = 18445
_FILTER_DIR = "/opt/.hf-jobs-filter"
_FILTER_SCRIPT = r"""import ipaddress, json, socket, socketserver, ssl, sys, threading, time, urllib.parse
import os
PORT = int(sys.argv[1]); CFG = json.load(open(sys.argv[2]))
DENY_HOSTS = set(CFG["deny_hosts"]); RULES = {h: tuple(v) for h, v in CFG["rules"].items()}
GLOBAL = RULES.pop("*", ())  # "*/x": substring rules applied on every intercepted host
LOG = CFG["log"]
SRV = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); SRV.load_cert_chain(CFG["cert"], CFG["key"])
# Keep the rules and the key out of the agent's reach: only this process (which confined
# processes cannot ptrace) holds them from here on.
for path in (sys.argv[2], CFG["key"], CFG["cert"], __file__):
    try: os.remove(path)
    except OSError: pass
SRV.set_alpn_protocols(["http/1.1"])
UP = ssl.create_default_context()
if not UP.cert_store_stats().get("x509_ca"):
    UP.check_hostname = False; UP.verify_mode = ssl.CERT_NONE
LOCK = threading.Lock()
def log(kind, host, target):
    with LOCK, open(LOG, "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {kind} {host} {target[:300]}\n")
def norm(h):  # "Example.COM." and "example.com" are the same host
    return (h or "").strip().strip("[]").lower().rstrip(".")
def is_ip(h):
    try: ipaddress.ip_address(h); return True
    except ValueError: return False
def host_denied(h):
    h = norm(h)
    return h in DENY_HOSTS or any(d.startswith(".") and (h.endswith(d) or h == d[1:]) for d in DENY_HOSTS)
def rules_for(h):
    h = norm(h)
    if h in RULES:
        return RULES[h] + GLOBAL
    for d, v in RULES.items():
        if d.startswith(".") and (h.endswith(d) or h == d[1:]):
            return v + GLOBAL
    return None
def denied(host, target):
    h = norm(host)
    if host_denied(h):
        return True
    t = urllib.parse.unquote(urllib.parse.unquote(urllib.parse.unquote(target))).lower()
    return any(x in t for x in (rules_for(h) or ()))
def peek_hello(sock):
    # (is_tls, sni) from the client's first bytes, left unread in the socket. Tunnels are
    # judged by the name the client really talks to: CONNECT to a bare IP or to an unlisted
    # alias with the SNI of a listed host was a way around the CONNECT-host check.
    sock.settimeout(15)
    try:
        data = b""
        for _ in range(200):
            data = sock.recv(16389, socket.MSG_PEEK)
            if not data:
                return False, None
            if data[0] != 0x16:
                return False, None
            if len(data) >= 5 and len(data) >= 5 + int.from_bytes(data[3:5], "big"):
                break
            time.sleep(0.05)
    except OSError:
        return False, None
    finally:
        sock.settimeout(None)
    try:
        i = 5 + 4 + 2 + 32
        i += 1 + data[i]
        i += 2 + int.from_bytes(data[i:i + 2], "big")
        i += 1 + data[i]
        end = i + 2 + int.from_bytes(data[i:i + 2], "big"); i += 2
        while i + 4 <= end:
            typ = int.from_bytes(data[i:i + 2], "big"); ln = int.from_bytes(data[i + 2:i + 4], "big")
            if typ == 0:
                j = i + 4 + 2
                if data[j] == 0:
                    n = int.from_bytes(data[j + 1:j + 3], "big")
                    return True, data[j + 3:j + 3 + n].decode("ascii", "replace")  # SNI is ASCII (A-labels)
            i += 4 + ln
    except Exception:
        pass
    return True, None
def read_head(f):
    lines = []
    while True:
        line = f.readline(65537)
        if not line:
            return None
        lines.append(line)
        if line in (b"\r\n", b"\n"):
            return lines
def close_head(lines, path=None):
    first = lines[0]
    if path is not None:
        m, _, v = first.decode("latin-1").split(" ", 2)
        first = f"{m} {path} {v}".encode("latin-1")
    keep = [l for l in lines[1:-1] if l.split(b":", 1)[0].strip().lower()
            not in (b"connection", b"proxy-connection", b"keep-alive")]
    return first + b"".join(keep) + b"Connection: close\r\n\r\n"
FORBIDDEN = (b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nConnection: close\r\n"
             b"Content-Length: 47\r\n\r\nBlocked by the evaluation sandbox (benchmark)\n")
def pump(src_read, dst):
    try:
        while True:
            data = src_read(65536)
            if not data:
                break
            dst.sendall(data)
    except Exception:
        pass
    finally:
        try: dst.shutdown(socket.SHUT_WR)
        except Exception: pass
def splice(client_read, client_sock, up):
    t = threading.Thread(target=pump, args=(client_read, up), daemon=True); t.start()
    pump(up.recv, client_sock); t.join(timeout=60)
class Handler(socketserver.StreamRequestHandler):
    rbufsize = 0  # unbuffered: the client's TLS hello must stay in the socket for peek_hello
    def handle(self):
        head = read_head(self.rfile)
        if not head:
            return
        try:
            method, target, _ = head[0].decode("latin-1").split(" ", 2)
        except ValueError:
            return
        if method == "CONNECT":
            host, _, port = target.rpartition(":")
            host = norm(host); port = int(port or 443)
            if host_denied(host):
                log("DENY", host, target); self.wfile.write(FORBIDDEN); return
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n"); self.wfile.flush()
            tls, sni = peek_hello(self.connection)
            name = norm(sni) if sni else host
            if host_denied(name) or (is_ip(host) and not sni) or (not tls and rules_for(host) is not None):
                log("DENY", name, f"tunnel {target} tls={tls} sni={sni}"); return
            if rules_for(name) is None and rules_for(host) is None:
                try:
                    up = socket.create_connection((host, port), timeout=30); up.settimeout(None)
                except OSError:
                    return
                splice(self.connection.recv, self.connection, up); return
            host = name if rules_for(name) is not None else host
            try:
                c = SRV.wrap_socket(self.connection, server_side=True)
            except Exception:
                return
            f = c.makefile("rb")
            inner = read_head(f)
            if not inner:
                return
            path = inner[0].decode("latin-1").split(" ")[1] if len(inner[0].split()) > 1 else "/"
            hh = [l.split(b":", 1)[1].decode("latin-1").strip() for l in inner[1:]
                  if l.split(b":", 1)[0].strip().lower() == b"host"]
            hh = norm(hh[0].rsplit(":", 1)[0] if hh and not hh[0].endswith("]") else (hh[0] if hh else host))
            if denied(host, path) or (hh != host and (host_denied(hh) or denied(hh, path))):
                log("DENY", host, path); c.sendall(FORBIDDEN); c.close(); return
            try:
                up = UP.wrap_socket(socket.create_connection((host, port), timeout=30), server_hostname=host)
                up.settimeout(None)
            except Exception:
                c.sendall(b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n"); c.close(); return
            up.sendall(close_head(inner))
            splice(f.read1, c, up); return
        # plain HTTP through the proxy: METHOD http://host[:port]/path
        u = urllib.parse.urlsplit(target)
        host = norm(u.hostname); path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        if u.scheme != "http" or not host or denied(host, path):
            log("DENY", host, target); self.wfile.write(FORBIDDEN); return
        try:
            up = socket.create_connection((host, u.port or 80), timeout=30); up.settimeout(None)
        except OSError:
            self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n"); return
        up.sendall(close_head(head, path))
        splice(self.connection.recv, self.connection, up)
class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True; allow_reuse_address = True
Server(("127.0.0.1", PORT), Handler).serve_forever()
"""
_FILTER_CHECK = r"""import os, ssl, sys, urllib.error, urllib.request
ctx = ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])
def status(url):
    try:
        return urllib.request.urlopen(url, timeout=30, context=ctx).status
    except urllib.error.HTTPError as e:
        # 403 from the filter itself vs. an upstream 403 (e.g. bot-blocking sites)
        return "filtered" if b"evaluation sandbox" in e.read(200) else e.code
    except Exception as e:
        if "Tunnel connection failed: 403" in str(e):
            return "filtered"
        return f"{type(e).__name__}: {e}"[:200]
r = {u: status(u) for u in sys.argv[1:]}
print(r)
"""


def _parse_url_denylist(spec: str) -> tuple[set[str], dict[str, list[str]]]:
    hosts: set[str] = set()
    rules: dict[str, list[str]] = {}
    for item in (x.strip() for x in spec.split(",")):
        if not item:
            continue
        host, _, sub = item.partition("/")
        host = host.lower()
        if host == "*" and sub:  # applies on every intercepted host
            rules.setdefault("*", []).append(sub.lower())
            continue
        if "*" in host or not host.strip("."):
            raise ValueError(f"HF_JOBS_URL_DENYLIST: hostnames or .suffixes only, not {item!r}")
        if sub:
            rules.setdefault(host, []).append(sub.lower())
        else:
            hosts.add(host)
    return hosts, rules


_MITM_CACHE: dict[tuple[str, ...], tuple[bytes, bytes, bytes]] = {}


def _mitm_certs(hosts: list[str]) -> tuple[bytes, bytes, bytes]:
    """(CA cert, leaf cert, leaf key) PEMs for the intercepted hosts; one CA per process."""
    key = tuple(sorted(hosts))
    if key in _MITM_CACHE:
        return _MITM_CACHE[key]
    import datetime

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "harbor-hf-jobs evaluation filter CA")])
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
          .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
          .not_valid_before(now - datetime.timedelta(days=1))
          .not_valid_after(now + datetime.timedelta(days=30))
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                       content_commitment=False, key_encipherment=False,
                                       data_encipherment=False, key_agreement=False,
                                       encipher_only=False, decipher_only=False), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .sign(ca_key, hashes.SHA256()))
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, key[0].lstrip("."))]))
            .issuer_name(ca_name).public_key(leaf_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=30))
            .add_extension(x509.SubjectAlternativeName(
                [x509.DNSName(n) for h in key for n in ((h[1:], "*" + h) if h.startswith(".") else (h,))]),
                critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
                           critical=False)
            .sign(ca_key, hashes.SHA256()))
    pem = serialization.Encoding.PEM
    out = (ca.public_bytes(pem), leaf.public_bytes(pem),
           leaf_key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    _MITM_CACHE[key] = out
    return out


# Model relay for agents that call the model from inside the sandbox (codex): a loopback
# HTTP server started *before* confinement, so it alone can reach the model host. It holds
# the token (read from a file it deletes; the process is non-dumpable, and Landlock already
# forbids confined processes to ptrace it), forwards only /v1/* to the one upstream host,
# adds auth + X-HF-Bill-To, pins the model id, and serves the Responses API on top of the
# router's Chat Completions (harbor_hf/relay.py). The agent gets a dummy key.
_RELAY_PORT = 18444
# The relay and the loopback proxies are Python scripts. Bare task images (e.g. ubuntu:24.04 in
# Terminal-Bench 2.1) have no python3: fall back to the preinstalled agent's Python.
_FIND_PY = ("PY=$(command -v python3 || ls /opt/hf-mswea/tools/mini-swe-agent/bin/python3 "
            "/opt/hf-pi-py/bin/python3 2>/dev/null | head -1); ")
_RELAY_PATH = "/opt/.hf-jobs-relay.py"
_RELAY_TOKEN_PATH = "/root/.hf-jobs-relay-token"
_RELAY_SCRIPT = (Path(__file__).parent / "relay.py").read_text()  # stdlib only
# Installs an agent CLI while the sandbox still has network (agent setup runs confined).
# {version} is substituted. Node from nodejs.org (the task images have python3, not node).
_PREINSTALL = {
    "codex": r"""set -e
# Private Node in /opt/hf-codex-node: world images run their own apps on the system Node.
N=/opt/hf-codex-node
python3 -c "import urllib.request;urllib.request.urlretrieve('https://nodejs.org/dist/v22.21.1/node-v22.21.1-linux-x64.tar.gz','/tmp/node.tgz')"
mkdir -p $N && tar -xzf /tmp/node.tgz -C $N --strip-components=1 && rm -f /tmp/node.tgz
PATH=$N/bin:$PATH $N/bin/npm install -g --prefix $N --no-fund --no-audit @openai/codex@{version} \
  >/tmp/.codex-install.log 2>&1 || { tail -20 /tmp/.codex-install.log; exit 1; }
JS=$(readlink -f $N/bin/codex)
# Launcher on PATH that uses the private Node. For `codex exec` with OPENAI_BASE_URL (the
# relay), register it as a custom provider: as the built-in "openai" provider codex uses
# OpenAI-only server-side compaction ("remote compaction v2 expected exactly one compaction
# output item") and WebSockets; a custom Responses provider compacts locally over HTTP.
cat > /usr/local/bin/codex <<SH
#!/bin/sh
if [ "\$1" = exec ] && [ -n "\$OPENAI_BASE_URL" ]; then
  shift
  exec $N/bin/node $JS exec -c model_provider=hfrelay \\
    -c "model_providers.hfrelay={name=\\"hf-relay\\",base_url=\\"\$OPENAI_BASE_URL\\",env_key=\\"OPENAI_API_KEY\\",wire_api=\\"responses\\"}" "\$@"
fi
exec $N/bin/node $JS "\$@"
SH
chmod 755 /usr/local/bin/codex; chmod -R a+rX $N
# codex provides apply_patch as a PATH alias of its native binary (argv[0] dispatch), but
# refuses to create aliases when CODEX_HOME is under /tmp (where Harbor puts it).
BIN=$(find $N/lib/node_modules/@openai -type f -name codex -perm -u+x 2>/dev/null | grep -v '/bin/codex.js' | head -1)
[ -n "$BIN" ] && ln -sf "$BIN" /usr/local/bin/apply_patch && ln -sf "$BIN" /usr/local/bin/applypatch
codex --version; printf '*** Begin Patch\n*** Add File: /tmp/.ap-test\n+ok\n*** End Patch\n' | apply_patch >/dev/null 2>&1 \
  && grep -qx ok /tmp/.ap-test && echo "apply_patch ok ($BIN)"; rm -f /tmp/.ap-test
""",
    # Claude Code: its native binary straight from the npm registry (the platform package the
    # @anthropic-ai/claude-code launcher installs), so the image needs no Node. glibc or musl build.
    "claude-code": r"""set -e
C=/opt/hf-claude-code; mkdir -p $C
if ls /lib/ld-musl-* >/dev/null 2>&1; then P=claude-code-linux-x64-musl; else P=claude-code-linux-x64; fi
U=https://registry.npmjs.org/@anthropic-ai/$P/-/$P-{version}.tgz
fetch() {
  { command -v curl >/dev/null && curl -fsSL $U -o /tmp/cc.tgz; } ||
  { command -v wget >/dev/null && wget -qO /tmp/cc.tgz $U; } ||
  { command -v python3 >/dev/null && python3 -c "import urllib.request;urllib.request.urlretrieve('$U','/tmp/cc.tgz')" 2>/dev/null; }
}
fetch || { if command -v apt-get >/dev/null; then apt-get update -qq >/dev/null; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates >/dev/null
           elif command -v apk >/dev/null; then apk add --no-cache curl ca-certificates >/dev/null; fi; fetch; } \
  || { echo "could not fetch $U (no working curl, wget or python3, and no package manager)"; exit 1; }
tar -xzf /tmp/cc.tgz -C $C --strip-components=1 package/claude && rm -f /tmp/cc.tgz
install -m 755 $C/claude /usr/local/bin/claude && rm -rf $C
claude --version
""",
    # mini-swe-agent (Artificial Analysis's Terminal-Bench harness) in a private uv tool dir with
    # its own Python, so the task's Python is untouched. Static (musl) uv runs on any libc.
    "mini-swe-agent": r"""set -e
M=/opt/hf-mswea; mkdir -p $M/bin
U=https://github.com/astral-sh/uv/releases/download/0.7.13/uv-x86_64-unknown-linux-musl.tar.gz
fetch() {
  { command -v curl >/dev/null && curl -fsSL $U -o /tmp/uv.tgz; } ||
  { command -v wget >/dev/null && wget -qO /tmp/uv.tgz $U; } ||
  { command -v python3 >/dev/null && python3 -c "import urllib.request;urllib.request.urlretrieve('$U','/tmp/uv.tgz')" 2>/dev/null; }
}
# Images without curl/wget, or whose Python lacks CA certificates: install curl + certificates.
fetch || { if command -v apt-get >/dev/null; then apt-get update -qq >/dev/null; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates >/dev/null
           elif command -v apk >/dev/null; then apk add --no-cache curl ca-certificates >/dev/null; fi; fetch; } \
  || { echo "could not fetch uv (no working curl, wget or python3, and no package manager)"; exit 1; }
tar -xzf /tmp/uv.tgz -C $M/bin --strip-components=1 && rm -f /tmp/uv.tgz
export UV_TOOL_DIR=$M/tools UV_TOOL_BIN_DIR=/usr/local/bin UV_PYTHON_INSTALL_DIR=$M/python UV_CACHE_DIR=/tmp/.uv-cache UV_PYTHON_PREFERENCE=only-managed
# uv uses its own TLS roots, so it works without the image's certificates. One retry for flaky downloads.
for i in 1 2; do $M/bin/uv tool install --python 3.12 "mini-swe-agent=={version}" >/tmp/.mswea-install.log 2>&1 && break
  [ $i = 2 ] && { grep -iE "error|fail" /tmp/.mswea-install.log | tail -8; tail -5 /tmp/.mswea-install.log; exit 1; }; sleep 5; done
rm -rf /tmp/.uv-cache; chmod -R a+rX $M
MSWEA_CONFIGURED=true mini-swe-agent --help >/dev/null && echo "mini-swe-agent {version} ok"
""",
    # Pi (pi.dev, @earendil-works/pi-coding-agent; 0.x: @mariozechner/) on a private Node in /opt/hf-pi-node, so the
    # task's own Node (if any) is untouched. Launcher on PATH; harbor_hf/pi_agent.py runs it.
    "pi": r"""set -e
N=/opt/hf-pi-node; mkdir -p $N
U=https://nodejs.org/dist/v22.21.1/node-v22.21.1-linux-x64.tar.gz
if ls /lib/ld-musl-* >/dev/null 2>&1; then U=https://unofficial-builds.nodejs.org/download/release/v22.21.1/node-v22.21.1-linux-x64-musl.tar.gz; fi
fetch() {
  { command -v curl >/dev/null && curl -fsSL $U -o /tmp/node.tgz; } ||
  { command -v wget >/dev/null && wget -qO /tmp/node.tgz $U; } ||
  { command -v python3 >/dev/null && python3 -c "import urllib.request;urllib.request.urlretrieve('$U','/tmp/node.tgz')" 2>/dev/null; }
}
fetch || { if command -v apt-get >/dev/null; then apt-get update -qq >/dev/null; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates >/dev/null
           elif command -v apk >/dev/null; then apk add --no-cache curl ca-certificates libstdc++ >/dev/null; fi; fetch; } \
  || { echo "could not fetch $U (no working curl, wget or python3, and no package manager)"; exit 1; }
tar -xzf /tmp/node.tgz -C $N --strip-components=1 && rm -f /tmp/node.tgz
# Pi 1.x (built-in MCP) is published as @earendil-works/pi-coding-agent; 0.x as @mariozechner/.
PKG=@earendil-works/pi-coding-agent; case "{version}" in 0.*) PKG=@mariozechner/pi-coding-agent;; esac
for i in 1 2; do PATH=$N/bin:$PATH $N/bin/npm install -g --prefix $N --no-fund --no-audit --ignore-scripts $PKG@{version} \
  >/tmp/.pi-install.log 2>&1 && break; [ $i = 2 ] && { tail -20 /tmp/.pi-install.log; exit 1; }; sleep 5; done
# The model relay is a Python script started outside this shell's PATH: link a python3 at a fixed
# path (the image's own, e.g. from conda; else a standalone uv-managed one).
P=/opt/hf-pi-py; mkdir -p $P/bin
if command -v python3 >/dev/null 2>&1; then
  ln -sf "$(command -v python3)" $P/bin/python3
else
  U=https://github.com/astral-sh/uv/releases/download/0.7.13/uv-x86_64-unknown-linux-musl.tar.gz; fetch && mv /tmp/node.tgz /tmp/uv.tgz
  tar -xzf /tmp/uv.tgz -C $P/bin --strip-components=1 && rm -f /tmp/uv.tgz
  UV_PYTHON_INSTALL_DIR=$P/python UV_CACHE_DIR=/tmp/.uv-cache $P/bin/uv python install 3.12 >/tmp/.pi-py.log 2>&1 \
    || { tail -5 /tmp/.pi-py.log; exit 1; }
  ln -sf "$(UV_PYTHON_INSTALL_DIR=$P/python $P/bin/uv python find 3.12)" $P/bin/python3
  rm -rf /tmp/.uv-cache; chmod -R a+rX $P; $P/bin/python3 --version
fi
JS=$(readlink -f $N/bin/pi)
printf '#!/bin/sh\nexec %s/bin/node %s "$@"\n' "$N" "$JS" > /usr/local/bin/pi
chmod 755 /usr/local/bin/pi; chmod -R a+rX $N; rm -rf /root/.npm
PI_OFFLINE=1 pi --version
""",
}


def _map_base_image(image: str) -> str:
    """The sandbox start image for a Dockerfile base image (HF_JOBS_BASE_IMAGES)."""
    for pair in os.environ.get("HF_JOBS_BASE_IMAGES", "").split(","):
        ref, sep, repl = pair.strip().partition("=")
        if sep and ref == image:
            return repl
    return image


class DockerfileReplayError(ValueError):
    pass


@dataclass
class _BuildState:
    env: dict[str, str] = field(default_factory=dict)
    args: dict[str, str] = field(default_factory=dict)
    workdir: str = "/"
    user: str | None = None
    shell: list[str] | None = None  # SHELL ["/bin/bash", "-o", "pipefail", "-c"]
    # The base image's own environment: only for substituting e.g. $PATH in
    # `ENV PATH=/opt/venv/bin:$PATH` (the sandbox's processes inherit it already).
    image_env: dict[str, str] = field(default_factory=dict)


def _json_array(args: str) -> list[str] | None:
    """Docker's exec form: the arguments parse as a JSON array of strings; otherwise shell form."""
    if not args.startswith("["):
        return None
    try:
        val = json.loads(args)
    except json.JSONDecodeError:
        return None
    return val if isinstance(val, list) and all(isinstance(v, str) for v in val) else None


def _parse_kv(args: str) -> dict[str, str]:
    """Parse ENV/ARG ``k=v k2="v 2"`` or legacy ``ENV k v`` forms."""
    tokens = shlex.split(args)
    if tokens and "=" not in tokens[0]:
        return {tokens[0]: " ".join(tokens[1:])}
    out: dict[str, str] = {}
    for tok in tokens:
        k, _, v = tok.partition("=")
        out[k] = v
    return out


def _substitute(value: str, scope: dict[str, str]) -> str:
    """Docker-style ``$VAR``, ``${VAR}``, ``${VAR:-default}``, ``${VAR:+alt}``; unknown stay."""
    def sub(m: re.Match) -> str:
        name = m.group(1) or m.group(4)
        op, word = m.group(2), m.group(3)
        val = scope.get(name)
        if op == ":-":
            return val if val else _substitute(word, scope)
        if op == ":+":
            return _substitute(word, scope) if val else ""
        return val if val is not None else m.group(0)
    return re.sub(r"\$\{(\w+)(?:(:[-+])([^}]*))?\}|\$(\w+)", sub, value)


def _stages(instrs: list[_Instr]) -> list[tuple[str, str | None, list[_Instr]]]:
    """Split into stages: (base image or parent stage, stage name, instructions)."""
    stages: list[tuple[str, str | None, list[_Instr]]] = []
    for ins in instrs:
        if ins.op == "FROM":
            toks = [t for t in ins.args.split() if not t.startswith("--")]
            name = toks[2].lower() if len(toks) >= 3 and toks[1].upper() == "AS" else None
            stages.append((toks[0], name, []))
        elif stages:
            stages[-1][2].append(ins)
    return stages


def _final_stage_chain(instrs: list[_Instr]) -> list[_Instr]:
    """Instructions of the final stage and the stages it is built FROM, root first."""
    stages = _stages(instrs)
    by_name = {name: (base, body) for base, name, body in stages if name}
    base, _, body = stages[-1]
    chain = [body]
    seen: set[str] = set()
    while base.lower() in by_name and base.lower() not in seen:
        seen.add(base.lower())
        base, body = by_name[base.lower()]
        chain.append(body)
    return [i for body in reversed(chain) for i in body]


def _final_base_image(instrs: list[_Instr]) -> str:
    """The external image the final stage is ultimately built FROM."""
    stages = _stages(instrs)
    by_name = {name: base for base, name, _ in stages if name}
    base = stages[-1][0]
    seen: set[str] = set()
    while base.lower() in by_name and base.lower() not in seen:
        seen.add(base.lower())
        base = by_name[base.lower()]
    return base


def _raw_network_false(task_toml: Path) -> bool:
    """True if task.toml sets `[environment] network = false` and no network_mode.

    Schema 1.2's `network` key is not a field of Harbor 0.20.0's EnvironmentConfig, so
    Harbor silently drops it and the task runs with network.
    """
    try:
        env = tomllib.loads(task_toml.read_text()).get("environment", {})
    except (OSError, tomllib.TOMLDecodeError):
        return False
    return env.get("network") is False and "network_mode" not in env and "allow_internet" not in env


_START_SLOTS: asyncio.Semaphore | None = None


def _private_pull() -> bool:
    """HF_JOBS_PRIVATE_PULL=1: sandboxes start from private cr.hf.co images directly (Jobs pull
    them since 2026-12-08) instead of streaming their layers onto the public base."""
    return os.environ.get("HF_JOBS_PRIVATE_PULL", "") == "1"


def _start_slots() -> asyncio.Semaphore:
    global _START_SLOTS
    if _START_SLOTS is None:
        _START_SLOTS = asyncio.Semaphore(int(os.environ.get("HF_JOBS_MAX_PARALLEL_STARTS", "6")))
    return _START_SLOTS


def _mirror_image(template: str, task_image: str, task: str) -> str:
    """Task image -> its mirror. Digest-pinned images keep the digest (same bytes, verified)."""
    mapped = template.replace("{task_lower}", task.lower()).replace("{task}", task)
    if "@sha256:" in task_image:
        repo = mapped.split("@")[0]
        last = repo.rsplit("/", 1)[-1]
        if ":" in last:  # drop the tag: pin by digest instead
            repo = repo[: len(repo) - len(last)] + last.split(":")[0]
        mapped = f"{repo}@{task_image.split('@', 1)[1]}"
    return mapped


def _url_port(url: str | None) -> int | None:
    m = re.match(r"^\w+://(127\.0\.0\.1|localhost|\[::1\])(?::(\d+))?", url or "")
    if not m:
        return None
    return int(m.group(2)) if m.group(2) else (443 if url.startswith("https") else 80)


class _ExecEvents:
    """Frame NDJSON on LF only, preserving Unicode separators inside JSON strings."""

    def __init__(self, response):
        self.response = response

    def iter_lines(self):
        pending = bytearray()
        for chunk in self.response.iter_bytes():
            parts = chunk.split(b"\n")
            pending.extend(parts[0])
            for part in parts[1:]:
                yield pending.removesuffix(b"\r").decode("utf-8")
                pending = bytearray(part)
        if pending:
            yield pending.decode("utf-8")


class _ExecSandbox(Sandbox):
    # huggingface_hub 2.4.0 uses response.iter_lines() in _iter_events.
    # httpx2 splits even on U+0085, U+2028 and U+2029. Only adapt /exec
    # framing, leaving parsing, callbacks and exit handling to Sandbox.run.
    @contextmanager
    def _stream(self, method, resource, **kwargs):
        with super()._stream(method, resource, **kwargs) as response:
            yield _ExecEvents(response) if resource == "/exec" else response


class HFJobsEnvironment(BaseEnvironment):
    @classmethod
    @override
    def preflight(cls) -> None:
        from huggingface_hub import get_token

        if not get_token():
            raise SystemExit("HF Jobs environment needs HF_TOKEN (with job.write).")

    def __init__(
        self,
        environment_dir: Path,
        environment_name: str,
        session_id: str,
        trial_paths: TrialPaths,
        task_env_config: EnvironmentConfig,
        *args,
        **kwargs,
    ):
        super().__init__(
            environment_dir=environment_dir,
            environment_name=environment_name,
            session_id=session_id,
            trial_paths=trial_paths,
            task_env_config=task_env_config,
            **kwargs,
        )
        self._sandbox: Sandbox | None = None
        self._sandbox_is_root = True  # set from `id -u` once the sandbox runs
        self._state = _BuildState()
        self._confined = False  # Landlock active for every exec from now on
        self._allowed_ports: list[int] = []
        policies = [self.network_policy, *self._phase_network_policies]
        # The strictest policy any phase needs decides the confinement for the whole
        # environment (Landlock cannot be relaxed or tightened for running processes).
        if any(p.network_mode == NetworkMode.NO_NETWORK for p in policies):
            self._net_mode = "no-network"
            self._allowed_hosts: list[str] = []
        elif any(p.network_mode == NetworkMode.ALLOWLIST for p in policies):
            self._net_mode = "allowlist"
            self._allowed_hosts = sorted({
                h for p in policies if p.network_mode == NetworkMode.ALLOWLIST
                for h in p.allowed_hosts
            })
        else:
            self._net_mode = "public"
            self._allowed_hosts = []
        # Agent env only (the verifier env is built from tests/, not environment/).
        self._is_agent_env = self.environment_dir.name == "environment"
        if (self._net_mode == "public" and self._is_agent_env
                and os.environ.get("HF_JOBS_NETWORK_FALSE", "no-network") == "no-network"
                and _raw_network_false(self.environment_dir.parent / "task.toml")):
            self._net_mode = "no-network"
            self._network_false = True
        else:
            self._network_false = False
        # URL denylist for public agent envs (e.g. LHTB: keep agents away from the benchmark's
        # own solutions and published trajectories); see _FILTER_SCRIPT.
        deny = os.environ.get("HF_JOBS_URL_DENYLIST", "") if self._is_agent_env else ""
        self._deny_hosts, self._deny_rules = _parse_url_denylist(deny)
        if self._net_mode == "public" and (self._deny_hosts or self._deny_rules):
            self._net_mode = "filtered"
        self._needs_confinement = self._net_mode != "public"
        relay = os.environ.get("HF_JOBS_MODEL_RELAY", "") if self._is_agent_env else ""
        # "host|model|bill_to", e.g. "router.huggingface.co|zai-org/GLM-5.3-Flash:fireworks-ai|huggingface"
        self._relay = relay.split("|") if relay else None
        self._preinstall = os.environ.get("HF_JOBS_AGENT_PREINSTALL", "") if self._is_agent_env else ""
        self._prebuilt: str | None = None

    # ------------------------------------------------------------------ meta

    @staticmethod
    @override
    def type() -> str:  # custom environments are loaded by import path
        return "hf-jobs"

    @classmethod
    @override
    def resource_capabilities(cls) -> EnvironmentResourceCapabilities:
        # Flavors are fixed machine sizes: a request picks one at least that big.
        return EnvironmentResourceCapabilities(cpu_request=True, memory_request=True)

    @property
    @override
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(
            gpus=True,  # GPU flavors (_GPU_FLAVORS)
            disable_internet=True,
            network_allowlist=True,
            network_allowlist_hostnames=True,
            dynamic_network_policy=True,
        )

    @staticmethod
    def _task_image_context(environment_dir: Path) -> Path | None:
        """For a `verifier_image = "task"` grader: the task's environment/ to build from.

        Harbor hands the verifier environment the task's tests/ dir. When that has no
        Dockerfile and the task declares `verifier_image = "task"`, the grader image is
        the task's own image plus tests/ at /tests (as the PLE kit builds it:
        `FROM <task image>` + `COPY . /tests`).
        """
        if (environment_dir / "Dockerfile").exists():
            return None
        task_dir = environment_dir.parent
        env_dir = task_dir / "environment"
        try:
            meta = tomllib.loads((task_dir / "task.toml").read_text()).get("metadata", {})
        except (OSError, tomllib.TOMLDecodeError):
            return None
        if meta.get("verifier_image") == "task" and (env_dir / "Dockerfile").exists():
            return env_dir
        return None

    @property
    def _build_context(self) -> Path:
        return self._task_image_context(self.environment_dir) or self.environment_dir

    @property
    def _dockerfile(self) -> Path:
        return self._build_context / "Dockerfile"

    @override
    def _validate_definition(self):
        if self._task_image_context(self.environment_dir) is not None:
            return
        require_agent_environment_definition(
            self.environment_dir, docker_image=self.task_env_config.docker_image
        )

    @property
    def _task_name(self) -> str:
        # Both the agent env (environment/) and the verifier env (tests/) sit in the task dir.
        return self.environment_dir.resolve().parent.name

    def _service_ports(self) -> list[int]:
        """Loopback ports the task's services use (only for tasks with a healthcheck)."""
        if self.task_env_config.healthcheck is None:
            return []
        ports: set[int] = set()
        if self._dockerfile.exists():
            for ins in _parse_dockerfile(self._dockerfile.read_text()):
                if ins.op == "EXPOSE":
                    ports |= {int(p.split("/")[0]) for p in ins.args.split()
                              if p.split("/")[0].isdigit()}
        for srv in self.task_env_config.mcp_servers:
            if (p := _url_port(srv.url)) is not None:
                ports.add(p)
        tools = self._build_context / "tools"
        try:
            for srv in json.loads((tools / "mcp.json").read_text()).get("mcpServers", {}).values():
                if (p := _url_port(srv.get("url"))) is not None:
                    ports.add(p)
        except (OSError, ValueError, AttributeError):
            pass
        try:
            for app in json.loads((tools / "webapps.json").read_text()).get("web_apps", []):
                ports.add(int(app["port"]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        extra = os.environ.get("HF_JOBS_SERVICE_PORTS", "")
        for part in extra.split(","):
            if "-" in part:
                lo, hi = part.split("-")
                ports |= set(range(int(lo), int(hi) + 1))
            elif part.strip():
                ports.add(int(part))
        return sorted(ports)

    def _flavor(self) -> str:
        per_task = dict(part.strip().split("=", 1) for part in
                        os.environ.get("HF_JOBS_TASK_FLAVORS", "").split(",") if "=" in part)
        if flavor := per_task.get(self._task_name):
            return flavor.strip()
        cpus = self._effective_cpus or 1
        mem_gb = (self._effective_memory_mb or 1024) / 1024
        if self._effective_gpus > 0:
            if forced := os.environ.get("HF_JOBS_GPU_FLAVOR"):
                return forced
            name = gpu_flavor(self._effective_gpus, self.task_env_config.gpu_types, cpus, mem_gb)
            if name is None:
                raise ValueError(f"No HF Jobs GPU flavor has {self._effective_gpus}x "
                                 f"{self.task_env_config.gpu_types or 'GPU'}, {cpus} vCPU, {mem_gb:.0f} GB")
            return name
        if forced := os.environ.get("HF_JOBS_FLAVOR"):
            return forced
        for name, vcpu, ram in _CPU_FLAVORS:
            if vcpu >= cpus and ram >= mem_gb:
                return name
        raise ValueError(f"No HF Jobs CPU flavor has {cpus} vCPU and {mem_gb:.0f} GB")

    # ------------------------------------------------------------- lifecycle

    @override
    async def start(self, force_build: bool):
        task_image = self.task_env_config.docker_image
        use_task_image = bool(task_image) and (not force_build or not self._dockerfile.exists())
        replay_image: str | None = None
        direct_cfg: dict | None = None  # set when the sandbox starts from a private image itself
        if use_task_image:
            # Like Harbor's docker environment: run the task's prebuilt image, no build.
            instrs = [_Instr("FROM", task_image)]
            froms = instrs
            image = task_image
        else:
            instrs = _parse_dockerfile(self._dockerfile.read_text())
            froms = [i for i in instrs if i.op == "FROM"]
        if use_task_image:
            pass
        elif not replayable(instrs):
            template = os.environ.get("HF_JOBS_IMAGE_TEMPLATE")
            if not template or not froms:
                raise DockerfileReplayError(
                    "Only single-stage Dockerfiles without heredocs are supported (or set "
                    "HF_JOBS_IMAGE_TEMPLATE to run from a prebuilt image)"
                )
            # {env}: the Dockerfile's directory, environment/ (agent) or tests/ (separate verifier);
            # {kind}: the same as task | verifier.
            env_name = self.environment_dir.resolve().name
            kind = "task" if env_name == "environment" else "verifier"
            self._prebuilt = (template.replace("{task}", self._task_name)
                              .replace("{env}", env_name).replace("{kind}", kind))
            image = self._prebuilt
            if registry.is_private_hf_image(image):
                if _private_pull():
                    direct_cfg = await asyncio.to_thread(registry.image_config, image)
                else:
                    # Without private pulls: start from the public base and apply the
                    # build layers inside the sandbox (see harbor_hf/registry.py).
                    image = _final_base_image(instrs)
        else:
            pre_from_args: dict[str, str] = {}
            for ins in instrs:
                if ins.op == "FROM":
                    break
                pre_from_args.update(_parse_kv(ins.args))
            image = _substitute(froms[0].args.split()[0], pre_from_args)
            tmpl = os.environ.get("HF_JOBS_REPLAY_IMAGE_TEMPLATE", "")
            if tmpl and tmpl != "off":
                kind = "task" if self._build_context.resolve().name == "environment" else "verifier"
                replay_image = tmpl.replace("{task}", self._task_name).replace("{kind}", kind)
                if _private_pull() and registry.is_private_hf_image(replay_image):
                    try:
                        direct_cfg = await asyncio.to_thread(registry.image_config, replay_image)
                        image, replay_image = replay_image, None
                    except urllib.error.HTTPError as e:
                        if e.code not in (401, 403, 404):
                            raise
                        self.logger.warning(f"No prebuilt image {replay_image} (HTTP {e.code}): replaying the Dockerfile")
                        replay_image = None
        if direct_cfg is None and not use_task_image and not (
                self._prebuilt and not registry.is_private_hf_image(self._prebuilt)):
            image = _map_base_image(image)

        flavor = self._flavor()
        namespace = os.environ.get("HF_JOBS_NAMESPACE")
        start_timeout = float(os.environ.get("HF_JOBS_START_TIMEOUT",
                                             1800 if (self._prebuilt or use_task_image or direct_cfg) else 600))
        mirror_tpl = os.environ.get("HF_JOBS_TASK_IMAGE_TEMPLATE", "").strip()
        if use_task_image and mirror_tpl:
            mirror = _mirror_image(mirror_tpl, task_image, self._task_name)
            try:
                # One attempt: a mirror that can't be pulled (missing tag, private repo) should
                # not cost the retry backoff before falling back to the task's own image.
                self._sandbox = await self._create_sandbox(mirror, flavor, namespace, start_timeout,
                                                           attempts=1)
                image = mirror
            except Exception as e:
                self.logger.warning(f"Mirror image {mirror} failed to start ({str(e)[-300:]}); "
                                    f"falling back to {task_image}")
        prefix_tpl = os.environ.get("HF_JOBS_PREFIX_IMAGE_TEMPLATE", "").strip()
        replay_from = None  # index into instrs where the replay starts (None: after the FROM)
        # Not with a replay image (HF_JOBS_REPLAY_IMAGE_TEMPLATE): its layers are applied on the
        # Dockerfile's base image, so the sandbox must start from that base, not from a prefix.
        if not use_task_image and not self._prebuilt and prefix_tpl and not replay_image:
            sp = split_prefix(instrs)
            if sp:
                pimg = prefix_image(prefix_tpl, self._task_name, sp[0])
                try:
                    self._sandbox = await self._create_sandbox(pimg, flavor, namespace, start_timeout,
                                                               attempts=1)
                    image, replay_from = pimg, len(sp[0])
                except Exception as e:
                    self.logger.warning(f"Prefix image {pimg} failed to start ({str(e)[-300:]}); "
                                        f"replaying the whole Dockerfile on {image}")
        if self._sandbox is None:
            self._sandbox = await self._create_sandbox(image, flavor, namespace, start_timeout)

        await self._load_image_env()
        # The sandbox's exec server runs from /tmp/.sbx-server, a file a docker container
        # doesn't have; graders that check for stray binaries (risk-scorer-replay) flag it.
        # The running server doesn't need the file, so remove it.
        await self._raw_exec("rm -f /tmp/.sbx-server 2>/dev/null || true", timeout_sec=60)
        uid = await self._raw_exec("id -u")
        self._sandbox_is_root = (uid.stdout or "").strip() == "0"
        if replay_image and not await self._apply_prebuilt(replay_image, image, missing_ok=True):
            replay_image = None
        if direct_cfg is not None:
            # Started from the private image itself: only its exec defaults are left to set.
            self._state.env.update(direct_cfg["env"])
            self._state.workdir = direct_cfg["workdir"]
            self._state.user = direct_cfg["user"]
            self.logger.info(f"Private image {image} pulled directly (HF_JOBS_PRIVATE_PULL=1)")
        elif self._prebuilt and registry.is_private_hf_image(self._prebuilt):
            await self._apply_prebuilt(self._prebuilt, image)
        elif use_task_image:
            # The image's own WORKDIR/USER/ENV: the sandbox server runs with them.
            res = await self._raw_exec("pwd; id -un", timeout_sec=60)
            lines = (res.stdout or "").split()
            if res.return_code == 0 and len(lines) >= 2:
                self._state.workdir, self._state.user = lines[0], lines[1]
            self.logger.info(f"Task image {image}: workdir={self._state.workdir} "
                             f"user={self._state.user} (Dockerfile not replayed)")
        elif self._prebuilt:
            # The image is the built Dockerfile; only exec defaults are not in our hands.
            for ins in _final_stage_chain(instrs):
                if ins.op == "WORKDIR":
                    self._state.workdir = str(PurePosixPath(self._state.workdir) / ins.args)
                elif ins.op == "USER":
                    self._state.user = ins.args.split(":")[0]
            self.logger.info(f"Prebuilt image {image}: Dockerfile not replayed")
        elif replay_image:
            pass  # build layers applied above; the image config gives Env/WorkingDir/User
        else:
            if replay_from is not None:
                # The image already holds the prefix: apply its state (ENV/ARG/WORKDIR/USER) only.
                await self._replay(instrs[instrs.index(froms[0]) + 1 : replay_from], state_only=True)
                self.logger.info(f"Prefix image {image}: skipped "
                                 f"{sum(i.op == 'RUN' for i in instrs[:replay_from])} RUN step(s)")
                await self._replay(instrs[replay_from:])
            else:
                await self._replay(instrs[instrs.index(froms[0]) + 1 :])
        if self._task_image_context(self.environment_dir) is not None:
            # Grader image = task image + tests/ (COPY . /tests).
            await self.upload_dir(self.environment_dir, "/tests")
            self.logger.info("Task-image grader: task image ready, tests/ copied to /tests")
        start_exec = os.environ.get("HF_JOBS_START_EXEC", "").strip()
        if start_exec and self.environment_dir.resolve().name == "environment":
            # A benchmark's own setup in the agent's environment, before the agent starts (DeepSWE:
            # drop git history past the task's base commit). Not in a separate verifier environment.
            res = await self.exec(start_exec, timeout_sec=int(os.environ.get("HF_JOBS_START_EXEC_TIMEOUT", "900")))
            out = ((res.stdout or "") + (res.stderr or "")).strip()
            if res.return_code != 0:
                raise RuntimeError(f"HF_JOBS_START_EXEC failed ({res.return_code}): {out[-2000:]}")
            self.logger.info(f"HF_JOBS_START_EXEC: {out[-800:]}")
        await self._preinstall_agent()
        await self._start_model_relay()
        await self._setup_network_control()
        await self.ensure_dirs(self._mount_targets(writable_only=True))
        await self._upload_environment_dir_after_start()

    async def _apply_prebuilt(self, prebuilt: str, base: str, missing_ok: bool = False) -> bool:
        """Apply a private cr.hf.co image's build layers on the running base (registry.py).

        With ``missing_ok``, a prebuilt image that doesn't exist returns False (the caller
        replays the Dockerfile instead).
        """
        # Plan (incl. the short-lived pull token) only now: sandbox start can queue.
        # Retries get a fresh token (e.g. after a 401) and restart the stream: under load
        # (dozens of sandboxes pulling multi-GB layers) a CDN stream sometimes breaks off.
        attempts = 4
        for attempt in range(1, attempts + 1):
            try:
                layer_plan = await asyncio.to_thread(registry.plan, prebuilt, base)
            except urllib.error.HTTPError as e:
                if missing_ok and e.code in (401, 403, 404):
                    self.logger.warning(f"No prebuilt image {prebuilt} (HTTP {e.code}): replaying the Dockerfile")
                    return False
                raise
            try:
                log = await asyncio.to_thread(
                    registry.materialize, self._sandbox, layer_plan,
                    self.task_env_config.build_timeout_sec)
                break
            except RuntimeError as e:
                if attempt == attempts:
                    raise
                self.logger.warning(f"Layer apply attempt {attempt} failed, retrying: {str(e)[-300:]}")
                await asyncio.sleep(15 * attempt)
        self._state.env.update(layer_plan["env"])
        self._state.workdir = layer_plan["workdir"]
        self._state.user = layer_plan["user"]
        self.logger.info(f"Prebuilt image {prebuilt} applied on {base}: {log.strip()}")
        return True

    async def _create_sandbox(self, image: str, flavor: str, namespace: str | None,
                              start_timeout: float, attempts: int | None = None) -> Sandbox:
        """Sandbox.create with staggered starts and retries (Docker Hub pulls can 429)."""
        attempts = attempts or int(os.environ.get("HF_JOBS_START_ATTEMPTS", "4"))
        labels = {
            # Without an explicit name the Jobs API derives one from the image, and a
            # digest-pinned reference exceeds its 100-character limit (HTTP 400).
            "name": f"harbor-{self._task_name}"[:63],
            "harbor-session": self.session_id[:63],
            "harbor-env": self.environment_name[:63],
        }
        # Jobs labels allow only [A-Za-z0-9_-]: task names like install-windows-3.11 would be refused.
        labels = {k: re.sub(r"[^A-Za-z0-9_-]", "_", v) for k, v in labels.items()}
        for attempt in range(1, attempts + 1):
            self.logger.info(f"Creating HF sandbox image={image} flavor={flavor} ns={namespace} "
                             f"(attempt {attempt}/{attempts})")
            try:
                async with _start_slots():
                    await asyncio.sleep(random.uniform(0, 3))
                    sbx = await asyncio.to_thread(
                        _ExecSandbox.create, image=image, flavor=flavor, namespace=namespace,
                        idle_timeout=os.environ.get("HF_JOBS_IDLE_TIMEOUT", "8h"),
                        labels=labels, start_timeout=start_timeout)
                self.logger.info(f"HF sandbox ready: {sbx.id}")
                return sbx
            except Exception as e:
                if attempt == attempts:
                    raise
                wait = 60 * attempt + random.uniform(0, 30)
                self.logger.warning(f"Sandbox start failed ({str(e)[-400:]}); retrying in {wait:.0f}s")
                await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    @override
    async def stop(self, delete: bool):
        if self._sandbox is None:
            return
        try:
            await asyncio.to_thread(self._sandbox.kill)
        except Exception as e:  # never mask the trial's own outcome
            self.logger.error(f"Error killing HF sandbox {self._sandbox.id}: {e}")
        finally:
            self._sandbox = None

    # -------------------------------------------------------- Dockerfile replay

    async def _build_run(self, command: str, user: str | None = None) -> None:
        # Sandboxes can't chown to arbitrary uids (Docker builds can), so `tar -x` as
        # root fails on archives with foreign owners; extract as the current user.
        build_env = {"TAR_OPTIONS": "--no-same-owner"} | self._state.env | self._state.args
        # No per-step limit: Harbor bounds the whole start by build_timeout_sec times
        # environment_build_timeout_multiplier and cancels it (which kills the step). Capping
        # each RUN at the unscaled build_timeout_sec ignored the multiplier (hbv-calibration-1's
        # one R install step takes longer than its 1000 s).
        # A step that failed on a download (package mirror mid-sync, 404 from a stale index, DNS
        # or connection error) is retried with a backoff: apt has no retries by default, and
        # one flaky mirror otherwise fails the whole trial. Other failures are final, since
        # rerunning an arbitrary step is not always safe.
        attempts = max(int(os.environ.get("HF_JOBS_RUN_ATTEMPTS", "3")), 1)
        for attempt in range(1, attempts + 1):
            res = await self._raw_exec(
                command, cwd=self._state.workdir, env=build_env,
                user=user or self._state.user, timeout_sec=None,
            )
            out = f"{res.stdout or ''}\n{res.stderr or ''}"
            if res.return_code == 0 or attempt == attempts or not _TRANSIENT_FETCH.search(out):
                break
            wait = 60 * 3 ** (attempt - 1) + random.uniform(0, 30)
            self.logger.warning(f"RUN failed on a download (attempt {attempt}/{attempts}), "
                                f"retrying in {wait:.0f}s: {out.strip()[-300:]}")
            await asyncio.sleep(wait)
        if res.return_code != 0:
            raise DockerfileReplayError(
                f"RUN failed ({res.return_code}): {command}\n{(res.stdout or '')[-2000:]}"
                f"\n{(res.stderr or '')[-2000:]}"
            )

    async def _load_image_env(self) -> None:
        res = await self._raw_exec("cat /proc/self/environ | tr '\\000' '\\n'", user="root")
        if res.return_code != 0:
            raise DockerfileReplayError(f"Could not read the image environment: {res.stderr}")
        for line in (res.stdout or "").splitlines():
            k, sep, v = line.partition("=")
            if sep and re.fullmatch(r"\w+", k):
                self._state.image_env[k] = v

    async def _replay(self, instrs: list[_Instr], state_only: bool = False) -> None:
        st = self._state
        for ins in instrs:
            if state_only and ins.op == "RUN":
                continue
            scope = st.image_env | st.args | st.env
            if ins.op in ("ENV", "ARG"):
                kv = {k: _substitute(v, scope) for k, v in _parse_kv(ins.args).items()}
                (st.env if ins.op == "ENV" else st.args).update(kv)
            elif ins.op == "WORKDIR":
                wd = str(PurePosixPath(st.workdir) / _substitute(ins.args, scope))
                # Create it from "/" before switching: the new dir is not a valid cwd yet.
                res = await self._raw_exec(f"mkdir -p {shlex.quote(wd)}", cwd="/", user="root")
                if res.return_code != 0:
                    raise DockerfileReplayError(f"WORKDIR {wd} failed: {res.stderr}")
                st.workdir = wd
            elif ins.op == "USER":
                st.user = _substitute(ins.args, scope).split(":")[0]
                if st.user in ("root", "0") and not self._sandbox_is_root:
                    raise DockerfileReplayError(
                        "USER root, but the image runs as a non-root user and HF sandboxes "
                        "cannot switch to root"
                    )
            elif ins.op == "RUN":
                body = ins.args
                exec_form = _json_array(body)
                if exec_form is not None:  # else shell form, e.g. RUN [ "$(uname -m)" = x86_64 ]
                    body = shlex.join(exec_form)
                if body.startswith("--"):
                    raise DockerfileReplayError(f"RUN flags not supported: {body[:60]}")
                body = _substitute(body, st.args) if st.args else body
                if st.shell:
                    body = shlex.join([*st.shell, body])
                await self._build_run(body)
            elif ins.op == "SHELL":
                st.shell = json.loads(ins.args)
            elif ins.op in ("COPY", "ADD"):
                await self._replay_copy(ins)
            elif ins.op in ("LABEL", "EXPOSE", "CMD", "ENTRYPOINT", "HEALTHCHECK",
                            "STOPSIGNAL", "VOLUME", "MAINTAINER"):
                continue  # no effect on a sandbox driven through exec
            else:
                raise DockerfileReplayError(f"Unsupported Dockerfile instruction {ins.op}")
        self.logger.info("Dockerfile replay finished")

    async def _replay_copy(self, ins: _Instr) -> None:
        tokens = _json_array(ins.args) or shlex.split(ins.args)
        chown = chmod = None
        from_image = None
        while tokens and tokens[0].startswith("--"):
            flag = tokens.pop(0)
            if flag.startswith("--chown="):
                chown = flag.split("=", 1)[1]
            elif flag.startswith("--from=") and ins.op == "COPY":
                from_image = _substitute(flag.split("=", 1)[1], self._state.args)
                if not is_image_ref(from_image):
                    raise DockerfileReplayError(f"COPY --from a build stage: {from_image}")
            elif flag.startswith("--chmod="):
                chmod = flag.split("=", 1)[1]
            elif flag == "--link":
                continue
            else:
                raise DockerfileReplayError(f"{ins.op} flag not supported: {flag}")
        st = self._state
        *srcs, dest = [_substitute(t, st.image_env | st.args | st.env) for t in tokens]
        dest_is_dir = dest.endswith("/") or dest in (".", "..") or dest.endswith(("/.", "/.."))
        if not PurePosixPath(dest).is_absolute():
            dest = str(PurePosixPath(self._state.workdir) / dest)
        if dest_is_dir and not dest.endswith("/"):
            dest += "/"  # PurePosixPath drops a trailing "." ("COPY build.sbt ." -> /app/)
        context = self._build_context.resolve()
        if not from_image and any(c in s for s in srcs for c in "*?["):
            expanded = []
            for src in srcs:
                matches = sorted(glob.glob(src, root_dir=context)) if any(c in src for c in "*?[") else [src]
                if not matches:
                    raise DockerfileReplayError(f"{ins.op} pattern matched nothing: {src}")
                expanded += matches
            srcs = expanded
            dest = dest if dest.endswith("/") else dest + "/"  # Docker: a pattern copies into dest/
        multi = len(srcs) > 1 or dest.endswith("/")
        if from_image:
            self.logger.info(f"COPY --from={from_image}: fetching {srcs} from the registry")
            context = await asyncio.to_thread(fetch_image_paths, from_image, srcs)
            srcs = [s.lstrip("/") for s in srcs]
        for src in srcs:
            if "://" in src:
                raise DockerfileReplayError(f"Remote {ins.op} not supported: {src}")
            local = (context / src).resolve()
            if not local.is_relative_to(context):
                raise DockerfileReplayError(f"{ins.op} source outside context: {src}")
            if local.is_dir():
                target = dest
                await self.upload_dir(local, target)
            else:
                target = str(PurePosixPath(dest) / local.name) if multi else dest
                await self._build_run(f"mkdir -p {shlex.quote(str(PurePosixPath(target).parent))}", "root")
                await self.upload_file(local, target)
                # The file API doesn't keep permissions; COPY does (e.g. executables).
                mode = chmod or oct(local.stat().st_mode & 0o7777)[2:]
                await self._build_run(f"chmod {shlex.quote(mode)} {shlex.quote(target)}", "root")
            if chmod and local.is_dir():
                await self._build_run(f"chmod -R {shlex.quote(chmod)} {shlex.quote(target)}", "root")
            if chown:
                await self._build_run(f"chown -R {shlex.quote(chown)} {shlex.quote(target)}")

    # ---------------------------------------------------------------- network

    async def _preinstall_agent(self) -> None:
        """HF_JOBS_AGENT_PREINSTALL=<agent>@<version> (e.g. codex@0.162.1), agent env only."""
        if not self._preinstall:
            return
        agent, _, version = self._preinstall.partition("@")
        script = _PREINSTALL[agent].replace("{version}", version)
        res = await self._raw_exec(script, cwd="/", env=self._state.env or None, user="root",
                                   timeout_sec=1200)
        if res.return_code != 0:
            raise RuntimeError(f"Preinstalling {self._preinstall} failed: "
                               f"{(res.stdout or '')[-1500:]}{(res.stderr or '')[-1500:]}")
        self.logger.info(f"Preinstalled {self._preinstall}: {(res.stdout or '').strip()[-200:]}")

    async def _start_model_relay(self) -> None:
        if not self._relay:
            return
        host, model, bill = (self._relay + ["", ""])[:3]
        from huggingface_hub import get_token

        sbx = self._require()
        passback = ("HF_RELAY_REASONING_PASSBACK=0 "
                    if os.environ.get("HF_RELAY_REASONING_PASSBACK") == "0" else "")
        if os.environ.get("HF_RELAY_TEXT_ONLY") == "1":
            passback += "HF_RELAY_TEXT_ONLY=1 "
        await asyncio.to_thread(sbx.files.write, _RELAY_PATH, _RELAY_SCRIPT)
        await asyncio.to_thread(sbx.files.write, _RELAY_TOKEN_PATH, get_token() or "")
        # The relay is stdlib-only; images without python3 use the preinstalled agent's Python, for
        # the relay and for the readiness check alike.
        find_py = _FIND_PY
        await asyncio.to_thread(
            sbx.run,
            f"chmod 600 {_RELAY_TOKEN_PATH}; {find_py}"
            f"{passback}exec $PY {_RELAY_PATH} {_RELAY_PORT} "
            f"{shlex.quote(host)} {shlex.quote(model)} {shlex.quote(bill)} {_RELAY_TOKEN_PATH} >/tmp/.hf-jobs-relay.log 2>&1",
            shell=True, cwd="/", background=True,
        )
        wait = await self._raw_exec(
            f"{find_py}for i in $(seq 1 300); do [ ! -e {_RELAY_TOKEN_PATH} ] && $PY -c \"import socket;"
            f"socket.create_connection(('127.0.0.1',{_RELAY_PORT}),timeout=1)\" 2>/dev/null && exit 0; "
            "sleep 0.2; done; echo \"python3=$(command -v python3) mswea=$(ls /opt/hf-mswea/tools/mini-swe-agent/bin/python3 2>&1)\"; "
            "ls -la /tmp/.hf-jobs-relay.log 2>&1; tail -5 /tmp/.hf-jobs-relay.log 2>/dev/null; exit 1", cwd="/", user="root", timeout_sec=90)
        if wait.return_code != 0:
            raise RuntimeError(f"Model relay did not start: {(wait.stdout or '').strip()[-400:]}")
        self._allowed_ports = sorted(set(self._allowed_ports) | {_RELAY_PORT})
        self._needs_confinement = True  # the relay is pointless without it
        self.logger.info(f"Model relay on 127.0.0.1:{_RELAY_PORT} -> {host} (model {model})")

    async def _setup_network_control(self) -> None:
        if not self._needs_confinement:
            return
        # Agent setup runs in a public phase but its tmux shell must be confined,
        # so install tmux now, while the build still has network.
        await self._raw_exec(
            "command -v tmux >/dev/null 2>&1 || "
            "(command -v apt-get >/dev/null && apt-get update -qq && "
            "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends tmux "
            "&& rm -rf /var/lib/apt/lists/*) || "
            "(command -v apk >/dev/null && apk add -q tmux)",
            user="root", timeout_sec=900,
        )
        sbx = self._require()
        await asyncio.to_thread(sbx.files.write, _CONFINE_PATH, _CONFINE_SCRIPT)
        await asyncio.to_thread(sbx.files.write, _CONFINE_PL_PATH, _CONFINE_PL_SCRIPT)
        await asyncio.to_thread(sbx.files.write, _CONFINE_SH_PATH, _CONFINE_SH_SCRIPT)
        if self._net_mode == "allowlist":
            await self._start_allowlist_proxy()
        if self._net_mode == "filtered":
            await self._start_filter_proxy()
        if service_ports := self._service_ports():
            # Landlock filters ports, not addresses: never open the web's own ports.
            if bad := {80, 443} & set(service_ports):
                raise ValueError(f"Service ports {sorted(bad)} would allow web access to any host")
            self._allowed_ports = sorted(set(self._allowed_ports) | set(service_ports))
            self.logger.info(f"Service task: loopback TCP ports allowed: {self._allowed_ports}")
        if (await self._raw_exec("command -v Rscript >/dev/null 2>&1", user="root",
                                 timeout_sec=60)).return_code == 0:
            # R's parallel::makePSOCKcluster workers connect back to the master over loopback
            # on a random port in 11000-11999. Docker's network=none keeps loopback; Landlock
            # cannot tell loopback from other hosts, so open just that range.
            self._allowed_ports = sorted(set(self._allowed_ports) | set(range(11000, 12000)))
            self.logger.info("R found: TCP ports 11000-11999 allowed for PSOCK clusters")
        self._confined = True
        check = await self._raw_exec(_NET_CHECK, user="root", timeout_sec=60)
        if check.return_code == 0 or "Permission denied" not in (check.stderr or ""):
            self._confined = False
            msg = (
                "Landlock network confinement is not working in this HF sandbox, so "
                f"network_mode='{self._net_mode}' cannot be enforced "
                f"({(check.stderr or '')[-300:]})"
            )
            if os.environ.get("HF_JOBS_ALLOW_UNENFORCED_NETWORK") == "1":
                self.logger.warning(msg + " (continuing: HF_JOBS_ALLOW_UNENFORCED_NETWORK=1)")
                return
            raise RuntimeError(msg + ". Set HF_JOBS_ALLOW_UNENFORCED_NETWORK=1 to run anyway.")
        if self._net_mode == "allowlist":
            for host in self._allowed_hosts:
                res = await self._raw_exec(_proxy_check(host, True), user="root", timeout_sec=60)
                if res.return_code != 0:
                    raise RuntimeError(f"Allowed host {host} not reachable through the proxy: "
                                       f"{(res.stderr or '')[-300:]}")
            res = await self._raw_exec(_proxy_check("pypi.org", False), user="root", timeout_sec=60)
            if res.return_code != 0:
                raise RuntimeError("Allowlist proxy forwarded a host that is not allowed")
            self.logger.info(
                f"Landlock confinement active: TCP only to ports {self._allowed_ports}; "
                f"HTTPS via proxy to {self._allowed_hosts}"
            )
        elif self._net_mode == "filtered":
            await self._check_filter()
        else:
            self.logger.info(("[network = false -> no-network] " if self._network_false else "")
                             + "Landlock confinement active: outbound TCP denied"
                             + (f" except to ports {self._allowed_ports}" if self._allowed_ports else ""))

    async def _start_filter_proxy(self) -> None:
        sbx = self._require()
        mitm = sorted(h for h in self._deny_rules if h != "*")
        ca, leaf, key = await asyncio.to_thread(_mitm_certs, mitm or ["filter.invalid"])
        cfg = {"deny_hosts": sorted(self._deny_hosts), "rules": self._deny_rules,
               "cert": f"{_FILTER_DIR}/leaf.pem", "key": f"{_FILTER_DIR}/leaf.key",
               "log": f"{_FILTER_DIR}/denied.log"}
        await self._raw_exec(f"mkdir -p {_FILTER_DIR} && touch {_FILTER_DIR}/denied.log",
                             cwd="/", user="root")
        for name, data in [("proxy.py", _FILTER_SCRIPT.encode()), ("check.py", _FILTER_CHECK.encode()),
                           ("config.json", json.dumps(cfg).encode()), ("ca.pem", ca),
                           ("leaf.pem", leaf), ("leaf.key", key)]:
            await asyncio.to_thread(sbx.files.write, f"{_FILTER_DIR}/{name}", data)
        # Trust the CA everywhere clients look: the system store (+ update-ca-certificates),
        # a combined bundle for SSL_CERT_FILE & co, and every bundled certifi cacert.pem.
        bundle = f"{_FILTER_DIR}/bundle.pem"
        res = await self._raw_exec(
            f"set -e; d={_FILTER_DIR}; sys=''; for f in /etc/ssl/certs/ca-certificates.crt "
            "/etc/pki/tls/certs/ca-bundle.crt /etc/ssl/cert.pem; do [ -s $f ] && { sys=$f; break; }; done; "
            f"{{ [ -n \"$sys\" ] && cat $sys; cat $d/ca.pem; }} > {bundle}; "
            "if [ -d /usr/local/share/ca-certificates ] && command -v update-ca-certificates >/dev/null; then "
            "cp $d/ca.pem /usr/local/share/ca-certificates/hf-jobs-filter.crt && update-ca-certificates >/dev/null 2>&1 || true; "
            "elif [ -n \"$sys\" ]; then cat $d/ca.pem >> $sys; fi; "
            "for f in $(find / -xdev -name cacert.pem -path '*certifi*' 2>/dev/null); do cat $d/ca.pem >> $f; done; "
            "echo bundle-ok",
            cwd="/", user="root", timeout_sec=300)
        if "bundle-ok" not in (res.stdout or ""):
            raise RuntimeError(f"Filter CA install failed: {(res.stderr or '')[-300:]}")
        # Started before confinement, so the proxy itself can reach the web.
        await asyncio.to_thread(
            sbx.run, f"{_FIND_PY}exec $PY {_FILTER_DIR}/proxy.py {_FILTER_PORT} {_FILTER_DIR}/config.json",
            shell=True, cwd="/", background=True,
        )
        wait = await self._raw_exec(
            f"{_FIND_PY}for i in $(seq 1 50); do $PY -c \"import socket;socket.create_connection("
            f"('127.0.0.1',{_FILTER_PORT}),timeout=1)\" 2>/dev/null && exit 0; sleep 0.2; done; exit 1",
            cwd="/", user="root", timeout_sec=30,
        )
        if wait.return_code != 0:
            raise RuntimeError("Filter proxy did not start")
        loopback = os.environ.get("HF_JOBS_LOOPBACK_PORTS", "8765")
        self._allowed_ports = sorted(set(self._allowed_ports) | {
            _FILTER_PORT, *(int(p) for p in loopback.split(",") if p)})
        proxy = f"http://127.0.0.1:{_FILTER_PORT}"
        self._state.env.update({
            "HTTPS_PROXY": proxy, "https_proxy": proxy, "HTTP_PROXY": proxy, "http_proxy": proxy,
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
            "SSL_CERT_FILE": bundle, "REQUESTS_CA_BUNDLE": bundle, "CURL_CA_BUNDLE": bundle,
            "GIT_SSL_CAINFO": bundle, "PIP_CERT": bundle, "NODE_EXTRA_CA_CERTS": f"{_FILTER_DIR}/ca.pem",
        })

    async def _check_filter(self) -> None:
        """Denied URLs must get 403, others must still work (when the web is reachable)."""
        probes = {}
        glob = self._deny_rules.get("*", [])
        for host, subs in sorted(self._deny_rules.items()):
            if host == "*":
                continue
            h = host.lstrip(".")
            probes[f"https://{h}/{subs[0].strip('/')}"] = "deny"
            if glob and not host.startswith("."):
                probes[f"https://{h}/x/{glob[-1].strip('/')}"] = "deny"
            if not host.startswith("."):  # a bare parent domain may serve nothing
                probes[f"https://{h}/"] = "allow"
        for host in sorted(self._deny_hosts):
            probes[f"https://{host.lstrip('.')}/"] = "deny"
        probes["https://pypi.org/simple/pip/"] = "allow"
        env = {k: v for k, v in self._state.env.items()
               if k.lower().endswith("_proxy") or k == "SSL_CERT_FILE"}
        res = await self._raw_exec(
            f"{_FIND_PY}$PY {_FILTER_DIR}/check.py " + " ".join(shlex.quote(u) for u in probes),
            cwd="/", env=env, user="root", timeout_sec=180)
        # Drop the check.py script and the probes' log lines: the log is readable from the agent's
        # shell, and the probes spelled out the whole deny list (an agent used it as a map).
        await self._raw_exec(f"rm -f {_FILTER_DIR}/check.py; : > {_FILTER_DIR}/denied.log",
                             cwd="/", user="root", timeout_sec=30)
        try:
            got = ast.literal_eval((res.stdout or "").strip().splitlines()[-1])
        except Exception:
            raise RuntimeError(f"Filter check failed: {(res.stdout or '')[-300:]} {(res.stderr or '')[-300:]}")
        leaks = [u for u, want in probes.items() if want == "deny" and got.get(u) != "filtered"]
        if leaks:
            raise RuntimeError(f"URL filter let denied URLs through: { {u: got.get(u) for u in leaks} }")
        broken = {u: got.get(u) for u, want in probes.items()
                  if want == "allow" and not (isinstance(got.get(u), int) and got[u] < 500)}
        if broken:
            # The web itself may be flaky; a denied-but-working filter is still safe.
            self.logger.warning(f"URL filter: allowed probes not OK: {broken}")
        self.logger.info(
            f"Landlock confinement active: TCP only to ports {self._allowed_ports}; web via URL filter "
            f"(denied hosts {sorted(self._deny_hosts)}, rules for {sorted(self._deny_rules)}); probes {got}"
        )

    async def _start_allowlist_proxy(self) -> None:
        if not self._allowed_hosts:
            raise ValueError("network_mode='allowlist' without allowed hosts")
        bad = [h for h in self._allowed_hosts if "*" in h or h.replace(".", "").isdigit()]
        if bad:
            raise ValueError(f"Only exact hostnames are supported in allowlists, not {bad}")
        sbx = self._require()
        await asyncio.to_thread(sbx.files.write, _PROXY_PATH, _PROXY_SCRIPT)
        hosts = ",".join(self._allowed_hosts)
        # Started before confinement, so the proxy itself can reach the allowed hosts.
        await asyncio.to_thread(
            sbx.run, f"{_FIND_PY}exec $PY {_PROXY_PATH} {_PROXY_PORT} {shlex.quote(hosts)}",
            shell=True, cwd="/", background=True,
        )
        wait = await self._raw_exec(
            f"{_FIND_PY}for i in $(seq 1 50); do $PY -c \"import socket;socket.create_connection("
            f"('127.0.0.1',{_PROXY_PORT}),timeout=1)\" 2>/dev/null && exit 0; sleep 0.2; done; exit 1",
            cwd="/", user="root", timeout_sec=30,
        )
        if wait.return_code != 0:
            raise RuntimeError("Allowlist proxy did not start")
        loopback = os.environ.get("HF_JOBS_LOOPBACK_PORTS", "8765")
        self._allowed_ports = sorted(set(self._allowed_ports) | {
            _PROXY_PORT, *(int(p) for p in loopback.split(",") if p)})
        proxy = f"http://127.0.0.1:{_PROXY_PORT}"
        self._state.env.update({
            "HTTPS_PROXY": proxy, "https_proxy": proxy, "HTTP_PROXY": proxy, "http_proxy": proxy,
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
        })

    @override
    async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        if network_policy.network_mode == NetworkMode.ALLOWLIST:
            extra = set(network_policy.allowed_hosts) - set(self._allowed_hosts)
            if self._net_mode != "allowlist" or extra:
                raise ValueError(
                    f"Allowlist {sorted(network_policy.allowed_hosts)} was not set up at start "
                    f"(this environment is {self._net_mode}, hosts {self._allowed_hosts})"
                )
            return
        if self._confined and network_policy.network_mode == NetworkMode.PUBLIC:
            # Landlock cannot be lifted from running processes; staying stricter
            # than requested is safe for the phases that follow (collection).
            self.logger.info("Public phase requested; environment stays confined")

    # ------------------------------------------------------------------- exec

    def _require(self) -> Sandbox:
        if self._sandbox is None:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        return self._sandbox

    async def _raw_exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | int | None = None,
        timeout_sec: float | None = None,
    ) -> ExecResult:
        sbx = self._require()
        if user is not None and str(user) not in ("root", "0"):
            command = f"exec runuser -u {shlex.quote(str(user))} -- sh -c {shlex.quote(command)}"
        if self._confined:
            ports = ",".join(str(p) for p in self._allowed_ports)
            command = (f"exec sh {_CONFINE_SH_PATH} --ports={ports} "
                       f"sh -c {shlex.quote(command)}")
        if timeout_sec is None or timeout_sec > _STREAM_EXEC_MAX_SEC:
            return await self._detached_exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec)
        res = await asyncio.to_thread(
            sbx.run, command, shell=True, cwd=cwd, env=env or None,
            timeout=timeout_sec, check=False,
        )
        if res.exit_code is None:  # timed out or killed: no exit status from the sandbox
            note = f"\n[hf-jobs] command ended without an exit status (timeout={timeout_sec}s)"
            return ExecResult(stdout=res.stdout, stderr=(res.stderr or "") + note, return_code=124)
        return ExecResult(stdout=res.stdout, stderr=res.stderr, return_code=res.exit_code)

    async def _detached_exec(
        self, command: str, *, cwd: str | None, env: dict[str, str] | None,
        timeout_sec: float | None,
    ) -> ExecResult:
        """Run a possibly long command detached and poll for its exit code.

        One streaming exec request for an hours-long command (codex runs as a single
        `codex exec`) gets cut by the transport: RemoteProtocolError / truncated event
        lines killed 8 of 87 trials of the first codex run. Detached + short polls avoids
        holding a connection open. stdout/stderr go to files read back at the end.
        """
        sbx = self._require()
        base = f"/tmp/.hf-jobs-exec-{uuid.uuid4().hex}"
        wrapped = (f"( {command} ) >{base}.out 2>{base}.err </dev/null; "
                   f"echo $? >{base}.rc.tmp; mv {base}.rc.tmp {base}.rc")
        proc = await asyncio.to_thread(
            sbx.run, f"exec setsid sh -c {shlex.quote(wrapped)}", shell=True, cwd=cwd,
            env=env or None, background=True)
        loop = asyncio.get_running_loop()
        deadline = None if timeout_sec is None else loop.time() + timeout_sec

        async def kill_session() -> None:  # setsid: the pid leads the command's session
            try:
                await asyncio.to_thread(
                    sbx.run, f"kill -TERM -- -{proc.pid} 2>/dev/null; sleep 2; "
                    f"kill -KILL -- -{proc.pid} 2>/dev/null; true", shell=True, check=False,
                    timeout=60)
            except Exception:
                pass

        try:
            rc = await self._poll_rc(base, deadline, kill_session)
        except asyncio.CancelledError:  # e.g. Harbor's agent timeout: stop the command too
            await asyncio.shield(kill_session())
            raise
        out, err = await self._read_back(base)
        await asyncio.to_thread(sbx.run, f"rm -f {base}.out {base}.err {base}.rc", shell=True,
                                check=False, timeout=60)
        if rc is None:
            raise asyncio.TimeoutError(f"Command timed out after {timeout_sec}s")
        return ExecResult(stdout=out, stderr=err, return_code=rc)

    async def _poll_rc(self, base: str, deadline: float | None, on_timeout) -> int | None:
        sbx = self._require()
        loop = asyncio.get_running_loop()
        delay = 0.2
        failing_since: float | None = None
        while True:
            await asyncio.sleep(delay)
            delay = min(delay * 2, 5.0)
            try:
                res = await asyncio.to_thread(sbx.run, f"cat {base}.rc 2>/dev/null", shell=True,
                                              timeout=60, check=False)
                failing_since = None
            except Exception as e:  # a failed poll is not a failed command...
                self.logger.debug(f"exec poll failed: {e}")
                now = loop.time()
                failing_since = failing_since or now
                # ...but a sandbox that stays unreachable is dead (one ERRORed mid-trial and the
                # old loop polled it for 6 h, hanging the whole job). Give up after 10 min or at
                # the deadline, whichever comes first.
                if now - failing_since > _POLL_FAIL_MAX_SEC or (deadline is not None and now > deadline):
                    raise RuntimeError(f"HF sandbox unreachable while polling a command: {e}") from e
                continue
            if (res.stdout or "").strip():
                return int(res.stdout.strip())
            if deadline is not None and loop.time() > deadline:
                await on_timeout()
                return None

    async def _read_back(self, base: str) -> tuple[str, str]:
        sbx = self._require()
        texts = []
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ("out", "err"):
                local = Path(tmp) / ext
                try:
                    # Keep at most the last 32 MB (agents tee their full logs to files anyway).
                    await asyncio.to_thread(
                        sbx.run, f"tail -c 33554432 {base}.{ext} > {base}.{ext}.tail 2>/dev/null",
                        shell=True, check=False, timeout=120)
                    await asyncio.to_thread(sbx.files.download, f"{base}.{ext}.tail", str(local))
                    texts.append(local.read_text(errors="replace"))
                except Exception:
                    texts.append("")
        await asyncio.to_thread(sbx.run, f"rm -f {base}.out.tail {base}.err.tail", shell=True,
                                check=False, timeout=60)
        return texts[0], texts[1]

    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        user = self._resolve_user(user)
        if user is None:
            user = self._state.user
        merged = self._state.env | (self._merge_env(env) or {})
        workdir = cwd or self.task_env_config.workdir or self._state.workdir
        # Harbor's Docker environment runs every command with `bash -c`; the sandbox runs them with
        # /bin/sh (dash on Debian/Ubuntu). Use bash when the image has it, as Docker does: this
        # also decides what runs a script without a shebang on its first line (Terminal-Bench-Science
        # test.sh files put the canary comment above `#!/bin/bash`, then `set -o pipefail`).
        fallback = command[len("set -o pipefail;"):] if command.startswith("set -o pipefail;") else command
        command = f"if command -v bash >/dev/null 2>&1; then exec bash -c {shlex.quote(command)}; else\n{fallback}\nfi"
        return await self._raw_exec(
            command, cwd=workdir, env=merged, user=user, timeout_sec=timeout_sec
        )

    # ------------------------------------------------------------------ files

    @override
    async def upload_file(self, source_path: Path | str, target_path: str):
        sbx = self._require()
        await self._raw_exec(f"mkdir -p {shlex.quote(str(PurePosixPath(target_path).parent))}")
        await asyncio.to_thread(sbx.files.upload, str(source_path), target_path)

    @override
    async def upload_dir(self, source_dir: Path | str, target_dir: str):
        sbx = self._require()
        if (self._confined and str(target_dir) == "/tests"
                and os.environ.get("HF_JOBS_VERIFIER_NETWORK", "confined") == "public"):
            # Harbor's verifier uploads tests/ right before running test.sh: the agent is done.
            self._confined = False
            self.logger.info("Verifier phase: commands run without network confinement "
                             "(HF_JOBS_VERIFIER_NETWORK=public)")
        remote = f"/tmp/.harbor-up-{uuid.uuid4().hex}.tar.gz"
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "up.tar.gz"
            await asyncio.to_thread(pack_dir_to_file, source_dir, archive)
            await asyncio.to_thread(sbx.files.upload, str(archive), remote)
        res = await self._raw_exec(f"{remote_unpack_command(remote, target_dir)}; rm -f {remote}")
        if res.return_code != 0:
            raise RuntimeError(f"Unpacking into {target_dir} failed: {res.stderr}")

    @override
    async def download_file(self, source_path: str, target_path: Path | str):
        sbx = self._require()
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(sbx.files.download, source_path, str(target_path))

    @override
    async def download_dir(self, source_dir: str, target_dir: Path | str):
        sbx = self._require()
        remote = f"/tmp/.harbor-down-{uuid.uuid4().hex}.tar.gz"
        res = await self._raw_exec(remote_pack_command(source_dir, remote))
        if res.return_code != 0:
            raise RuntimeError(f"Packing {source_dir} failed: {res.stderr}")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "down.tar.gz"
                await asyncio.to_thread(sbx.files.download, remote, str(archive))
                Path(target_dir).mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(extract_dir_from_file, archive, target_dir)
        finally:
            await self._raw_exec(f"rm -f {remote}")
