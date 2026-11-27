# huggingface_hub 2.5.0 sandbox network policies vs. our Landlock adapter (tested 2026-11-27)

`Sandbox.create(..., network="none" | {"allow": [...]})`, enforced by the sandbox server (seccomp +
Landlock), fixed at creation (no update API). Probes: `harbor_hf/probe_network.py`,
`harbor_hf/probe_network_users.py` (run with huggingface_hub==2.5.0).

What works:
- `{"allow": ["127.0.0.1"]}`: outside TCP, UDP/DNS, PyPI blocked; loopback works (root processes).
  `"none"` blocks loopback too.
- `{"allow": ["api.anthropic.com"]}`: judge reachable, rest blocked; allowlisted hosts are pinned in
  /etc/hosts (resolved once at start). The HF CDN resolved to 13 internal IPs.
- `cr.hf.co` + `us.aws.cdn.hf.co` allowlisted: layer blobs download (307 then 200).

What doesn't (allowlist mode; the server checks each connect() by reading the caller):
- processes running as another user (non-root): `connect() refused, cannot check its address ...
  A process that runs as another user or is not dumpable cannot connect under a network allowlist.`
  Also for 127.0.0.1. Breaks world tasks (agent user `gemini`; apps as postgres/www-data/redis/...).
- non-dumpable processes: same message. Our relay marks itself non-dumpable (token hardening).
- processes still running after the command that started them exited (`nohup ... &`, setsid
  daemons): every connect() fails with ENOSYS. Breaks the world healthcheck (`nohup start.sh &` via
  exec) and our detached layer apply. `run(..., background=True)` processes are fine.
- fixed at creation: setup steps that need the network (Dockerfile replay, tmux, codex install) would
  need their hosts allowlisted for the whole run, or prebuilt images.

Usable today: root agents/graders from prebuilt images with all setup done at build time, and the
codex relay if it stays dumpable. Not usable: world tasks, any non-root agent user.
Keep the Landlock path; consider the platform policy for graders (judge allowlist) once images are
prebuilt.
