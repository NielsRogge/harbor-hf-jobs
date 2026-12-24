"""Agent installation scripts shared by HF Jobs and Modal."""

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


def install_script(spec: str) -> str:
    """Render the setup script for an HF_JOBS_AGENT_PREINSTALL agent@version."""
    agent, _, version = spec.partition("@")
    return _PREINSTALL[agent].replace("{version}", version)
