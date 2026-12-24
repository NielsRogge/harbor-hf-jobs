"""Network policy helpers and sandbox scripts. Importable by probes without Harbor."""

import re
import tomllib
from pathlib import Path

CONFINE_PATH = "/opt/.hf-jobs-noconnect.py"
# Exec argv with outbound TCP connect denied (Landlock ABI >= 4), except to the TCP ports
# given as `--ports=p1,p2` (Landlock filters by port, not by address). Exits 111 if unsupported.
CONFINE_SCRIPT = r"""import ctypes, os, struct, sys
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
CONFINE_PL_PATH = "/opt/.hf-jobs-noconnect.pl"
CONFINE_PL_SCRIPT = r"""use strict;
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
CONFINE_SH_PATH = "/opt/.hf-jobs-confine.sh"
CONFINE_SH_SCRIPT = f"""if command -v python3 >/dev/null 2>&1; then exec python3 {CONFINE_PATH} "$@"; fi
exec perl {CONFINE_PL_PATH} "$@"
"""

NET_CHECK = (
    "if command -v python3 >/dev/null 2>&1; then "
    "python3 -c \"import socket;socket.create_connection(('pypi.org',443),timeout=8)\"; else "
    "perl -MIO::Socket::INET -e "
    "'IO::Socket::INET->new(PeerAddr => q(pypi.org:443), Timeout => 8) or die qq(connect: $!\\n)'; fi"
)

# Allowlist mode: an HTTPS CONNECT proxy on loopback, started outside Landlock, forwards
# only to the allowed hosts; confined processes may connect only to its port (plus the
# loopback service ports in HF_JOBS_LOOPBACK_PORTS, e.g. PLE's judge relay on 8765).
PROXY_PORT = 18443
PROXY_PATH = "/opt/.hf-jobs-proxy.py"
PROXY_SCRIPT = r"""import asyncio, sys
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


def proxy_check(host: str, expect_ok: bool) -> str:
    """Shell command: CONNECT to host:443 through the proxy; exit 0 iff the outcome matches."""
    return (
        "python3 -c \"import socket,sys;s=socket.create_connection(('127.0.0.1',"
        f"{PROXY_PORT}),timeout=10);s.sendall(b'CONNECT {host}:443 HTTP/1.1\\r\\n\\r\\n');"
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
FILTER_PORT = 18445
FILTER_DIR = "/opt/.hf-jobs-filter"
FILTER_SCRIPT = r"""import ipaddress, json, socket, socketserver, ssl, sys, threading, time, urllib.parse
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
FILTER_CHECK = r"""import os, ssl, sys, urllib.error, urllib.request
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


def parse_url_denylist(spec: str) -> tuple[set[str], dict[str, list[str]]]:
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


def mitm_certs(hosts: list[str]) -> tuple[bytes, bytes, bytes]:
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


def raw_network_false(task_toml: Path) -> bool:
    """True if task.toml sets `[environment] network = false` and no network_mode.

    Schema 1.2's `network` key is not a field of Harbor 0.20.0's EnvironmentConfig, so
    Harbor silently drops it and the task runs with network.
    """
    try:
        env = tomllib.loads(task_toml.read_text()).get("environment", {})
    except (OSError, tomllib.TOMLDecodeError):
        return False
    return env.get("network") is False and "network_mode" not in env and "allow_internet" not in env


def url_port(url: str | None) -> int | None:
    m = re.match(r"^\w+://(127\.0\.0\.1|localhost|\[::1\])(?::(\d+))?", url or "")
    if not m:
        return None
    return int(m.group(2)) if m.group(2) else (443 if url.startswith("https") else 80)
