"""Which processes can connect under a huggingface_hub>=2.5 sandbox network allowlist (by user, and after
the command that started them exits). See docs/notes/sandbox-network-policies.md."""
import time
from huggingface_hub import Sandbox
sbx = Sandbox.create(image="python:3.12-slim", flavor="cpu-basic", namespace="huggingface", idle_timeout="20m",
                     network={"allow": ["127.0.0.1", "router.huggingface.co"]}, labels={"harbor-probe": "net-dbg2"})
SRV = "import socket\ns=socket.socket();s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',5432));s.listen(50)\nwhile True:\n c,_=s.accept();c.sendall(b'hi');c.close()\n"
CLI = r'''import socket, sys, urllib.request
def t(f):
    try: return f()
    except Exception as e: return f"{type(e).__name__}: {e}"
print(sys.argv[1], "| uid", __import__("os").getuid(),
      "| loopback:", t(lambda: socket.create_connection(("127.0.0.1",5432),timeout=5).recv(2)),
      "| router:", t(lambda: urllib.request.urlopen("https://router.huggingface.co/v1/models",timeout=15).status), flush=True)
'''
try:
    sbx.files.write("/root/srv.py", SRV); sbx.files.write("/tmp/cli.py", CLI)
    sbx.run("chmod 644 /tmp/cli.py; id nobody", shell=True, check=False)
    # server started the documented way (run background=True), as root
    sbx.run("exec python3 /root/srv.py", shell=True, background=True); time.sleep(2)
    cases = [
      ("root, foreground",              "python3 /tmp/cli.py root-fg"),
      ("nobody via runuser, foreground", "runuser -u nobody -- python3 /tmp/cli.py nobody-fg"),
      ("root, orphan nohup &",          "nohup python3 /tmp/cli.py root-orphan > /tmp/orphan.log 2>&1 & sleep 25; cat /tmp/orphan.log"),
      ("nobody, orphan nohup &",        "nohup runuser -u nobody -- python3 /tmp/cli.py nobody-orphan > /tmp/orphan2.log 2>&1 & sleep 25; cat /tmp/orphan2.log"),
      ("root, setsid detached + wait for exit", "setsid sh -c 'sleep 3; python3 /tmp/cli.py root-setsid-late > /tmp/s.log 2>&1' & exit 0"),
    ]
    for name, cmd in cases:
        r = sbx.run(cmd, shell=True, check=False, timeout=120)
        print(f"[{name}]", (r.stdout or "").strip()[-400:], (r.stderr or "").strip()[-300:])
    time.sleep(8); print("[setsid, read after its parent command exited]", sbx.run("cat /tmp/s.log", shell=True, check=False).stdout.strip())
    p = sbx.run("python3 /tmp/cli.py root-bg-api > /tmp/bg.log 2>&1", shell=True, background=True); time.sleep(20)
    print("[root via run(background=True)]", sbx.run("cat /tmp/bg.log", shell=True, check=False).stdout.strip())
    p = sbx.run("runuser -u nobody -- python3 /tmp/cli.py nobody-bg-api > /tmp/bg2.log 2>&1", shell=True, background=True); time.sleep(20)
    print("[nobody via run(background=True)]", sbx.run("cat /tmp/bg2.log", shell=True, check=False).stdout.strip())
finally:
    sbx.kill()
