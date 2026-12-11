"""Tunnel a sandbox's loopback relay port to a model relay on the orchestrator (Modal backend).

On HF sandboxes the model relay (harbor_hf/relay.py) runs inside the sandbox and holds the HF
token, protected by Landlock. Modal sandboxes (gVisor) have no Landlock, and the agent runs as
root, so a token inside the sandbox would be readable by the agent. Instead the relay runs on
the orchestrator and the sandbox reaches it through the Modal exec channel (control plane), not
through the sandbox's network, which stays closed during the agent phase:

    codex -> 127.0.0.1:18444 (this script, in the sandbox)
          -> stdout/stdin of a long-lived `sandbox.exec` (one line per frame)
          -> harbor_hf.modal_env on the orchestrator -> relay.py on 127.0.0.1:<port> -> router

Frames, one per line, both directions: ``O <id>`` (new connection, sandbox->orchestrator),
``D <id> <base64>`` (data), ``C <id>`` (close). If the exec stream breaks, this process exits
(stdin EOF) and the orchestrator starts a new one; requests in flight fail and codex retries.

This file is copied into the sandbox and run with the image's python3 (stdlib only):

    python3 relay_link.py PORT
"""

import asyncio
import base64
import os
import sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18444
CONNS: dict[str, asyncio.StreamWriter] = {}


def send(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    cid = os.urandom(6).hex()
    CONNS[cid] = writer
    send(f"O {cid}")
    try:
        while data := await reader.read(49152):
            send(f"D {cid} {base64.b64encode(data).decode()}")
    except Exception:
        pass
    finally:
        if CONNS.pop(cid, None) is not None:
            send(f"C {cid}")
        writer.close()


async def main() -> None:
    loop = asyncio.get_running_loop()
    stdin = asyncio.StreamReader(limit=1 << 26)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(stdin), sys.stdin)
    server = await asyncio.start_server(handle, "127.0.0.1", PORT, reuse_address=True)
    send("READY 0")
    async with server:
        while line := await stdin.readline():
            op, _, rest = line.decode().strip().partition(" ")
            cid, _, payload = rest.partition(" ")
            w = CONNS.get(cid)
            if w is None:
                continue
            if op == "D":
                w.write(base64.b64decode(payload))
                try:
                    await w.drain()
                except Exception:
                    CONNS.pop(cid, None)
                    w.close()
            elif op == "C":
                CONNS.pop(cid, None)
                w.close()
    for w in CONNS.values():
        w.close()


if __name__ == "__main__":
    asyncio.run(main())
