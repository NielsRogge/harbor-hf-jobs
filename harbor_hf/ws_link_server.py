"""In-sandbox end of the orchestrator-side model relay for HF sandboxes (HF_JOBS_RELAY_SIDE=orchestrator). Stdlib only.

Normally the model relay (harbor_hf/relay.py) runs inside the HF sandbox and calls the model host itself. For a model
the sandbox cannot reach (a Mac on a private tailnet, reached by the orchestrator through an SSH tunnel; docs/MLX.md),
the relay runs on the orchestrator instead and this script carries the agent's connections to it:

    pi -> 127.0.0.1:PI_PORT (this script, in the sandbox, started before Landlock confinement)
       -> one WebSocket on 127.0.0.1:LINK_PORT, which the ORCHESTRATOR opens through the sandbox's authenticated
          proxy (huggingface_hub Sandbox.proxy_url_for; HF token + sandbox token)
       -> harbor_hf/ws_link.py on the orchestrator -> relay.py on its loopback -> the model

Nothing in the sandbox dials out: the orchestrator connects in, through the same control plane as `sandbox.run`, so the
agent phase keeps the task's network policy. The WebSocket must offer the subprotocol ``hflink.<KEY>`` (KEY read from
KEY_FILE, which this script deletes): anything else gets 403. Only one link at a time; a new one replaces the old.

Frames are text messages, one per frame, as harbor_hf/relay_link.py: ``O <id>`` (new agent connection, sandbox ->
orchestrator), ``D <id> <base64>`` (data, both ways), ``C <id>`` (close, both ways), and ``READY`` once per link.

    python3 ws_link_server.py PI_PORT LINK_PORT KEY_FILE

It runs on the task image's own Python, which can be as old as 3.8.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import struct
import sys

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WAIT_FOR_LINK_S = 300  # an agent connection waits this long for a link (the orchestrator reconnects within seconds)


def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()


def encode_frame(payload: bytes, opcode: int = 1, mask: bytes | None = None) -> bytes:
    """One final WebSocket frame. A server sends unmasked frames; a client passes a 4-byte mask."""
    head = bytes([0x80 | opcode])
    n = len(payload)
    mbit = 0x80 if mask else 0
    if n < 126:
        head += bytes([mbit | n])
    elif n < 1 << 16:
        head += bytes([mbit | 126]) + struct.pack(">H", n)
    else:
        head += bytes([mbit | 127]) + struct.pack(">Q", n)
    if mask:
        payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        head += mask
    return head + payload


async def read_frame(reader: asyncio.StreamReader) -> tuple[bool, int, bytes]:
    """(fin, opcode, payload) of the next frame, unmasked."""
    b0, b1 = await reader.readexactly(2)
    n = b1 & 0x7F
    if n == 126:
        n = struct.unpack(">H", await reader.readexactly(2))[0]
    elif n == 127:
        n = struct.unpack(">Q", await reader.readexactly(8))[0]
    mask = await reader.readexactly(4) if b1 & 0x80 else None
    data = await reader.readexactly(n)
    if mask:
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return bool(b0 & 0x80), b0 & 0x0F, data


class Link:
    """The current WebSocket to the orchestrator (or none) and the agent connections it carries."""

    def __init__(self, key: str):
        self.key = key
        self.writer: asyncio.StreamWriter | None = None
        self.ready = asyncio.Event()
        self.conns: dict[str, asyncio.StreamWriter] = {}
        self.lock = asyncio.Lock()

    async def send(self, text: str) -> None:
        w = self.writer
        if w is None:
            raise ConnectionError("no link")
        async with self.lock:
            w.write(encode_frame(text.encode()))
            await w.drain()

    def drop_conns(self) -> None:
        for w in self.conns.values():
            w.close()
        self.conns.clear()

    # ---------------------------------------------------------------- agent side

    async def agent(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        cid = os.urandom(6).hex()
        try:
            await asyncio.wait_for(self.ready.wait(), WAIT_FOR_LINK_S)
            self.conns[cid] = writer
            await self.send(f"O {cid}")
            while data := await reader.read(49152):
                await self.send(f"D {cid} {base64.b64encode(data).decode()}")
        except Exception:
            pass
        finally:
            if self.conns.pop(cid, None) is not None:
                try:
                    await self.send(f"C {cid}")
                except Exception:
                    pass
            writer.close()

    # ---------------------------------------------------------------- orchestrator side

    async def handshake(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> bool:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
        lines = head.decode("latin-1").split("\r\n")
        headers = {}
        for line in lines[1:]:
            k, _, v = line.partition(":")
            headers[k.strip().lower()] = v.strip()
        offered = [p.strip() for p in headers.get("sec-websocket-protocol", "").split(",")]
        want = f"hflink.{self.key}"
        if (headers.get("upgrade", "").lower() != "websocket" or "sec-websocket-key" not in headers
                or want not in offered):
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            return False
        writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Accept: {accept_key(headers['sec-websocket-key'])}\r\n"
                      f"Sec-WebSocket-Protocol: {want}\r\n\r\n").encode())
        await writer.drain()
        return True

    async def orchestrator(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            if not await self.handshake(reader, writer):
                writer.close()
                return
        except Exception:
            writer.close()
            return
        if self.writer is not None:  # a reconnect replaces the old link; its connections are gone
            self.writer.close()
            self.drop_conns()
        self.writer = writer
        self.ready.set()
        await self.send("READY")
        buf = b""
        try:
            while True:
                fin, op, data = await read_frame(reader)
                if op == 8:  # close
                    break
                if op == 9:  # ping
                    async with self.lock:
                        writer.write(encode_frame(data, opcode=10))
                        await writer.drain()
                    continue
                if op == 10:
                    continue
                buf += data
                if not fin:
                    continue
                self.on_message(buf.decode())
                buf = b""
        except Exception:
            pass
        finally:
            if self.writer is writer:
                self.writer = None
                self.ready.clear()
                self.drop_conns()
            writer.close()

    def on_message(self, text: str) -> None:
        op, _, rest = text.partition(" ")
        cid, _, payload = rest.partition(" ")
        w = self.conns.get(cid)
        if w is None:
            return
        if op == "D":
            w.write(base64.b64decode(payload))
        elif op == "C":
            self.conns.pop(cid, None)
            w.close()


async def main(pi_port: int, link_port: int, key: str) -> None:
    link = Link(key)
    agent = await asyncio.start_server(link.agent, "127.0.0.1", pi_port, reuse_address=True)
    orch = await asyncio.start_server(link.orchestrator, "127.0.0.1", link_port, reuse_address=True,
                                      limit=1 << 26)
    print(f"LISTENING {pi_port} {link_port}", flush=True)
    async with agent, orch:
        await asyncio.gather(agent.serve_forever(), orch.serve_forever())


if __name__ == "__main__":
    PI_PORT, LINK_PORT, KEY_FILE = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    with open(KEY_FILE) as f:
        KEY = f.read().strip()
    os.unlink(KEY_FILE)
    asyncio.run(main(PI_PORT, LINK_PORT, KEY))
