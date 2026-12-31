"""Orchestrator end of the in-sandbox WebSocket link (harbor_hf/ws_link_server.py), HF_JOBS_RELAY_SIDE=orchestrator.

The orchestrator opens a WebSocket INTO the sandbox through its authenticated proxy (Sandbox.proxy_url_for, HF token +
sandbox token) and carries the agent's loopback connections to a relay (harbor_hf/relay.py) on the orchestrator's own
loopback. Used when the model is reachable from the orchestrator but not from HF Jobs, e.g. an MLX server on a Mac
reached through an SSH tunnel from a VPS (docs/MLX.md). Same frames as harbor_hf/modal_env.py's relay link.
"""
from __future__ import annotations

import asyncio
import base64
import logging
from typing import Callable

log = logging.getLogger(__name__)


async def link_once(url: str, headers: dict, key: str, relay_port: int, ready: asyncio.Future | None = None,
                    open_timeout: float = 60) -> None:
    """One WebSocket session; returns when it ends (the caller reconnects)."""
    import websockets

    conns: dict[str, asyncio.StreamWriter] = {}
    pumps: set[asyncio.Task] = set()
    async with websockets.connect(url, additional_headers=headers, subprotocols=[f"hflink.{key}"],
                                  open_timeout=open_timeout, max_size=None, ping_interval=20,
                                  ping_timeout=60) as ws:

        async def pump(cid: str, reader: asyncio.StreamReader) -> None:
            try:
                while data := await reader.read(49152):
                    await ws.send(f"D {cid} {base64.b64encode(data).decode()}")
            except Exception:
                pass
            finally:
                if conns.pop(cid, None) is not None:
                    try:
                        await ws.send(f"C {cid}")
                    except Exception:
                        pass

        try:
            async for msg in ws:
                text = msg.decode() if isinstance(msg, bytes) else msg
                op, _, rest = text.partition(" ")
                cid, _, payload = rest.partition(" ")
                if op == "READY":
                    if ready is not None and not ready.done():
                        ready.set_result(True)
                elif op == "O":
                    try:
                        r, w = await asyncio.open_connection("127.0.0.1", relay_port, limit=1 << 26)
                    except OSError:
                        await ws.send(f"C {cid}")
                        continue
                    conns[cid] = w
                    t = asyncio.create_task(pump(cid, r))
                    pumps.add(t)
                    t.add_done_callback(pumps.discard)
                elif op == "D" and cid in conns:
                    conns[cid].write(base64.b64decode(payload))
                    await conns[cid].drain()
                elif op == "C" and cid in conns:
                    conns.pop(cid).close()
        finally:
            for t in list(pumps):
                t.cancel()
            for w in conns.values():
                w.close()


async def link_loop(url_headers: Callable[[], tuple[str, dict]], key: str, relay_port: int, ready: asyncio.Future,
                    stopping: Callable[[], bool], logger: logging.Logger | None = None) -> None:
    """Keep the link up until stopping(); url_headers() is called per attempt (the HF token is read fresh)."""
    logger = logger or log
    restarts = 0
    while not stopping():
        try:
            url, headers = url_headers()
            await link_once(url, headers, key, relay_port, ready)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Relay link ended: {type(e).__name__}: {str(e)[:200]}")
        if stopping():
            return
        restarts += 1
        logger.info(f"Restarting relay link ({restarts})")
        await asyncio.sleep(min(30, 2 * restarts))
