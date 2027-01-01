"""Publish a server that binds 127.0.0.1 on 0.0.0.0:PORT for the jobs proxy (SERVE_EXPOSED=1), by copying bytes both ways.

    python3 scripts/tcp_forward.py PORT INNER_PORT

Used by scripts/serve_basalt.sh and scripts/serve_strata.sh (the same forwarder serve_fermion.sh carries inline).
Standard library only.
"""
import asyncio
import sys


async def pipe(r, w):
    try:
        while (b := await r.read(65536)):
            w.write(b)
            await w.drain()
    except Exception:  # noqa: BLE001
        pass
    finally:
        w.close()


async def main(port: int, inner: int) -> None:
    async def handle(cr, cw):
        try:
            ur, uw = await asyncio.open_connection("127.0.0.1", inner)
        except Exception:  # noqa: BLE001
            cw.close()
            return
        await asyncio.gather(pipe(cr, uw), pipe(ur, cw))

    async with await asyncio.start_server(handle, "0.0.0.0", port) as s:
        await s.serve_forever()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), int(sys.argv[2])))
