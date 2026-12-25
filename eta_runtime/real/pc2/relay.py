"""Loopback-to-Unix-domain-socket relay run inside a network-isolated bwrap sandbox."""

from __future__ import annotations

import asyncio
import sys


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


async def _relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    peer, remote = await asyncio.open_unix_connection("/run/gateway.sock")
    await asyncio.gather(_pump(reader, remote), _pump(peer, writer))


async def main() -> int:
    async with await asyncio.start_server(_relay, "127.0.0.1", int(sys.argv[1])):
        proc = await asyncio.create_subprocess_exec(*sys.argv[2:])
        return await proc.wait()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
