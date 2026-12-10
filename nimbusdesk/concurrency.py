import asyncio

import anyio


async def run_sync(function, *args):
    """Wait for an already-started synchronous operation before releasing its caller."""
    operation = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(operation)
    except asyncio.CancelledError:
        with anyio.CancelScope(shield=True):
            await asyncio.gather(operation, return_exceptions=True)
        raise
