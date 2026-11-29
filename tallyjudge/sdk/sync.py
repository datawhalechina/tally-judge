import asyncio
import inspect
import logging
from collections.abc import Callable, Coroutine
from contextvars import copy_context
from threading import Event
from typing import Any

from tallyjudge.sdk._tasks import consume_task, detached_tasks

logger = logging.getLogger(__name__)


async def invoke(function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run an async callable on the loop or a synchronous function in its executor."""
    if inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(
        function.__call__
    ):
        return await function(*args, **kwargs)

    cancelled = Event()

    def call() -> Any:
        if cancelled.is_set():
            return None
        value = function(*args, **kwargs)
        if cancelled.is_set() and inspect.iscoroutine(value):
            # The caller may have already closed its event loop.
            value.close()
            return None
        return value

    worker = asyncio.get_running_loop().run_in_executor(None, copy_context().run, call)
    try:
        value = await asyncio.shield(worker)
    except asyncio.CancelledError:
        # A running thread still occupies this job's slot during cleanup.
        cancelled.set()
        value = await worker
        if inspect.iscoroutine(value):
            value.close()
        raise
    return await value if inspect.isawaitable(value) else value


def run_sync[T](
    factory: Callable[[], Coroutine[Any, Any, T]],
    async_name: str,
    *,
    cleanup_timeout: float = 5.0,
) -> T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            f"An event loop is already running; use await {async_name}()"
        )
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(factory())
    finally:
        detached = detached_tasks(loop)
        pending = asyncio.all_tasks(loop) - detached
        for task in pending:
            task.cancel()
        if pending:
            done, unfinished = loop.run_until_complete(
                asyncio.wait(pending, timeout=cleanup_timeout)
            )
            for task in done:
                consume_task(task)
            if unfinished:
                logger.warning(
                    "Synchronous loop shutdown left %d unfinished tasks",
                    len(unfinished),
                )
        finalizers = [
            loop.create_task(loop.shutdown_asyncgens()),
            loop.create_task(loop.shutdown_default_executor()),
        ]
        done, unfinished = loop.run_until_complete(
            asyncio.wait(finalizers, timeout=cleanup_timeout)
        )
        for task in done:
            consume_task(task)
        for task in unfinished:
            task.cancel()
        loop.close()
        detached.clear()
