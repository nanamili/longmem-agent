from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import TypeAlias, TypeVar, cast

logger = logging.getLogger(__name__)

E = TypeVar("E")
Handler: TypeAlias = Callable[[E], Awaitable[E | None] | E | None]


class EventBus:
    """发布-订阅模式。插件注册监听，Phase 发射事件。"""
    # _handlers = {"BeforeTurnCtx": [fn1, fn2], "AfterStepCtx": [fn3]}
    # 键: 事件类型(class), 值: 注册到这个事件的回调函数列表

    def __init__(self) -> None:
        self._handlers: dict[type[object], list[Handler[object]]] = {}  # 存储所有 handler
        self._observe_queue: asyncio.Queue[object] | None = None
        self._observe_task: asyncio.Task[None] | None = None
        self._closed = False

    # 注册 handler（启动时由 @on_before_turn 等装饰器调用）
    # 例: bus.on(BeforeTurnCtx, inject_chat_id) → "当 BeforeTurnCtx 事件发生时，调 inject_chat_id"
    def on(self, event_type: type[E], handler: Handler[E]) -> None:
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)  # 追加到列表

    # 发射事件（Phase 的 Emit 模块调用），handler 可以修改 event
    # Phase1: bus.emit(before_turn_ctx) → 所有注册了 BeforeTurnCtx 的 handler 被依次调用
    # handler 返回新 event 则替换，返回 None 则不变
    async def emit(self, event: E) -> E:
        event_type = type(event)  # 比如 BeforeTurnCtx
        for handler in self._handlers.get(event_type, []):  # 找到注册的 handler
            result = handler(event)                          # 调用插件函数
            if inspect.isawaitable(result):
                result = await result
            if result is not None:
                event = result  # 插件可以修改 event
        return event

    # 观察事件（Phase 的 After 模块调用），只能看不能改，失败不影响主流程
    async def observe(self, event: object) -> None:
        for handler in self._handlers.get(type(event), []):
            _ = await self._run_observer(event, handler)  # 调 handler，异常捕获不中断

    # 并发执行所有 handler（使用 asyncio.gather 并行，emit/observe 是串行）
    # 用于 AfterTurn 等不需要顺序、需要速度的场景
    async def fanout(self, event: object) -> None:
        handlers = list(self._handlers.get(type(event), []))
        if not handlers:
            return
        results = await asyncio.gather(  # 所有 handler 一起跑
            *(self._run_observer(event, h) for h in handlers)
        )
        failed_count = results.count(False)
        if failed_count:
            logger.warning("fanout observer errors: event=%s failed=%d", type(event).__name__, failed_count)

    # 把事件放入后台队列（用于 observe —— 不阻塞主链路）
    # 例: Phase 6 dispatch 后，observe 事件通过 enqueue 放到后台慢慢处理
    def enqueue(self, event: object) -> None:
        if self._closed:
            logger.warning("event enqueue ignored after close: %s", type(event).__name__)
            return
        queue = self._ensure_observe_queue()
        queue.put_nowait(event)

    async def drain(
        self,
    ) -> None:
        queue = self._observe_queue
        if queue is None:
            return
        self._ensure_observe_task()
        await queue.join()

    async def aclose(
        self,
    ) -> None:
        await self.drain()
        self._closed = True
        task = self._observe_task
        if task is None:
            return
        _ = task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _run_observer(
        self,
        event: object,
        handler: Handler[object],
    ) -> bool:
        try:
            result = handler(event)
            if inspect.isawaitable(result):
                await result
            return True
        except Exception:
            logger.exception(
                "observer error for %s handler=%s",
                type(event).__name__,
                _handler_name(handler),
            )
            return False

    def _ensure_observe_queue(
        self,
    ) -> asyncio.Queue[object]:
        if self._observe_queue is None:
            self._observe_queue = asyncio.Queue()
        self._ensure_observe_task()
        return self._observe_queue

    def _ensure_observe_task(
        self,
    ) -> None:
        if self._closed:
            return
        if self._observe_task is not None and not self._observe_task.done():
            return
        task = asyncio.create_task(
            self._run_observe_queue(),
            name="event_bus_observe_queue",
        )
        self._observe_task = task
        task.add_done_callback(self._on_observe_task_done)

    async def _run_observe_queue(
        self,
    ) -> None:
        while True:
            queue = self._observe_queue
            if queue is None:
                return
            event = await queue.get()
            try:
                await self.fanout(event)
            finally:
                queue.task_done()

    def _on_observe_task_done(
        self,
        task: asyncio.Task[None],
    ) -> None:
        if self._observe_task is task:
            self._observe_task = None
        if self._closed or task.cancelled():
            return
        try:
            exc = task.exception()
        except Exception as e:
            logger.warning("event dispatcher inspect failed: %s", e)
            exc = None
        if exc is not None:
            logger.error(
                "event dispatcher stopped unexpectedly",
                exc_info=(type(exc), exc, exc.__traceback__),
            )
        if self._observe_queue is not None:
            self._ensure_observe_task()


def _handler_name(handler: Handler[object]) -> str:
    return str(
        getattr(
            handler,
            "__qualname__",
            getattr(handler, "__name__", repr(handler)),
        )
    )
