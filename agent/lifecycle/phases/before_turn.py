from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias, cast

from bus.event_bus import EventBus
from agent.core.runtime_support import SessionLike
from agent.core.types import ContextBundle
from agent.lifecycle.phase import (
    PhaseFrame,
    PhaseModule,
    append_string_exports,
    collect_prefixed_slots,
    topo_sort_modules,
)
from agent.lifecycle.types import BeforeTurnCtx, TurnState

if TYPE_CHECKING:
    from agent.core.passive_turn import ContextStore
    from session.manager import SessionManager


@dataclass
class BeforeTurnFrame(PhaseFrame[TurnState, BeforeTurnCtx]):
    pass


BeforeTurnModules: TypeAlias = list[PhaseModule[BeforeTurnFrame]]

# ━━━ slot 常量: 模块间通过 frame.slots 传递数据的"钥匙" ━━━
# 每个模块 produces 一个 slot，后续模块通过 requires 声明依赖，
# Phase 用拓扑排序自动确定执行顺序。
_SESSION_SLOT = "session:session"              # Session 对象（含对话历史）
_CONTEXT_BUNDLE_SLOT = "session:context_bundle" # 上下文包（记忆 + 历史 + skill）
_CTX_SLOT = "session:ctx"                      # 最终产出的 BeforeTurnCtx
_EXTRA_HINT_PREFIX = "session:extra_hint:"     # 插件可注入的额外提示
_ABORT_REPLY_SLOT = "session:abort_reply"      # 插件可以提前终止（abort）


# ━━━ 模块 1: 获取 Session ━━━
# 根据 session_key 获取或创建一个 Session 对象。
# Session 里存了对话历史、用户偏好等，是整个 turn 的上下文容器。
class _AcquireSessionModule:
    slot = "before_turn.acquire_session"
    requires: tuple[str, ...] = ()
    produces = (_SESSION_SLOT,)

    def __init__(self, session_manager: SessionManager) -> None:
        self._session_manager = session_manager

    async def run(self, frame: BeforeTurnFrame) -> BeforeTurnFrame:
        state = frame.input
        print(f">>> [Phase 1 执行] 获取/创建 Session: session_key={state.session_key}")
        session = self._session_manager.get_or_create(state.session_key)
        state.session = session
        frame.slots[_SESSION_SLOT] = session
        return frame


# ━━━ 模块 2: 准备上下文 ━━━
# 调用 ContextStore.prepare()，传入用户消息和 Session。
# 内部流程: 读历史消息 → 调用记忆检索 pipeline → 收集 skill 引用 → 输出 ContextBundle
# produces: session:context_bundle
class _PrepareContextModule:
    slot = "before_turn.prepare_context"
    requires = ("before_turn.acquire_session", _SESSION_SLOT)
    produces = (_CONTEXT_BUNDLE_SLOT,)

    def __init__(self, context_store: ContextStore) -> None:
        self._context_store = context_store

    async def run(self, frame: BeforeTurnFrame) -> BeforeTurnFrame:
        print(f">>> [Phase 1 执行] 准备上下文（读历史 + RAG 检索记忆）")
        if _CTX_SLOT in frame.slots:
            return frame
        state = frame.input
        session = cast(SessionLike, frame.slots[_SESSION_SLOT])
        bundle = await self._context_store.prepare(
            msg=state.msg,
            session_key=state.session_key,
            session=session,
        )
        frame.slots[_CONTEXT_BUNDLE_SLOT] = bundle
        return frame


# ━━━ 模块 3: 构建 BeforeTurnCtx ━━━
# 从 ContextBundle 中提取信息，组装成 BeforeTurnCtx 对象。
# BeforeTurnCtx 是 Phase 1 的"输出产品"，包含: 召回的记忆块、skill 列表、历史消息等。
class _BuildBeforeTurnCtxModule:
    slot = "before_turn.build_ctx"
    requires = ("before_turn.prepare_context", _CONTEXT_BUNDLE_SLOT)
    produces = (_CTX_SLOT,)

    async def run(self, frame: BeforeTurnFrame) -> BeforeTurnFrame:
        if _CTX_SLOT in frame.slots:
            return frame
        state = frame.input
        bundle = cast(ContextBundle, frame.slots[_CONTEXT_BUNDLE_SLOT])
        frame.slots[_CTX_SLOT] = BeforeTurnCtx(
            session_key=state.session_key,
            channel=state.msg.context_channel,
            chat_id=state.msg.context_chat_id,
            content=state.msg.content,
            timestamp=state.msg.timestamp,
            skill_names=list(bundle.skill_mentions),
            retrieved_memory_block=bundle.retrieved_memory_block,
            retrieval_trace_raw=bundle.retrieval_trace_raw,
            history_messages=tuple(bundle.history_messages),
        )
        return frame


# ━━━ 模块 4: 发射事件 ━━━
# 通过 EventBus.emit() 把 BeforeTurnCtx 发给所有监听的插件。
# 插件可在此阶段修改 ctx、添加信息、甚至设置 abort 提前终止。
class _EmitBeforeTurnCtxModule:
    slot = "before_turn.emit"
    requires = ("before_turn.build_ctx", _CTX_SLOT)
    produces = (_CTX_SLOT,)

    def __init__(self, bus: EventBus) -> None:
        self._bus = bus

    async def run(self, frame: BeforeTurnFrame) -> BeforeTurnFrame:
        ctx = cast(BeforeTurnCtx, frame.slots[_CTX_SLOT])
        frame.slots[_CTX_SLOT] = await self._bus.emit(ctx)
        return frame


# ━━━ 模块 6: 返回 ━━━
# 把 ctx 从 frame.slots 复制到 frame.output，标记 Phase 完成。
class _ReturnBeforeTurnCtxModule:
    slot = "before_turn.return"
    requires = ("before_turn.collect_exports", _CTX_SLOT)

    async def run(self, frame: BeforeTurnFrame) -> BeforeTurnFrame:
        frame.output = cast(BeforeTurnCtx, frame.slots[_CTX_SLOT])
        print(f">>> [Phase 1 完成] 输出 BeforeTurnCtx（channel={frame.output.channel}, 记忆块长度={len(frame.output.retrieved_memory_block)}）")
        return frame


# ━━━ 模块 5: 收集插件导出 ━━━
# 扫描 frame.slots 中所有 session:extra_hint:* 前缀的键，
# 收集起来追加到 ctx.extra_hints 列表里。
# 也检查是否有插件设置了 abort（比如 setup_helper 发现未初始化）。
class _CollectBeforeTurnExportSlotsModule:
    slot = "before_turn.collect_exports"
    requires = ("before_turn.emit", _CTX_SLOT)
    produces = (_CTX_SLOT,)

    async def run(self, frame: BeforeTurnFrame) -> BeforeTurnFrame:
        ctx = cast(BeforeTurnCtx, frame.slots[_CTX_SLOT])
        append_string_exports(
            ctx.extra_hints,
            collect_prefixed_slots(frame.slots, _EXTRA_HINT_PREFIX),
        )
        abort_reply = frame.slots.get(_ABORT_REPLY_SLOT)
        if isinstance(abort_reply, str) and abort_reply:
            ctx.abort = True
            ctx.abort_reply = abort_reply
        return frame


# 组装内置模块 + 插件模块，然后拓扑排序，确定执行顺序。
# 排序后的列表交给 Phase 对象，Phase.run() 会逐个 await 每个模块。
def default_before_turn_modules(
    bus: EventBus,
    session_manager: SessionManager,
    context_store: ContextStore,
    plugin_modules: BeforeTurnModules | None = None,
) -> BeforeTurnModules:
    builtins: BeforeTurnModules = [
        _AcquireSessionModule(session_manager),
        _PrepareContextModule(context_store),
        _BuildBeforeTurnCtxModule(),
        _EmitBeforeTurnCtxModule(bus),
        _CollectBeforeTurnExportSlotsModule(),
        _ReturnBeforeTurnCtxModule(),
    ]
    # 内置 + 插件模块合并后拓扑排序。
    # 插件模块也可以声明 requires="before_turn.build_ctx" 等方式精确插入到链中。
    return cast(
        BeforeTurnModules,
        topo_sort_modules(builtins + list(plugin_modules or [])),
    )
