from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast
from typing import Generic, Protocol, TypeVar

logger = logging.getLogger(__name__)

I = TypeVar("I")
O = TypeVar("O")
F = TypeVar("F", bound="PhaseFrame[Any, Any]")


def _empty_slots() -> dict[str, Any]:
    return {}


# 从 frame.slots 中收集所有以指定前缀开头的键值对。
# 用于收集插件注入的 extra_hints（前缀 "session:extra_hint:"）。
# 例如 slots 里有 "session:extra_hint:0"→"提示1", "session:extra_hint:1"→"提示2"
#   收集后返回 {"0": "提示1", "1": "提示2"}
def collect_prefixed_slots(
    slots: Mapping[str, object],   # frame.slots 共享数据池
    prefix: str,                    # 要匹配的前缀，如 "session:extra_hint:"
    *,
    reserved: Collection[str] = (), # 保留字段名，这些会被跳过
) -> dict[str, object]:
    values: dict[str, object] = {}
    reserved_fields = set(reserved)
    for key, value in slots.items():
        if not key.startswith(prefix):    # 跳过不匹配前缀的键
            continue
        field_name = key.removeprefix(prefix)  # 去掉前缀，取剩下的字段名
        if not field_name or field_name in reserved_fields:
            continue
        values[field_name] = value
    return values


# 把插件导出的 extra_hints 追加到 ctx.extra_hints 列表里。
# 支持两种格式: 单个字符串 "提示文本" 或 字符串列表 ["提示1", "提示2"]
def append_string_exports(target: list[str], exports: Mapping[str, object]) -> None:
    for key, value in exports.items():
        if isinstance(value, str) and value.strip():       # 单个字符串
            target.append(value)
        elif isinstance(value, list):                       # 字符串列表
            items = cast(list[object], value)
            for item in items:
                if isinstance(item, str) and item.strip():
                    target.append(item)
                elif item is not None:
                    logger.warning("忽略非字符串 slot export: key=%s type=%s", key, type(item).__name__)
        elif value is not None:
            logger.warning("忽略非字符串 slot export: key=%s type=%s", key, type(value).__name__)


@dataclass
class PhaseFrame(Generic[I, O]):
    input: I
    slots: dict[str, Any] = field(default_factory=_empty_slots)
    output: O | None = None


class PhaseModule(Protocol[F]):
    """模块约定：可选 requires / produces 类属性由 Phase 启动校验读取。"""

    async def run(self, frame: F) -> F:
        ...


class SlotModule(Protocol):
    slot: str


# 拓扑排序：根据模块的 requires/produces 声明，算出正确的执行顺序。
# 原理: 每个模块是一个节点，requires 是有向边（被依赖的模块要先执行）。
# 用 Kahn 算法（BFS + 入度表）实现。
#
# 例如:
#   模块A: requires=()       → 入度=0，第一批执行
#   模块B: requires=(A,)     → 入度=1，等 A 执行后入度-1=0，第二批执行
#   模块C: requires=(A,)     → 入度=1，等 A 执行后入度-1=0，第二批执行
#   排序结果: [A, B, C] 或 [A, C, B]
def topo_sort_modules(modules: Sequence[object]) -> list[object]:
    # 建立 slot → 模块 的映射，同时记录原始顺序（用于同层级排序）
    slot_map: dict[str, SlotModule] = {}
    slot_order: dict[str, int] = {}
    for index, module in enumerate(modules):
        slot = getattr(module, "slot", None)
        if not isinstance(slot, str) or not slot:
            raise RuntimeError(f"模块缺少 slot 声明: {type(module).__name__}")
        if slot in slot_map:
            raise RuntimeError(f"模块 slot 重复: {slot}")
        slot_map[slot] = cast(SlotModule, module)
        slot_order[slot] = index  # 记住原始位置，同层级时按原始顺序排

    # 过滤掉依赖不存在模块的插件模块（比如插件依赖一个不存在的模块）
    active_slots = _active_module_slots(slot_map)
    slot_map = {slot: module for slot, module in slot_map.items() if slot in active_slots}

    # 计算每个模块的入度（有多少个依赖需要等）
    in_degree = {slot: 0 for slot in slot_map}
    dependents: dict[str, list[str]] = {slot: [] for slot in slot_map}  # 反向依赖: 我完成后要通知谁
    for slot, module in slot_map.items():
        for req in _module_requires(module, slot_map):  # 遍历这个模块依赖的每个模块
            in_degree[slot] += 1                         # 依赖数+1
            dependents[req].append(slot)                 # "我依赖你"→"你完成后通知我"

    # Kahn 算法: 入度为 0 的模块先执行，执行后减少依赖者的入度
    queue = [slot for slot, degree in in_degree.items() if degree == 0]  # 第一批: 无人依赖的先跑
    sorted_modules: list[object] = []
    while queue:
        # 排序: 内置模块优先，同层级按原始顺序
        queue.sort(key=lambda item: (_is_builtin_slot(item), slot_order[item]))
        slot = queue.pop(0)
        sorted_modules.append(slot_map[slot])
        # 通知依赖我的模块: 我已经执行完了，你的依赖-1
        for dependent in dependents[slot]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:  # 所有依赖都完成了
                queue.append(dependent)     # 可以执行了

    # 如果还有模块没被执行 → 存在循环依赖
    if len(sorted_modules) != len(slot_map):
        unresolved = sorted(slot for slot, degree in in_degree.items() if degree > 0)
        raise RuntimeError(f"模块循环依赖: {', '.join(unresolved)}")
    return sorted_modules


# 生成模块依赖树的 ASCII 可视化字符串。
# 输出示例: ├── [B] before_turn.acquire_session
#               → produces: session:session
def render_dependency_tree(modules: Sequence[object]) -> str:
    sorted_modules = cast(list[SlotModule], topo_sort_modules(modules))
    slot_map: dict[str, SlotModule] = {module.slot: module for module in sorted_modules}
    children: dict[str, list[str]] = {slot: [] for slot in slot_map}
    in_degree = {slot: 0 for slot in slot_map}

    for slot, module in slot_map.items():
        for req in _module_requires(module, slot_map):
            children[req].append(slot)
            in_degree[slot] += 1

    roots = [slot for slot, degree in in_degree.items() if degree == 0]
    lines: list[str] = []
    visited: set[str] = set()
    for index, slot in enumerate(roots):
        _render_tree_node(
            lines,
            slot,
            children,
            slot_map,
            visited,
            prefix="",
            is_last=index == len(roots) - 1,
        )
    return "\n".join(lines)


# 生成完整的 Phase 检查报告：执行顺序列表 + 依赖树。
# 在 CLI 中可用 /inspect 命令查看。
def inspect_phase(modules: Sequence[object]) -> str:
    sorted_modules = cast(list[SlotModule], topo_sort_modules(modules))
    chain = "\n".join(
        f"  {index:2d}. {module.slot}"
        for index, module in enumerate(sorted_modules)
    )
    tree = render_dependency_tree(sorted_modules)
    return f"执行顺序:\n{chain}\n\n依赖树:\n{tree}"


# 获取模块的 requires 列表中，哪些是已知的模块 slot（用于计算拓扑排序的边）。
# 只返回在 known_slots 中存在的依赖，过滤掉对数据 slot（如 "session:ctx"）的依赖。
# 因为拓扑排序只关心模块之间的执行顺序，不关心数据依赖。
def _module_requires(
    module: object,
    known_slots: Mapping[str, object],
) -> tuple[str, ...]:
    requires = tuple(str(slot) for slot in getattr(module, "requires", ()))
    return tuple(slot for slot in requires if slot in known_slots)


# 迭代过滤掉依赖不满足的插件模块。
# 内置模块（如 before_turn.*）不会被禁用。
# 插件模块如果 requires 了不存在的模块 slot → 禁用该插件。
# 迭代是因为禁用 A 后，依赖 A 的 B 也会在下一轮被禁用（级联禁用）。
def _active_module_slots(slot_map: Mapping[str, object]) -> set[str]:
    active = set(slot_map)
    while True:
        disabled = set[str]()
        for slot, module in slot_map.items():
            if slot not in active or _is_builtin_slot(slot):  # 内置模块不检查
                continue
            missing = _missing_module_requires(module, active) # 检查有没有依赖不存在
            if missing:
                logger.warning("Phase 模块依赖不存在，已禁用模块: module=%s requires=%s", slot, ", ".join(missing))
                disabled.add(slot)
        if not disabled:
            return active
        active -= disabled  # 去掉禁用的，下一轮检查可能级联


def _disable_modules_with_missing_module_dependencies(
    modules: Sequence[PhaseModule[F]],
) -> list[PhaseModule[F]]:
    module_slots = {
        str(slot)
        for slot in (getattr(module, "slot", None) for module in modules)
        if isinstance(slot, str) and slot
    }
    active = set(module_slots)
    disabled = set[str]()
    while True:
        current = set[str]()
        for module in modules:
            slot = getattr(module, "slot", None)
            if not isinstance(slot, str) or not slot:
                continue
            if slot not in active or _is_builtin_slot(slot):
                continue
            missing = _missing_module_requires(module, active)
            if missing:
                logger.warning(
                    "Phase 模块依赖不存在，已禁用模块: module=%s requires=%s",
                    slot,
                    ", ".join(missing),
                )
                current.add(slot)
        if not current:
            break
        disabled |= current
        active -= current
    return [
        module
        for module in modules
        if getattr(module, "slot", None) not in disabled
    ]


# 检查模块声明的 requires 中有哪些模块 slot 不在 active_slots 里。
# 返回缺失的依赖列表。空列表 = 所有依赖都存在，模块可以正常运行。
def _missing_module_requires(module: object, active_slots: set[str]) -> tuple[str, ...]:
    return tuple(
        req
        for req in (str(slot) for slot in getattr(module, "requires", ()))
        if _is_module_slot(req) and req not in active_slots
    )

# 判断一个 slot 是否是模块名（而不是数据名）。
# 模块 slot: 包含 "." 但不包含 ":"，如 "before_turn.acquire_session"、"my_plugin.main"
# 数据 slot: 包含 ":"，如 "session:ctx"、"session:session"
# 这个区别很重要: 拓扑排序只看模块 slot，数据 slot 不参与排序。
def _is_module_slot(slot: str) -> bool:
    return "." in slot and ":" not in slot

# 依赖树展示用的标签: [B]=内置模块, [P]=插件模块
def _module_label(module: SlotModule) -> str:
    slot = module.slot
    tag = "[B]" if _is_builtin_slot(slot) else "[P]"
    return f"{tag} {slot}"

# 判断是否是内置模块（通过 slot 前缀识别）
# 内置模块不会被 _active_module_slots 禁用
def _is_builtin_slot(slot: str) -> bool:
    return slot.startswith(
        (
            "before_turn.",
            "before_reasoning.",
            "prompt_render.",
            "before_step.",
            "after_step.",
            "after_reasoning.",
            "after_turn.",
        )
    )


# 递归渲染依赖树的每个节点（用 Unicode 树形符号）
def _render_tree_node(
    lines: list[str],
    slot: str,
    children: Mapping[str, list[str]],  # 每个 slot 被哪些模块依赖（反向边）
    slot_map: Mapping[str, SlotModule],
    visited: set[str],
    *,
    prefix: str,    # 当前行的前缀（空格/竖线）
    is_last: bool,  # 当前节点是否是兄弟中的最后一个
) -> None:
    if slot in visited:
        return
    visited.add(slot)
    connector = "└── " if is_last else "├── "  # 最后一个用 └，其他用 ├
    module = slot_map[slot]
    lines.append(f"{prefix}{connector}{_module_label(module)}")
    _append_tree_details(lines, module, prefix=prefix, is_last=is_last)
    child_prefix = prefix + ("    " if is_last else "│   ")  # 子节点缩进
    child_slots = children.get(slot, [])
    for index, child in enumerate(child_slots):
        _render_tree_node(lines, child, children, slot_map, visited,
                          prefix=child_prefix, is_last=index == len(child_slots) - 1)

# 在节点下方追加 requires 和 produces 信息
def _append_tree_details(lines: list[str], module: SlotModule, *, prefix: str, is_last: bool) -> None:
    indent = prefix + ("    " if is_last else "│   ")
    requires = tuple(str(slot) for slot in getattr(module, "requires", ()))
    produces = tuple(str(slot) for slot in getattr(module, "produces", ()))
    if requires:
        lines.append(f"{indent}← requires: {', '.join(requires)}")
    if produces:
        lines.append(f"{indent}→ produces: {', '.join(produces)}")


# Phase 是一个执行阶段，里面包含一条排好序的模块链。
# 泛型参数: I=输入类型, O=输出类型, F=Frame类型
# 例如 Phase[TurnState, BeforeTurnCtx, BeforeTurnFrame]
class Phase(Generic[I, O, F]):
    """一个执行阶段，包含多个按顺序运行的模块"""

    def __init__(
        self,
        modules: Sequence[PhaseModule[F]],  # 所有模块（内置 + 插件），会被拓扑排序
        *,
        frame_factory: Callable[[I], F],    # Frame 工厂函数，把输入包装成 Frame
    ) -> None:
        # 过滤掉依赖不满足的插件模块
        self._modules = _disable_modules_with_missing_module_dependencies(modules)
        self._frame_factory = frame_factory
        # 启动时校验: 检查数据 slot 的依赖闭合性（A 依赖的数据，B 是否产出了）
        self._validate()

    async def run(self, input: I) -> O:
        frame = self._frame_factory(input)          # 1. 创建 frame, 输入放 frame.input
        for module in self._modules:                # 2. 按拓扑排序后的顺序逐个执行模块
            frame = await module.run(frame)          #    ← 每个模块的 run() 在这里被调用
        if frame.output is None:                    # 3. 最后一个模块必须设置 frame.output
            raise RuntimeError("Phase 模块链未产生 output")
        return frame.output                         # 4. 返回最终输出给 Pipeline

    # 校验数据 slot 的依赖闭合性: 每个模块 requires 的数据 slot,
    # 是否有前面的模块 produces 过。只 warning，不中断启动。
    def _validate(self) -> None:
        # 收集所有模块的名字，比如 {"plugin_a", "plugin_b", "plugin_c"}
        module_slots = {
            str(slot)
            for slot in (getattr(module, "slot", None) for module in self._modules)
            if isinstance(slot, str) and slot
        }
        # 记录所有模块已经产出了什么东西
        provided: set[str] = set()
        # 逐个检查每个模块
        for index, module in enumerate(self._modules):
            # 获取这个模块的需求和产出
            requires = tuple(getattr(module, "requires", ()))
            produces = tuple(getattr(module, "produces", ()))
            for raw_slot in requires:
                slot = str(raw_slot)
                # 情况1：需求是另一个模块的slot名字
                if slot in module_slots:
                    if slot != getattr(module, "slot", None) and slot not in provided:
                        logger.warning(
                            "Phase 模块依赖未满足: module=%d name=%s requires=%s",
                            index,
                            module.__class__.__name__,
                            slot,
                        )
                    continue
                # 情况2：需求是其他模块的slot（但不存在）
                if _is_module_slot(slot):
                    logger.warning(
                        "Phase 模块依赖不存在: module=%d name=%s requires=%s",
                        index,
                        module.__class__.__name__,
                        slot,
                    )
                    continue
                # 情况3：需求是普通数据
                if slot not in provided:
                    logger.warning(
                        "Phase slot 未闭合: module=%d name=%s requires=%s",
                        index,
                        module.__class__.__name__,
                        slot,
                    )
            module_slot = getattr(module, "slot", None)
            if isinstance(module_slot, str) and module_slot:
                provided.add(module_slot)
            provided.update(str(slot) for slot in produces)
