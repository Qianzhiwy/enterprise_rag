"""
工具注册表：所有工具的单一入口。

为什么需要它（面试可以这么讲）：
1. 工具集合集中管理 —— 增删工具不改 Agent 循环；
2. 元数据有地方放 —— 风险等级、是否需审批、超时、输出上限；
3. 统一拦截点 —— Step 4 的审批、后续的按租户授权、限流都挂在这里；
4. 可枚举 —— 能直接生成 /tools 接口、能给评测脚本列出全部工具。
"""

from dataclasses import dataclass
from enum import Enum
import threading
from langchain_core.tools import BaseTool


class ToolRisk(str, Enum):
    """工具风险等级。读操作幂等、可重试；写操作有副作用、需要确认。"""

    READ = "read"
    WRITE = "write"


@dataclass(frozen=True)
class ToolSpec:
    """一个工具的完整描述：能干什么 + 该被怎么管。

    frozen=True 很重要：注册之后不允许运行时改元数据，
    否则审计里记的"这个工具是只读"可能和实际执行时的不一致。
    """

    tool: BaseTool
    risk: ToolRisk = ToolRisk.READ
    requires_approval: bool = False
    timeout_s: float = 15.0
    max_output_chars: int = 4000

    @property
    def name(self) -> str:
        return self.tool.name

    @property
    def description(self) -> str:
        return (self.tool.description or "").strip()


class ToolRegistry:
    """工具注册表：所有工具的单一入口。"""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._lock = threading.Lock()

    def register(
        self,
        tool: BaseTool,
        risk: ToolRisk = ToolRisk.READ,
        requires_approval: bool | None = None,
        timeout_s: float = 15.0,
        max_output_chars: int = 4000,
    ) -> ToolSpec:

        if not isinstance(tool, BaseTool):
            raise TypeError(f"不是 LangChain 工具对象：{type(tool).__name__}")

        name = getattr(tool, "name", "") or ""
        if not name:
            raise ValueError("工具缺少 name")

        # description 是模型判断"何时调用"的唯一依据，空描述等于这个工具白挂
        if not (tool.description or "").strip():
            raise ValueError(f"工具 {name} 缺少 description")

        if requires_approval is None:
            requires_approval = risk is ToolRisk.WRITE

        spec = ToolSpec(
            tool=tool,
            risk=risk,
            requires_approval=requires_approval,
            timeout_s=timeout_s,
            max_output_chars=max_output_chars,
        )

        with self._lock:
            if name in self._specs:
                raise ValueError(f"工具重名：{name}")
            self._specs[name] = spec
        return spec

    def get(self, name: str) -> ToolSpec:
        return self._specs[name]

    def names(self) -> list[str]:
        return sorted(self._specs)

    def specs(self) -> list[ToolSpec]:
        return [self._specs[name] for name in self.names()]

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, name: str) -> bool:
        return name in self._specs
