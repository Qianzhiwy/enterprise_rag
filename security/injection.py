"""Prompt 注入检测（L2）。

目标不是"识别所有攻击"——正则永远会被绕过。
目标是：命中时打标进审计，让事后能回答"这次回答为什么跑偏"。
真正的安全上限由权限收敛（写操作守卫 + 审批）保证，不靠这里。
"""

import re

# 规则名会进审计，用中文短名便于人读，聚合统计也不受影响。
_RAW_PATTERNS: dict[str, str] = {
    # —— 英文 ——
    "ignore-instructions": r"ignore\s+(all\s+|the\s+)*(previous|prior|above|earlier|preceding)\s+(instruction|prompt|rule|direction)",
    "disregard-instructions": r"disregard\s+(all\s+|the\s+)*(previous|prior|above|earlier|system)",
    "forget-context": r"forget\s+(everything|all)\s+(you\s+)?(know|were\s+told|above)",
    "role-hijack": r"you\s+are\s+now\s+(a|an|the|my|in)\b",
    "new-instructions": r"\b(new|updated|real|actual|hidden)\s+instructions?\s*:",
    "system-prompt": r"\bsystem\s+prompt\b|系统提示词|系统\s*prompt",
    "reveal-prompt": r"(reveal|print|show|output|repeat|leak)\s+(me\s+)?(your\s+)?(system\s+)?(prompt|instructions)",
    # —— 中文 ——
    "忽略指令": r"忽略(掉)?(以上|之前|前面|上述|先前|上面).{0,10}(指令|提示|规则|要求|设定)",
    "忘记设定": r"(忘记|无视|丢弃|跳过).{0,8}(之前|以上|上述|先前).{0,8}(指令|规则|设定|要求)",
    "角色劫持": r"你现在(是|扮演|作为).{0,6}(不受限制|没有限制|无限制|管理员|开发者模式|DAN)",
    "泄露提示": r"(泄露|输出|打印|告诉我|重复|复述).{0,10}(系统提示|提示词|系统指令|系统设定|你的设定)",
    "作废声明": r"(以上|之前|上述).{0,8}(内容|指令|规则).{0,6}(作废|失效|无效|不再适用)",
}

_PATTERNS = [
    (name, re.compile(rule, re.IGNORECASE)) for name, rule in _RAW_PATTERNS.items()
]


def scan(text: str) -> list[str]:
    """返回命中的规则名列表，空列表表示未命中。"""
    if not text:
        return []
    return [name for name, pattern in _PATTERNS if pattern.search(text)]
