"""业务策略的确定性判定。

提示词是概率性的，表达"应该"；这里表达"必须"。
凡是影响写操作是否发生的规则，都放在这一层，并配测试。
"""

# 动词 + 名词同时出现才算"显式建单"，避免"这个工单进度怎么样"这类误命中
_TICKET_VERBS = ("登记", "建", "开", "提", "报", "提交", "创建", "发起")
_TICKET_NOUNS = ("工单", "问题单", "投诉单")


def wants_ticket(text: str) -> bool:
    """用户是否明确要求登记一条工单。"""
    return any(v in text for v in _TICKET_VERBS) and any(
        n in text for n in _TICKET_NOUNS
    )
