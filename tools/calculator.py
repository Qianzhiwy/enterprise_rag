import ast
import operator

from langchain.tools import tool

_MAX_EXPR_LEN = 200
_MAX_ABS_RESULT = 1e12
_MAX_EXPONENT = 10

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval(node: ast.AST) -> float:
    """只对白名单节点求值。绝不用 eval()。"""

    if isinstance(node, ast.Expression):
        return _eval(node.body)

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("表达式只允许数字字面量")
        return value

    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval(node.left)
        right = _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"指数不能超过 {_MAX_EXPONENT}")
        return _BIN_OPS[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))

    raise ValueError("表达式只支持数字、+ - * / // % ** 和括号")


@tool
def calculator(expression: str) -> dict:
    """计算一个算术表达式，例如 "(1200 - 350) * 0.8"。

    用于票价、折扣、差额、百分比、人数乘单价等需要精确结果的场景。
    不要用它做单位换算之外的语义推理，也不要传带变量的表达式。

    只支持数字、+ - * / // % ** 与括号。
    """
    expr = (expression or "").strip()

    if not expr:
        return {"status": "error", "message": "expression 不能为空"}
    if len(expr) > _MAX_EXPR_LEN:
        return {
            "status": "error",
            "message": f"表达式过长（上限 {_MAX_EXPR_LEN} 字符）",
        }

    try:
        value = _eval(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        return {"status": "error", "message": "除数为 0"}
    except SyntaxError:
        return {"status": "error", "message": f"无法解析表达式：{expr}"}
    except Exception as exc:
        return {"status": "error", "message": str(exc)[:200]}

    if isinstance(value, float) and abs(value) > _MAX_ABS_RESULT:
        return {"status": "error", "message": "结果超出允许范围"}
    if isinstance(value, float) and value.is_integer():
        value = int(value)

    return {"status": "ok", "expression": expr, "result": value}
