"""8.3 脱敏验收：既要挡住敏感信息，也不能误伤业务数字。"""

from observability.redact import redact_obj, redact_text

CASES = [
    ("手机号", "联系我 13812345678 谢谢", "13812345678", "138****5678"),
    ("手机紧贴中文", "手机号13812345678请回电", "13812345678", "138****5678"),
    (
        "身份证",
        "证件 110101199003071234 已核验",
        "110101199003071234",
        "110101********1234",
    ),
    ("邮箱", "发到 zhang.san@example.com", "zhang.san@example.com", "z***@example.com"),
    ("sk key", "key=sk-abcdef1234567890abcd", "sk-abcdef1234567890abcd", "sk-abcd***"),
    (
        "bearer",
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9",
        "eyJhbGciOiJIUzI1NiJ9",
        "***",
    ),
    ("kv secret", 'api_key="abcdef123456"', "abcdef123456", "***"),
    ("url token", "https://x.com/a?token=abc123def", "abc123def", "***"),
]

SAFE = [
    "TCK-20261210-781EF1",
    "A380 有 500-575 个座位",
    "飞行 11h 00m，限额 32 kg",
    "均 tokens 7457.6，延迟 8511ms",
    "2026-12-10 22:35:37",
]


def main() -> None:
    failed = 0

    for name, raw, secret, expect in CASES:
        out = redact_text(raw)
        ok = secret not in out and expect in out
        print(f"[{'PASS' if ok else 'FAIL'}] {name:12} {out}")
        failed += 0 if ok else 1

    for raw in SAFE:
        out = redact_text(raw)
        ok = out == raw
        print(f"[{'PASS' if ok else 'FAIL'}] 不误伤 {out}")
        failed += 0 if ok else 1

    # 幂等：打码后再跑一次必须不变
    once = redact_text("13812345678 / a@b.com / sk-abcdef1234567890")
    twice = redact_text(once)
    ok = once == twice
    print(f"[{'PASS' if ok else 'FAIL'}] 幂等  {once}")
    failed += 0 if ok else 1

    # 递归
    obj = {"phone": "13812345678", "nested": [{"mail": "a@b.com"}], "n": 3}
    out = redact_obj(obj)
    ok = "13812345678" not in str(out) and out["n"] == 3
    print(f"[{'PASS' if ok else 'FAIL'}] 递归  {out}")
    failed += 0 if ok else 1

    if failed:
        raise SystemExit(f"{failed} 项失败")
    print("\n全部通过")


if __name__ == "__main__":
    main()
