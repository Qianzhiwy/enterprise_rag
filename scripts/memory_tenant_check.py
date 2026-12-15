"""长期记忆租户隔离验收：demo/alice 与 acme/alice 必须互不可见。"""

import uuid
from datetime import datetime, timezone

from memory.vector_store import (
    insert_memory,
    search_memories,
    list_memories,
    delete_memory,
)

MARK = f"TENANT-CHECK-{uuid.uuid4().hex[:8]}"
MID = uuid.uuid4()
NOW = datetime.now(timezone.utc)
results = []


def check(name, expect, got):
    ok = expect == got
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<28} expect={expect} got={got}")


# 1. 写入 demo/alice
insert_memory(
    memory_id=MID,
    tenant_id="demo",
    user_id="alice",
    memory_type="other",
    content=MARK,
    created_at=NOW,
    updated_at=NOW,
)

# 2. demo/alice 能检索到
hits = search_memories(tenant_id="demo", user_id="alice", query=MARK, top_k=5)
check("同租户检索命中", True, any(h["content"] == MARK for h in hits))

# 3. acme/alice 检索不到
hits = search_memories(tenant_id="acme", user_id="alice", query=MARK, top_k=5)
check("跨租户检索隔离", True, all(h["content"] != MARK for h in hits))

# 4. acme/alice 列表为空（排除该租户原有数据影响，只看 MARK）
rows = list_memories(tenant_id="acme", user_id="alice")
check("跨租户列表隔离", False, any(r["content"] == MARK for r in rows))

# 5. 跨租户删除失败
try:
    delete_memory(memory_id=MID, tenant_id="acme", user_id="alice")
    check("跨租户删除被拒", True, False)
except ValueError:
    check("跨租户删除被拒", True, True)

# 6. 本租户删除成功，之后查不到
delete_memory(memory_id=MID, tenant_id="demo", user_id="alice")
hits = search_memories(tenant_id="demo", user_id="alice", query=MARK, top_k=5)
check("删除后不再命中", True, all(h["content"] != MARK for h in hits))

print(f"\n{sum(results)}/{len(results)} 通过")
raise SystemExit(0 if all(results) else 1)
