"""
进程内轻量指标：调用量、失败量、token、延迟分位。

P0 不引入 Prometheus（那是 P2 的事），先用进程内聚合把「指标」这条链路
跑通，后续换成 prometheus_client 时只要替换这一个类的内部实现即可。
"""

from collections import deque
from dataclasses import dataclass, field
import math
import threading


def percentile(values, p: float) -> float:
    """
    最近秩法（nearest-rank）求分位数。

        rank  = ceil(p / 100 * n)
        index = rank - 1

    例：n=100 时 p95 → ceil(95)=95 → 取升序第 95 个（下标 94）。

    为什么用 nearest-rank 而不是线性插值：
        语义直观、可以手算验证（塞 1..100 进去，p50 必须是 50），
        排查问题时不必怀疑"是不是统计算法本身有问题"。
    """
    if not values:
        return 0.0

    ordered = sorted(values)
    n = len(ordered)
    idx = math.ceil(p / 100 * n) - 1
    return ordered[min(n - 1, max(0, idx))]


@dataclass
class Series:
    calls: int = 0
    errors: int = 0
    degraded: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latencies: deque[int] = field(default_factory=lambda: deque(maxlen=1000))

    def summary(self, pcts=(50, 95)) -> dict:
        return {
            "calls": self.calls,
            "errors": self.errors,
            "degraded": self.degraded,
            "error_rate": round(self.errors / self.calls, 4) if self.calls else 0.0,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 6),
            **{f"latency_p{p}_ms": percentile(self.latencies, p) for p in pcts},
        }


class Metrics:

    def __init__(self, max_samples: int = 1000) -> None:
        self._series: dict[str, Series] = {}
        self._lock = threading.Lock()
        self.max_samples = max_samples

    def get(self, key: str) -> Series:
        series = self._series.get(key)
        if series is None:
            series = Series(latencies=deque(maxlen=self.max_samples))
            self._series[key] = series
        return series

    def record(
        self,
        key,
        *,
        latency_ms: int,
        ok: bool = True,
        degraded: bool = False,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        with self._lock:
            s = self.get(key)
            s.calls += 1
            if not ok:
                s.errors += 1
            if degraded:
                s.degraded += 1
            s.tokens_in += tokens_in
            s.tokens_out += tokens_out
            s.cost_usd += cost_usd
            s.latencies.append(latency_ms)

    def snapshot(self) -> dict:
        with self._lock:
            return {key: s.summary() for key, s in self._series.items()}

    def reset(self) -> None:
        with self._lock:
            self._series.clear()


# 全局单例：网关、工具层共用一份指标
DEFAULT_METRICS = Metrics()

if __name__ == "__main__":
    import json

    # 1) 分位数：最容易被怀疑的地方，先用确定性数据钉死
    sample = Series(latencies=deque(range(1, 101), maxlen=1000))
    assert percentile(sample.latencies, 50) == 50
    assert percentile(sample.latencies, 95) == 95

    # 2) 窗口有界：写 15 次、窗口 10，只保留最近 10 个
    m = Metrics(max_samples=10)
    for i in range(1, 16):
        m.record("demo", latency_ms=i)
    stats = m.snapshot()["demo"]
    assert stats["calls"] == 15  # 计数不受窗口影响
    assert len(m._series["demo"].latencies) == 10  # 但样本被裁到 10 个
    assert stats["latency_p95_ms"] == 15

    # 3) 并发不丢数：4 线程 × 250 次，必须恰好 1000
    concurrent = Metrics()

    def worker() -> None:
        for _ in range(250):
            concurrent.record("llm:main", latency_ms=10)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert concurrent.snapshot()["llm:main"]["calls"] == 1000

    # 4) 可序列化：snapshot 必须能直接进 JSON / HTTP 响应
    json.dumps(concurrent.snapshot(), ensure_ascii=False)
    print("ALL PASS")
