import atexit
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.rows import DictRow
from functools import lru_cache

from config import POSTGRES_CHECKPOINT_CONNECTION


@lru_cache(maxsize=1)
def _build_pool() -> ConnectionPool[Connection[DictRow]]:
    pool = ConnectionPool[Connection[DictRow]](
        conninfo=POSTGRES_CHECKPOINT_CONNECTION,
        max_size=10,
        kwargs={"autocommit": True},
    )
    # 进程退出时主动关池：否则靠 __del__ 回收，会等满 5 秒并打一堆 WARNING
    atexit.register(pool.close)
    return pool


def create_checkpointer():
    pool = _build_pool()

    checkpointer = PostgresSaver(pool)

    checkpointer.setup()

    return checkpointer
