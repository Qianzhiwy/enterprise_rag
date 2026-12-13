from datetime import datetime
from zoneinfo import ZoneInfo

from langchain.tools import tool

_WEEKDAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


@tool
def get_current_time(timezone: str = "Asia/Shanghai"):
    """获取指定时区的当前日期与时间。

    当问题涉及"今天""现在""本周""距某个日期还有几天""什么时候到期"等
    与当前时间有关的判断时使用。

    timezone 使用 IANA 时区名，例如 Asia/Shanghai、UTC、America/New_York。
    不确定用户所在地时使用默认值 Asia/Shanghai。
    """
    name = (timezone or "Asia/Shanghai").strip()

    try:
        tz = ZoneInfo(name)
    except Exception:
        raise ValueError(f"无效的时区名: {name}")

    now = datetime.now(tz=tz)
    return {
        "status": "ok",
        "timezone": name,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": _WEEKDAYS[now.weekday()],
        "iso": now.isoformat(timespec="seconds"),
    }
