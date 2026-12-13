from typing import Literal


def route_query(
    state: dict,
) -> Literal[
    "normal",
    "knowledge",
]:

    return state["route"]
