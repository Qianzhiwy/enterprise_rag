from langchain_core.messages import AnyMessage

SUMMARY_TRIGGER_MESSAGES = 12
RECENT_TURNS = 2


def split_messages(
    messages: list[AnyMessage],
    max_turns: int = RECENT_TURNS,
) -> tuple[
    list[AnyMessage],
    list[AnyMessage],
]:

    human_indexes = [
        index for index, message in enumerate(messages) if message.type == "human"
    ]

    if len(human_indexes) <= max_turns:
        return [], messages

    start_index = human_indexes[-max_turns]

    old_messages = messages[:start_index]
    recent_messages = messages[start_index:]

    return old_messages, recent_messages


def should_update_summary(
    messages: list[AnyMessage],
    summary_message_count: int,
    trigger_messages: int = SUMMARY_TRIGGER_MESSAGES,
) -> bool:

    old_message_count = len(messages) - summary_message_count

    return old_message_count >= trigger_messages
