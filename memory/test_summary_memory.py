# from langchain_core.messages import (
#     HumanMessage,
#     AIMessage,
# )

# from memory.context import build_memory_context


# def main():

#     messages = [
#         HumanMessage(content="CloudLux 有什么餐饮服务？"),
#         AIMessage(content="CloudLux 提供多种餐饮服务。"),
#         HumanMessage(content="它有什么饮料？"),
#         AIMessage(content="CloudLux 提供多种饮料。"),
#         HumanMessage(content="它有什么休息室？"),
#         AIMessage(content="CloudLux 提供头等舱休息室服务。"),
#         HumanMessage(content="Airbus A350 有什么特点？"),
#         AIMessage(content="Airbus A350 是一款宽体远程客机。"),
#         HumanMessage(content="那它的商务舱呢？"),
#         AIMessage(content="Airbus A350 的商务舱提供平躺座椅。"),
#     ]

#     memory = build_memory_context(
#         messages,
#         max_turns=2,
#     )

#     print("=" * 80)
#     print("SUMMARY")
#     print("=" * 80)

#     print(memory["summary"])

#     print()
#     print("=" * 80)
#     print("RECENT MESSAGES")
#     print("=" * 80)

#     for message in memory["recent_messages"]:
#         print(
#             message.type,
#             ":",
#             message.content,
#         )


# if __name__ == "__main__":
#     main()
