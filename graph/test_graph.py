from graph.workflow import create_workflow


def main():

    graph = create_workflow()

    config = {"configurable": {"thread_id": "memory-test-001"}}

    result = graph.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "以后请用中文回答我。",
                }
            ],
            "user_id": "user-001",
        },  # type: ignore
        config=config,  # type: ignore
    )

    print("答案：")
    print(result["answer"])

    # ===================================================

    # config = {"configurable": {"thread_id": "cloudway-sliding-window-002"}}

    # questions = [
    #     "CloudLux 有什么餐饮服务？",
    #     "它有什么饮料？",
    #     "它有什么休息室？",
    #     "Airbus A350 有什么特点？",
    #     "那它的商务舱呢？",
    #     "那它的经济舱呢？",
    # ]

    # for index, question in enumerate(questions, start=1):

    #     print()
    #     print("=" * 80)
    #     print(f"第 {index} 轮")
    #     print("=" * 80)

    #     result = graph.invoke(
    #         {
    #             "messages": [
    #                 {
    #                     "role": "user",
    #                     "content": question,
    #                 }
    #             ],
    #             "user_id": "user-001",
    #         },  # type: ignore
    #         config=config,  # type: ignore
    #     )

    #     print("问题：", question)
    #     print("摘要：", result.get("summary"))
    #     print("摘要覆盖消息数：", result.get("summary_message_count"))
    #     print("改写：", result["rewritten_query"])
    #     print("答案：", result["answer"])

    # ===================================================

    # result1 = graph.invoke(
    #     {
    #         "messages": [
    #             {
    #                 "role": "user",
    #                 "content": "CloudLux 有什么餐饮服务？",
    #             }
    #         ],
    #         "rewritten_query": "",
    #         "route": "normal",
    #         "answer": "",
    #         "citations": [],
    #     },  # type: ignore
    #     config=config,  # type: ignore
    # )

    # result2 = graph.invoke(
    #     {
    #         "messages": [
    #             {
    #                 "role": "user",
    #                 "content": " CloudLux 有什么餐饮服务？",
    #             }
    #         ],
    #     },  # type: ignore
    #     config=config,  # type: ignore
    # )

    # print("=" * 80)
    # print("FIRST")
    # print("=" * 80)

    # print(result1["rewritten_query"])
    # print(result1["answer"])

    # print("=" * 80)
    # print("SECOND")
    # print("=" * 80)

    # print(result2["rewritten_query"])
    # print(result2["answer"])

    # print("=" * 80)
    # print("MESSAGES")
    # print("=" * 80)

    # for message in result2["messages"]:
    #     print(f"{message.type}: " f"{message.content}")

    # # =============不同thread_id=================

    # config_a = {"configurable": {"thread_id": "cloudway-demo-A"}}

    # config_b = {"configurable": {"thread_id": "cloudway-demo-B"}}

    # result_a1 = graph.invoke(
    #     {
    #         "messages": [
    #             {
    #                 "role": "user",
    #                 "content": "CloudLux 有什么餐饮服务？",
    #             }
    #         ],
    #         "rewritten_query": "",
    #         "route": "normal",
    #         "answer": "",
    #         "citations": [],
    #     },  # type: ignore
    #     config=config_a,  # type: ignore
    # )

    # print("Thread A 第一次：")
    # print(result_a1["rewritten_query"])

    # # ==============================
    # # Thread B
    # # ==============================

    # result_b1 = graph.invoke(
    #     {
    #         "messages": [
    #             {
    #                 "role": "user",
    #                 "content": "那它有什么饮料？",
    #             }
    #         ],
    #         "rewritten_query": "",
    #         "route": "normal",
    #         "answer": "",
    #         "citations": [],
    #     },  # type: ignore
    #     config=config_b,  # type: ignore
    # )
    # print("Thread B 第一次：")
    # print(result_b1["rewritten_query"])


if __name__ == "__main__":
    main()
