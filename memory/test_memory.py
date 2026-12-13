from memory.extractor import extract_memories


def main():

    test_messages = [
        "以后请用中文回答我，代码优先给 Python。",
        "我是一名 Android 开发，目前正在学习 LangChain。",
        "CloudLux 有什么饮料？",
        "以后回答技术问题时，希望你多解释一些原理。",
    ]

    for index, message in enumerate(
        test_messages,
        start=1,
    ):
        print()
        print("=" * 80)
        print(f"测试 {index}")
        print("=" * 80)

        print("用户：")
        print(message)

        result = extract_memories(message)

        print()
        print("提取结果：")

        for memory in result.memories:
            print(f"[{memory.type}] " f"{memory.content}")


if __name__ == "__main__":
    main()
