from tools.knowledge_search import (
    knowledge_search,
)


def main():

    print("=" * 80)
    print("TOOL NAME")
    print("=" * 80)

    print(knowledge_search.name)

    print("\n")
    print("=" * 80)
    print("TOOL DESCRIPTION")
    print("=" * 80)

    print(knowledge_search.description)

    print("\n")
    print("=" * 80)
    print("TOOL INPUT SCHEMA")
    print("=" * 80)

    print(knowledge_search.args_schema)

    print("\n")
    print("=" * 80)
    print("TOOL INVOKE")
    print("=" * 80)

    result = knowledge_search.invoke(
        {"query": "What are the dining features of CloudLux?"}
    )

    print("\n")
    print("=" * 80)
    print("RESULT")
    print("=" * 80)

    print(result)


if __name__ == "__main__":
    main()
