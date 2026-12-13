from services.rag_service import RAGService


def main():

    query = "What are the dining features of CloudLux?"

    service = RAGService()

    result = service.answer(query, tenant_id="demo")

    print("=" * 80)
    print("RAG ANSWER")
    print("=" * 80)

    print(result["answer"])

    print("\n")
    print("=" * 80)
    print("CITATION IDS")
    print("=" * 80)

    print(result["citation_ids"])

    print("\n")
    print("=" * 80)
    print("CITATIONS")
    print("=" * 80)

    for citation in result["citations"]:

        print(f"\n[{citation['index']}] " f"{citation['file_name']}")

        print(f"Knowledge: " f"{citation['knowledge_id']}")

        print(f"Document: " f"{citation['document_id']}")

        print(f"Chunk: " f"{citation['chunk_id']}")


if __name__ == "__main__":
    main()
