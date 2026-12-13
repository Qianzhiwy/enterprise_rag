import json
from services.rag_service import RAGService

ev = RAGService().retrieve_evidence(
    "How long is the travel time for a flight from Mumbai to Sydney with CloudWay 24?",
    tenant_id="demo",
)
n = len(json.dumps(ev, ensure_ascii=False, default=str))
print("status:", ev["status"])
print("payload:", n, "字   超过 12000:", n > 12000)
print("含 11h 00m:", "11h 00m" in ev["context"])
print("citations:", len(ev["citations"]))
