import hashlib
import json
import re
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient, models

from nimbusdesk.embeddings import passage_vectors, query_vector
from nimbusdesk.intent import REFERENCE
from nimbusdesk.retrieval_constants import EMBEDDING_SIZE
from nimbusdesk.settings import KNOWLEDGE_PATH, QDRANT_URL

COLLECTION = "knowledge_chunks"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


class KnowledgeIndex:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, timeout=5)
        self.index_version = hashlib.sha256(KNOWLEDGE_PATH.read_bytes()).hexdigest()[:12]
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                collection_name=COLLECTION,
                vectors_config=models.VectorParams(
                    size=EMBEDDING_SIZE, distance=models.Distance.COSINE
                ),
            )

    @staticmethod
    def chunks(text: str) -> list[str]:
        words = text.split()
        if not words:
            return []
        result = []
        offset = 0
        while offset < len(words):
            result.append(" ".join(words[offset : offset + CHUNK_SIZE]))
            offset += CHUNK_SIZE - CHUNK_OVERLAP
        return result

    def index_documents(self, documents: list[dict]) -> int:
        current_by_id = {doc["document_id"]: doc for doc in documents if doc["status"] == "current"}
        points = []
        chunk_metadata = []
        for doc in documents:
            doc_id = doc["document_id"]
            status = "current" if current_by_id.get(doc_id) == doc else "obsolete"
            for index, chunk in enumerate(self.chunks(doc["title"] + "\n" + doc["text"])):
                stable = f"{doc_id}:{doc['version']}:{index}"
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, stable))
                chunk_metadata.append(
                    (
                        point_id,
                        chunk,
                        {
                            "document_id": doc_id,
                            "version": doc["version"],
                            "chunk_id": index,
                            "scope": doc["scope"],
                            "tenant_id": doc.get("tenant_id"),
                            "role": "operator" if doc["scope"] == "operator" else doc.get("role"),
                            "status": status,
                            "index_version": self.index_version,
                            "text": chunk,
                            "title": doc["title"],
                            "source_kind": doc.get("source_kind", "manual"),
                            "references": [match.upper() for match in REFERENCE.findall(chunk)],
                        },
                    )
                )
        vectors = passage_vectors([chunk for _, chunk, _ in chunk_metadata]) if chunk_metadata else []
        for (point_id, _, payload), vector in zip(chunk_metadata, vectors, strict=True):
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )
        if points:
            existing, _ = self.client.scroll(
                collection_name=COLLECTION, limit=10000, with_payload=False, with_vectors=False
            )
            if existing:
                self.client.set_payload(
                    collection_name=COLLECTION,
                    payload={"status": "obsolete"},
                    points=[point.id for point in existing],
                    wait=True,
                )
            self.client.upsert(collection_name=COLLECTION, points=points, wait=True)
        return len(points)

    def seed(self) -> int:
        documents = [
            json.loads(line)
            for line in KNOWLEDGE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return self.index_documents(documents)

    def search(self, query: str, user: dict, top_k: int = 5, strategy: str = "dense") -> list[dict]:
        user_filter = models.Filter(
            must=[models.FieldCondition(key="status", match=models.MatchValue(value="current"))],
            should=[
                models.FieldCondition(key="scope", match=models.MatchValue(value="public")),
                models.Filter(
                    must=[
                        models.FieldCondition(key="scope", match=models.MatchValue(value="tenant")),
                        models.FieldCondition(
                            key="tenant_id", match=models.MatchValue(value=user["tenant_id"])
                        ),
                    ]
                ),
                models.Filter(
                    must=[
                        models.FieldCondition(key="scope", match=models.MatchValue(value="operator")),
                        models.FieldCondition(
                            key="tenant_id", match=models.MatchValue(value=user["tenant_id"])
                        ),
                        models.FieldCondition(
                            key="role", match=models.MatchValue(value="operator")
                        ),
                    ]
                )
                if user["role"] == "operator"
                else models.FieldCondition(
                    key="scope", match=models.MatchValue(value="__not_operator__")
                ),
            ],
        )
        references = [match.upper() for match in REFERENCE.findall(query)]
        if references:
            user_filter.must.append(models.FieldCondition(
                key="references", match=models.MatchAny(any=references),
            ))
        results = self.client.search(
            collection_name=COLLECTION,
            query_vector=query_vector(query),
            query_filter=user_filter,
            limit=max(top_k, top_k * 3 if strategy == "hybrid" else top_k),
        )
        items = []
        terms = set(re.findall(r"\w+", query.lower()))
        for hit in results:
            payload = hit.payload or {}
            text = payload["text"]
            lexical = len(terms.intersection(re.findall(r"\w+", text.lower()))) / max(len(terms), 1)
            score = float(hit.score)
            if strategy == "hybrid":
                score = 0.75 * score + 0.25 * lexical
            items.append(
                {
                    "document_id": payload["document_id"],
                    "version": payload["version"],
                    "chunk_id": payload["chunk_id"],
                    "title": payload["title"],
                    "scope": payload["scope"],
                    "source_kind": payload.get("source_kind", "manual"),
                    "text": text,
                    "score": round(score, 6),
                    "vector_score": round(float(hit.score), 6),
                    "lexical_score": round(lexical, 6),
                    "index_version": payload["index_version"],
                }
            )
        items.sort(key=lambda item: item["score"], reverse=True)
        return items[:top_k]


def chunk_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def get_knowledge_index() -> KnowledgeIndex:
    return KnowledgeIndex()
