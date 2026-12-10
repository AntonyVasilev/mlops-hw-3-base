import uuid
from functools import lru_cache

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from nimbusdesk import db
from nimbusdesk.embeddings import passage_vector, query_vector
from nimbusdesk.retrieval_constants import EMBEDDING_SIZE
from nimbusdesk.settings import QDRANT_URL

COLLECTION = "user_memories"


class UserMemory:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, timeout=5)

    def _ensure_collection(self):
        if not self.client.collection_exists(COLLECTION):
            try:
                self.client.create_collection(
                    collection_name=COLLECTION,
                    vectors_config=models.VectorParams(
                        size=EMBEDDING_SIZE, distance=models.Distance.COSINE,
                    ),
                )
            except UnexpectedResponse:
                if not self.client.collection_exists(COLLECTION):
                    raise

    def _index(self, rows: list[dict]):
        self._ensure_collection()
        if rows:
            self.client.upsert(
                collection_name=COLLECTION,
                points=[
                    models.PointStruct(
                        id=str(row["vector_id"]),
                        vector=passage_vector(row["text"]),
                        payload={"user_id": row["user_id"], "tenant_id": row["tenant_id"]},
                    )
                    for row in rows
                ],
                wait=True,
            )

    def save(self, user: dict, text: str, memory_id: str | None = None) -> str:
        owner = (user["user_id"], user["tenant_id"])
        memory_uuid = uuid.UUID(memory_id) if memory_id is not None else uuid.uuid4()
        vector_id = uuid.uuid4()
        with db.connection() as conn:
            if memory_id is None:
                conn.execute(
                    """INSERT INTO memories(memory_id,user_id,tenant_id,text,version,vector_id)
                       VALUES (%s,%s,%s,%s,1,%s)""",
                    (memory_uuid, *owner, text, vector_id),
                )
            else:
                changed = conn.execute(
                    """UPDATE memories SET text=%s,vector_id=%s,version=version+1,updated_at=now()
                       WHERE memory_id=%s AND user_id=%s AND tenant_id=%s AND deleted_at IS NULL""",
                    (text, vector_id, memory_uuid, *owner),
                )
                if not changed.rowcount:
                    raise PermissionError("Memory not found")
                db.advance_memory_revision(conn, user)

        self._index([{**user, "vector_id": vector_id, "text": text}])
        return str(memory_uuid)

    def delete(self, user: dict, memory_id: str) -> bool:
        with db.connection() as conn:
            result = conn.execute(
                """UPDATE memories SET deleted_at=now(),version=version+1,updated_at=now()
                   WHERE memory_id=%s AND user_id=%s AND tenant_id=%s AND deleted_at IS NULL""",
                (uuid.UUID(memory_id), user["user_id"], user["tenant_id"]),
            )
            if result.rowcount:
                db.advance_memory_revision(conn, user)
            return result.rowcount == 1

    def clear(self, user: dict) -> int:
        with db.connection() as conn:
            result = conn.execute(
                """UPDATE memories SET deleted_at=now(),version=version+1,updated_at=now()
                   WHERE user_id=%s AND tenant_id=%s AND deleted_at IS NULL""",
                (user["user_id"], user["tenant_id"]),
            )
            if result.rowcount:
                db.advance_memory_revision(conn, user)
            return result.rowcount

    def search(self, user: dict, query: str, top_k: int = 5) -> list[dict]:
        owner = (user["user_id"], user["tenant_id"])
        with db.connection() as conn:
            active = conn.execute(
                """SELECT coalesce(vector_id,memory_id) AS vector_id FROM memories
                   WHERE user_id=%s AND tenant_id=%s AND deleted_at IS NULL""",
                owner,
            ).fetchall()
        if not active:
            return []
        hits = self.client.search(
            collection_name=COLLECTION,
            query_vector=query_vector(query),
            query_filter=models.Filter(
                must=[models.HasIdCondition(has_id=[str(row["vector_id"]) for row in active])],
            ),
            limit=top_k,
        )
        with db.connection() as conn:
            current = conn.execute(
                """SELECT memory_id,text,version,coalesce(vector_id,memory_id) AS vector_id
                   FROM memories WHERE user_id=%s AND tenant_id=%s AND deleted_at IS NULL
                   AND coalesce(vector_id,memory_id)=ANY(%s)""",
                (*owner, [uuid.UUID(str(hit.id)) for hit in hits]),
            ).fetchall()
        by_id = {str(row["vector_id"]): row for row in current}
        return [
            {
                "memory_id": str(by_id[str(hit.id)]["memory_id"]),
                "text": by_id[str(hit.id)]["text"],
                "version": by_id[str(hit.id)]["version"],
                "score": float(hit.score),
            }
            for hit in hits if str(hit.id) in by_id
        ]

    def rebuild(self):
        with db.connection() as conn:
            rows = conn.execute(
                """SELECT coalesce(vector_id,memory_id) AS vector_id,user_id,tenant_id,text
                   FROM memories WHERE deleted_at IS NULL"""
            ).fetchall()
        self._index(rows)


@lru_cache(maxsize=1)
def get_user_memory() -> UserMemory:
    return UserMemory()
