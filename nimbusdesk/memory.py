import uuid
from functools import lru_cache

from qdrant_client import QdrantClient, models

from nimbusdesk import db
from nimbusdesk.embeddings import passage_vector, query_vector
from nimbusdesk.retrieval_constants import EMBEDDING_SIZE
from nimbusdesk.settings import QDRANT_URL

COLLECTION = "user_memories"


class UserMemory:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, timeout=5)
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                collection_name=COLLECTION,
                vectors_config=models.VectorParams(
                    size=EMBEDDING_SIZE, distance=models.Distance.COSINE
                ),
            )

    def save(self, user: dict, text: str, memory_id: str | None = None) -> str:
        memory_uuid = uuid.UUID(memory_id) if memory_id else uuid.uuid4()
        with db.connection() as conn:
            row = conn.execute(
                "SELECT version,user_id,deleted_at FROM memories WHERE memory_id=%s",
                (memory_uuid,),
            ).fetchone()
            if row and row["user_id"] != user["user_id"]:
                raise PermissionError("Memory belongs to another user")
            if row and row["deleted_at"] is not None:
                raise ValueError("Deleted memory cannot be restored; create a new memory instead")
            version = row["version"] + 1 if row else 1
            conn.execute(
                """INSERT INTO memories(memory_id,user_id,tenant_id,text,version,deleted_at)
                   VALUES (%s,%s,%s,%s,%s,NULL)
                   ON CONFLICT(memory_id) DO UPDATE SET text=EXCLUDED.text,
                     version=EXCLUDED.version,deleted_at=NULL,updated_at=now()
                   WHERE memories.user_id=EXCLUDED.user_id""",
                (memory_uuid, user["user_id"], user["tenant_id"], text, version),
            )
        self.client.upsert(
            collection_name=COLLECTION,
            points=[
                models.PointStruct(
                    id=str(memory_uuid),
                    vector=passage_vector(text),
                    payload={"user_id": user["user_id"], "tenant_id": user["tenant_id"]},
                )
            ],
            wait=True,
        )
        return str(memory_uuid)

    def delete(self, user: dict, memory_id: str) -> bool:
        with db.connection() as conn:
            result = conn.execute(
                """UPDATE memories SET deleted_at=now(),version=version+1,updated_at=now()
                   WHERE memory_id=%s AND user_id=%s AND deleted_at IS NULL""",
                (uuid.UUID(memory_id), user["user_id"]),
            )
        if result.rowcount:
            self.client.set_payload(
                collection_name=COLLECTION,
                payload={"deleted": True},
                points=[memory_id],
                wait=True,
            )
            return True
        return False

    def clear(self, user: dict) -> int:
        with db.connection() as conn:
            rows = conn.execute(
                """UPDATE memories SET deleted_at=now(),version=version+1,updated_at=now()
                   WHERE user_id=%s AND deleted_at IS NULL RETURNING memory_id""",
                (user["user_id"],),
            ).fetchall()
        if rows:
            self.client.set_payload(
                collection_name=COLLECTION,
                payload={"deleted": True},
                points=[str(row["memory_id"]) for row in rows],
                wait=True,
            )
        return len(rows)

    def search(self, user: dict, query: str, top_k: int = 5) -> list[dict]:
        hits = self.client.search(
            collection_name=COLLECTION,
            query_vector=query_vector(query),
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id", match=models.MatchValue(value=user["user_id"])
                    ),
                    models.FieldCondition(
                        key="tenant_id", match=models.MatchValue(value=user["tenant_id"])
                    ),
                ],
                must_not=[
                    models.FieldCondition(key="deleted", match=models.MatchValue(value=True))
                ],
            ),
            limit=top_k * 3,
        )
        ids = [uuid.UUID(str(hit.id)) for hit in hits]
        if not ids:
            return []
        with db.connection() as conn:
            current = conn.execute(
                """SELECT memory_id,text,version FROM memories
                   WHERE user_id=%s AND tenant_id=%s AND deleted_at IS NULL
                   AND memory_id=ANY(%s)""",
                (user["user_id"], user["tenant_id"], ids),
            ).fetchall()
        by_id = {str(row["memory_id"]): row for row in current}
        return [
            {
                "memory_id": str(hit.id),
                "text": by_id[str(hit.id)]["text"],
                "version": by_id[str(hit.id)]["version"],
                "score": float(hit.score),
            }
            for hit in hits
            if str(hit.id) in by_id
        ][:top_k]

    def rebuild(self):
        with db.connection() as conn:
            rows = conn.execute(
                "SELECT memory_id,user_id,tenant_id,text FROM memories WHERE deleted_at IS NULL"
            ).fetchall()
        self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=EMBEDDING_SIZE, distance=models.Distance.COSINE
            ),
        )
        if rows:
            self.client.upsert(
                collection_name=COLLECTION,
                points=[
                    models.PointStruct(
                        id=str(row["memory_id"]),
                        vector=passage_vector(row["text"]),
                        payload={"user_id": row["user_id"], "tenant_id": row["tenant_id"]},
                    )
                    for row in rows
                ],
                wait=True,
            )


@lru_cache(maxsize=1)
def get_user_memory() -> UserMemory:
    return UserMemory()
