import os
from functools import lru_cache

from fastembed import TextEmbedding

from nimbusdesk.retrieval_constants import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def embedding_model() -> TextEmbedding:
    return TextEmbedding(
        model_name=EMBEDDING_MODEL,
        threads=1,
        local_files_only=os.getenv("EMBEDDINGS_OFFLINE", "").lower() == "true",
    )


def passage_vector(text: str) -> list[float]:
    return passage_vectors([text])[0]


def passage_vectors(texts: list[str]) -> list[list[float]]:
    return [vector.tolist() for vector in embedding_model().embed(texts, batch_size=64)]


def query_vector(text: str) -> list[float]:
    model = embedding_model()
    query_embed = getattr(model, "query_embed", None)
    if query_embed:
        return next(query_embed(text)).tolist()
    return passage_vector(text)
