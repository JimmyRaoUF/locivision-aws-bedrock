"""In-memory Qdrant + sentence-transformers semantic Top-K item retrieval."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class TextEmbedder(Protocol):
    """Protocol for dense text encoders returning normalized float vectors."""

    @property
    def vector_size(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Lazy wrapper around Hugging Face `sentence-transformers`."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL_ID", DEFAULT_EMBEDDING_MODEL)
        self._model: Any = None
        self._dim: int | None = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def vector_size(self) -> int:
        if self._dim is None:
            dim = self._load().get_sentence_embedding_dimension()
            if dim is None:
                raise RuntimeError(f"Could not determine embedding dimension for {self.model_name}")
            self._dim = int(dim)
        return self._dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(list(texts), normalize_embeddings=True)
        return [list(map(float, row)) for row in vectors]


@dataclass(frozen=True, slots=True)
class InventorySearchHit:
    item_id: str
    score: float
    name_zh: str
    name_en: str
    category: str
    landmark_name_en: str


def _item_to_document(item: dict[str, Any]) -> str:
    aliases = " ".join(str(a) for a in item.get("aliases", []) if a)
    parts = [
        str(item.get("name_zh", "")),
        str(item.get("name_en", "")),
        str(item.get("category", "")),
        str(item.get("brand") or ""),
        str(item.get("model") or ""),
        str(item.get("ocr_text") or ""),
        str(item.get("landmark_name_en", "")),
        aliases,
    ]
    return " | ".join(p for p in parts if p)


class SyntheticInventoryVectorStore:
    """In-memory Qdrant Top-K semantic search over synthetic LociVision inventory items."""

    def __init__(
        self,
        *,
        embedder: TextEmbedder | None = None,
        collection_name: str = "locivision_synthetic_items",
        client: QdrantClient | None = None,
    ) -> None:
        self.embedder: TextEmbedder = embedder or SentenceTransformerEmbedder()
        self.collection_name = collection_name
        self.client = client or QdrantClient(":memory:")
        self._collection_ready = False

    def _ensure_collection(self) -> None:
        if self._collection_ready:
            return
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.embedder.vector_size,
                    distance=qmodels.Distance.COSINE,
                ),
            )
        self._collection_ready = True

    def index_items(self, items: Sequence[dict[str, Any]]) -> int:
        """Encode and upsert synthetic inventory items into in-memory Qdrant."""
        if not items:
            return 0
        self._ensure_collection()
        docs = [_item_to_document(item) for item in items]
        vectors = self.embedder.embed(docs)
        points = [
            qmodels.PointStruct(
                id=idx + 1,
                vector=vec,
                payload={
                    "item_id": str(item.get("id", f"item-{idx + 1}")),
                    "name_zh": str(item.get("name_zh", "")),
                    "name_en": str(item.get("name_en", "")),
                    "category": str(item.get("category", "other")),
                    "landmark_name_en": str(item.get("landmark_name_en", "")),
                },
            )
            for idx, (item, vec) in enumerate(zip(items, vectors, strict=True))
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        category: str | None = None,
    ) -> list[InventorySearchHit]:
        """Run Top-K cosine similarity search in Qdrant with optional category filter."""
        if not query.strip() or not self._collection_ready:
            return []
        query_vec = self.embedder.embed([query])[0]
        query_filter = None
        if category:
            query_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="category",
                        match=qmodels.MatchValue(value=category),
                    )
                ]
            )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=max(1, top_k),
            query_filter=query_filter,
            with_payload=True,
        )
        hits: list[InventorySearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                InventorySearchHit(
                    item_id=str(payload.get("item_id", "")),
                    score=float(point.score),
                    name_zh=str(payload.get("name_zh", "")),
                    name_en=str(payload.get("name_en", "")),
                    category=str(payload.get("category", "")),
                    landmark_name_en=str(payload.get("landmark_name_en", "")),
                )
            )
        return hits
