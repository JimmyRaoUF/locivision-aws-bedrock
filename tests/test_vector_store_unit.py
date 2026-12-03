"""Offline unit tests for in-memory Qdrant + sentence-transformers semantic Top-K search."""

from __future__ import annotations

import math
import sys
import types
from typing import Sequence

from app.vector_store import SentenceTransformerEmbedder, SyntheticInventoryVectorStore


class _DeterministicConceptEmbedder:
    """Offline dense encoder projecting synthetic inventory concepts into a 5D unit sphere."""

    vector_size = 5
    _CONCEPTS = (
        ("drill", "tool", "wrench", "screwdriver", "hammer", "电钻", "工具"),
        ("battery", "batteries", "aa", "aaa", "cell", "power", "电池"),
        ("first", "aid", "bandage", "medical", "kit", "急救"),
        ("tape", "measure", "ruler", "measuring", "卷尺"),
        ("usb", "charger", "cable", "adapter", "充电"),
    )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            raw = [float(sum(1 for kw in group if kw in lower)) for group in self._CONCEPTS]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors


SYNTHETIC_ITEMS = [
    {
        "id": "it-drill",
        "name_zh": "无绳电钻",
        "name_en": "ACME 18V cordless drill",
        "aliases": ["power tool", "电钻"],
        "category": "tools",
        "brand": "ACME",
        "landmark_name_en": "Garage Rack",
    },
    {
        "id": "it-batteries",
        "name_zh": "五号电池",
        "name_en": "AA alkaline batteries 24-pack",
        "aliases": ["aa batteries", "power cell", "电池"],
        "category": "batteries",
        "brand": "VoltDemo",
        "landmark_name_en": "Hallway Drawer",
    },
    {
        "id": "it-first-aid",
        "name_zh": "急救箱",
        "name_en": "First aid medical kit",
        "aliases": ["bandage", "first aid", "急救"],
        "category": "medicine_health",
        "brand": None,
        "landmark_name_en": "Garage Rack",
    },
    {
        "id": "it-tape-measure",
        "name_zh": "卷尺",
        "name_en": "Tape measure 25 ft",
        "aliases": ["measuring tape", "ruler", "尺子"],
        "category": "tools",
        "brand": "Stanley",
        "landmark_name_en": "Workbench",
    },
    {
        "id": "it-usb-charger",
        "name_zh": "USB-C 充电器",
        "name_en": "USB-C wall charger",
        "aliases": ["adapter", "cable", "充电"],
        "category": "electronics",
        "brand": None,
        "landmark_name_en": "Entry Console",
    },
]


def test_qdrant_in_memory_topk_and_category_filter() -> None:
    store = SyntheticInventoryVectorStore(embedder=_DeterministicConceptEmbedder())
    count = store.index_items(SYNTHETIC_ITEMS)
    assert count == 5

    battery_hits = store.search("need AA battery power cell", top_k=2)
    assert len(battery_hits) == 2
    assert battery_hits[0].item_id == "it-batteries"
    assert battery_hits[0].score >= battery_hits[1].score

    tools_only = store.search("measuring ruler or power tool", top_k=3, category="tools")
    assert len(tools_only) == 2
    assert all(hit.category == "tools" for hit in tools_only)


def test_sentence_transformer_embedder_integrates_with_qdrant(monkeypatch) -> None:
    encode_calls: list[dict] = []

    class _FakeST:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def get_sentence_embedding_dimension(self) -> int:
            return 5

        def encode(self, texts: list[str], normalize_embeddings: bool = True):
            encode_calls.append({"texts": texts, "normalize_embeddings": normalize_embeddings})
            return _DeterministicConceptEmbedder().embed(texts)

    fake_module = types.SimpleNamespace(SentenceTransformer=_FakeST)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    store = SyntheticInventoryVectorStore(embedder=embedder)
    store.index_items(SYNTHETIC_ITEMS)
    hits = store.search("cordless drill tool", top_k=1)

    assert len(hits) == 1
    assert hits[0].item_id == "it-drill"
    assert encode_calls[0]["normalize_embeddings"] is True


def test_fastapi_search_endpoint_uses_qdrant_store(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from app import main as fastapi_main

    store = SyntheticInventoryVectorStore(embedder=_DeterministicConceptEmbedder())
    monkeypatch.setattr(fastapi_main, "get_vector_store", lambda: store)

    client = TestClient(fastapi_main.app)
    res = client.post(
        "/api/search",
        json={
            "query": "where is the USB cable charger",
            "top_k": 2,
            "items": SYNTHETIC_ITEMS,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["hits"][0]["item_id"] == "it-usb-charger"
