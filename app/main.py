"""FastAPI service exposing /api/health, /api/vision, and /api/search."""

from __future__ import annotations

import os
from dataclasses import asdict
from functools import lru_cache
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.bedrock_vision import BedrockVisionAnalyzer, BedrockVisionError
from app.schema import VisionRequest
from app.telemetry import TelemetryEmitter
from app.vector_store import SyntheticInventoryVectorStore

app = FastAPI(title="LociVision AWS Bedrock Backend", version="0.2.0")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    category: str | None = None
    items: list[dict[str, Any]] = Field(default_factory=list)


@lru_cache(maxsize=1)
def get_analyzer() -> BedrockVisionAnalyzer:
    emit_aws = os.getenv("ENABLE_CLOUDWATCH_EMIT", "1") == "1"
    telemetry = TelemetryEmitter(emit_aws=emit_aws)
    return BedrockVisionAnalyzer(telemetry=telemetry)


@lru_cache(maxsize=1)
def get_vector_store() -> SyntheticInventoryVectorStore:
    return SyntheticInventoryVectorStore()


@app.get("/api/health")
def health() -> dict[str, Any]:
    analyzer = get_analyzer()
    return {
        "ok": True,
        "provider": "aws-bedrock",
        "region": analyzer.region_name,
        "model_id": analyzer.model_id,
        "guardrail_configured": bool(analyzer.guardrail_id),
        "observability_namespace": analyzer.telemetry.namespace,
    }


@app.post("/api/vision")
def vision_endpoint(req: VisionRequest) -> Any:
    analyzer = get_analyzer()
    try:
        return analyzer.analyze(req)
    except BedrockVisionError as exc:
        return JSONResponse(
            status_code=exc.status,
            content={
                "error": exc.detail,
                "reason": exc.reason,
                "draft_only": True,
                "human_review_required": True,
            },
        )


@app.post("/api/search")
def search_endpoint(req: SearchRequest) -> dict[str, Any]:
    store = get_vector_store()
    if req.items:
        store.index_items(req.items)
    hits = store.search(req.query, top_k=req.top_k, category=req.category)
    return {
        "query": req.query,
        "top_k": req.top_k,
        "hits": [asdict(hit) for hit in hits],
    }
