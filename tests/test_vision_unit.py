"""Offline unit tests using botocore.stub.Stubber and FastAPI TestClient."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pytest
from botocore.stub import ANY, Stubber
from fastapi.testclient import TestClient

from app import main as fastapi_main
from app.bedrock_vision import BedrockVisionAnalyzer, BedrockVisionError, build_converse_kwargs
from app.schema import VISION_TOOL_NAME, VisionRequest
from app.telemetry import TelemetryEmitter, VisionTelemetryEvent, estimate_cost_usd

FIXTURE_PNG = Path(__file__).resolve().parent / "fixtures" / "synthetic_shelf_grid.png"


def _sample_base64_png() -> str:
    return base64.b64encode(FIXTURE_PNG.read_bytes()).decode("ascii")


def _sample_request(*, mode: str = "sweep") -> VisionRequest:
    b64 = _sample_base64_png()
    payload: dict = {
        "mode": mode,
        "image": {"media_type": "image/png", "data": b64},
        "image_width": 800,
        "image_height": 600,
        "landmark": {
            "id": "lm-garage-1",
            "name_zh": "车库货架",
            "name_en": "Garage Rack",
            "floor_name": "一楼",
        },
        "existing": [
            {
                "name_zh": "急救箱",
                "name_en": "First Aid Kit",
                "status": "active",
                "grid_cells": ["C1", "D2"],
                "spatial_relation_zh": "上层右侧",
            }
        ],
        "note": "Synthetic demo check",
    }
    if mode == "dual":
        payload["closeup"] = {"media_type": "image/png", "data": b64}
    return VisionRequest.model_validate(payload)


def _sample_structured_output() -> dict:
    return {
        "scene_summary_zh": "合成测试车库货架上的工具箱、急救箱与电池盒",
        "scene_summary_en": "Synthetic garage shelf with drill case, first aid kit, and battery box.",
        "items": [
            {
                "name_zh": "电钻工具箱",
                "name_en": "ACME 18V Drill Case",
                "aliases": ["电钻", "drill", "toolbox", "18V"],
                "category": "tools",
                "brand": "ACME",
                "model": "18V",
                "ocr_text": "ACME 18V DRILL",
                "visual_features": "Blue rectangular case",
                "quantity": "1",
                "grid_cells": ["A1", "B2"],
                "bbox_px": {"x0": 70, "y0": 85, "x1": 290, "y1": 198},
                "spatial_relation_zh": "上层左侧",
                "spatial_relation_en": "Top shelf left",
                "container_path": ["Garage Rack"],
                "layer": "top",
                "occluded": False,
                "confidence": "high",
                "matches_existing_item_id": None,
                "is_target": False,
            }
        ],
        "existing_items": [
            {
                "item_id": "E1",
                "visibility": "visible",
                "reason_zh": "右上层可见",
                "reason_en": "Visible on top right shelf",
                "grid_cells": ["C1", "D2"],
            }
        ],
    }


def _converse_success_response() -> dict:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_001",
                            "name": VISION_TOOL_NAME,
                            "input": _sample_structured_output(),
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 1200, "outputTokens": 240, "totalTokens": 1440},
        "metrics": {"latencyMs": 950},
    }


def test_rejects_data_url_prefix_matching_worker_contract() -> None:
    with pytest.raises(ValueError, match="data: URL prefix"):
        VisionRequest.model_validate(
            {
                "mode": "sweep",
                "image": {"media_type": "image/png", "data": "data:image/png;base64,AQID"},
                "image_width": 800,
                "image_height": 600,
                "landmark": {"id": "lm-1", "name_zh": "货架", "name_en": "Shelf"},
            }
        )


def test_build_converse_kwargs_dual_and_guardrail_config() -> None:
    req = _sample_request(mode="dual")
    kwargs = build_converse_kwargs(
        req,
        model_id="us.anthropic.claude-sonnet-4-6",
        guardrail_id="gr-test-123",
        guardrail_version="1",
    )
    user_blocks = kwargs["messages"][0]["content"]
    image_blocks = [b for b in user_blocks if "image" in b]
    assert len(image_blocks) == 2
    assert image_blocks[0]["image"]["format"] == "png"
    assert kwargs["toolConfig"]["toolChoice"] == {"tool": {"name": VISION_TOOL_NAME}}
    assert kwargs["guardrailConfig"] == {
        "guardrailIdentifier": "gr-test-123",
        "guardrailVersion": "1",
        "trace": "enabled",
    }


def test_analyze_success_with_botocore_stubber_and_cloudwatch_telemetry() -> None:
    rt = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")
    logs = boto3.client("logs", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")
    cw = boto3.client("cloudwatch", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")

    rt_stub = Stubber(rt)
    logs_stub = Stubber(logs)
    cw_stub = Stubber(cw)

    rt_stub.add_response(
        "converse",
        _converse_success_response(),
        {
            "modelId": "us.anthropic.claude-sonnet-4-6",
            "system": ANY,
            "messages": ANY,
            "inferenceConfig": ANY,
            "toolConfig": ANY,
            "guardrailConfig": {"guardrailIdentifier": "gr-demo", "guardrailVersion": "1", "trace": "enabled"},
        },
    )
    logs_stub.add_response("create_log_group", {}, {"logGroupName": "/locivision/bedrock-vision"})
    logs_stub.add_response(
        "create_log_stream",
        {},
        {"logGroupName": "/locivision/bedrock-vision", "logStreamName": "api-vision"},
    )
    logs_stub.add_response(
        "put_log_events",
        {"nextSequenceToken": "seq-1"},
        {"logGroupName": "/locivision/bedrock-vision", "logStreamName": "api-vision", "logEvents": ANY},
    )
    cw_stub.add_response(
        "put_metric_data",
        {},
        {"Namespace": "LociVision/Bedrock", "MetricData": ANY},
    )

    telemetry = TelemetryEmitter(emit_aws=True, logs_client=logs, cw_client=cw)
    analyzer = BedrockVisionAnalyzer(
        guardrail_id="gr-demo",
        guardrail_version="1",
        runtime_client=rt,
        telemetry=telemetry,
    )

    with rt_stub, logs_stub, cw_stub:
        result = analyzer.analyze(_sample_request())

    assert result["provider"] == "aws-bedrock"
    assert result["draft_only"] is True
    assert result["human_review_required"] is True
    assert result["guardrail_applied"] is True
    assert result["usage"]["input_tokens"] == 1200
    assert result["usage"]["output_tokens"] == 240
    assert result["usage"]["estimated_cost_usd"] == estimate_cost_usd("sonnet", 1200, 240)
    assert result["telemetry"] == {"logs_sent": True, "metrics_sent": True}
    assert result["items"][0]["ocr_text"] == "ACME 18V DRILL"
    assert len(telemetry.events) == 1
    assert telemetry.events[0].status == "ok"


def test_analyze_falls_back_on_retryable_model_error() -> None:
    rt = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")
    stub = Stubber(rt)
    stub.add_client_error("converse", service_error_code="ModelNotReadyException", service_message="Not ready")
    stub.add_response("converse", _converse_success_response())

    analyzer = BedrockVisionAnalyzer(
        model_id="primary-model",
        fallback_model_id="fallback-model",
        runtime_client=rt,
    )
    with stub:
        result = analyzer.analyze(_sample_request())

    assert result["model"] == "fallback-model"
    assert len(result["items"]) == 1


def test_analyze_halts_with_422_when_guardrail_intervenes() -> None:
    rt = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")
    stub = Stubber(rt)
    stub.add_response(
        "converse",
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "Blocked by policy"}]}},
            "stopReason": "guardrail_intervened",
            "usage": {"inputTokens": 400, "outputTokens": 12, "totalTokens": 412},
            "metrics": {"latencyMs": 120},
        },
    )

    telemetry = TelemetryEmitter(emit_aws=False)
    analyzer = BedrockVisionAnalyzer(guardrail_id="gr-demo", runtime_client=rt, telemetry=telemetry)

    with stub, pytest.raises(BedrockVisionError) as exc_info:
        analyzer.analyze(_sample_request())

    assert exc_info.value.status == 422
    assert exc_info.value.reason == "guardrail_intervened"
    assert telemetry.events[-1].guardrail_intervened is True
    assert telemetry.events[-1].status == "blocked"


def test_apply_text_guardrail_pii_redaction_stub() -> None:
    rt = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")
    stub = Stubber(rt)
    stub.add_response(
        "apply_guardrail",
        {
            "usage": {
                "topicPolicyUnits": 0,
                "contentPolicyUnits": 1,
                "wordPolicyUnits": 0,
                "sensitiveInformationPolicyUnits": 1,
                "sensitiveInformationPolicyFreeUnits": 0,
                "contextualGroundingPolicyUnits": 0,
            },
            "action": "GUARDRAIL_INTERVENED",
            "outputs": [{"text": "Contact {EMAIL} at {PHONE}"}],
            "assessments": [
                {
                    "sensitiveInformationPolicy": {
                        "piiEntities": [
                            {"match": "test@example.com", "type": "EMAIL", "action": "ANONYMIZE"},
                        ],
                        "regexes": [],
                    }
                }
            ],
        },
        {
            "guardrailIdentifier": "gr-demo",
            "guardrailVersion": "1",
            "source": "INPUT",
            "content": [{"text": {"text": "Contact test@example.com at 555-019-9999"}}],
        },
    )
    analyzer = BedrockVisionAnalyzer(guardrail_id="gr-demo", guardrail_version="1", runtime_client=rt)
    with stub:
        res = analyzer.apply_text_guardrail("Contact test@example.com at 555-019-9999")

    assert res["intervened"] is True
    assert res["outputs"] == ["Contact {EMAIL} at {PHONE}"]


def test_fastapi_health_and_vision_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    rt = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")
    stub = Stubber(rt)
    stub.add_response("converse", _converse_success_response())

    analyzer = BedrockVisionAnalyzer(guardrail_id="gr-demo", runtime_client=rt, telemetry=TelemetryEmitter(emit_aws=False))
    monkeypatch.setattr(fastapi_main, "get_analyzer", lambda: analyzer)

    client = TestClient(fastapi_main.app)
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["guardrail_configured"] is True

    req_dict = json.loads(_sample_request().model_dump_json())
    with stub:
        vision_res = client.post("/api/vision", json=req_dict)
    assert vision_res.status_code == 200
    body = vision_res.json()
    assert body["draft_only"] is True
    assert body["items"][0]["name_en"] == "ACME 18V Drill Case"
