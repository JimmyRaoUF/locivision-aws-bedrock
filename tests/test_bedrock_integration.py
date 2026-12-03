"""Live AWS Bedrock, Guardrails, and CloudWatch verification tests.

Run manually only after `aws configure` and FTU enablement:
    RUN_AWS_INTEGRATION=1 .venv/bin/pytest -m integration -v
"""

from __future__ import annotations

import base64
import os
from pathlib import Path

import pytest

from app.bedrock_vision import BedrockVisionAnalyzer
from app.schema import VisionRequest
from app.telemetry import TelemetryEmitter

FIXTURE_PNG = Path(__file__).resolve().parent / "fixtures" / "synthetic_shelf_grid.png"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_AWS_INTEGRATION") != "1",
        reason="Set RUN_AWS_INTEGRATION=1 with valid AWS credentials to run live Bedrock tests.",
    ),
]


def test_live_bedrock_converse_and_cloudwatch_telemetry() -> None:
    b64 = base64.b64encode(FIXTURE_PNG.read_bytes()).decode("ascii")
    req = VisionRequest.model_validate(
        {
            "mode": "sweep",
            "image": {"media_type": "image/png", "data": b64},
            "image_width": 800,
            "image_height": 600,
            "landmark": {
                "id": "lm-synthetic-shelf",
                "name_zh": "合成测试货架",
                "name_en": "Synthetic Test Rack",
                "floor_name": "Demo",
            },
            "existing": [],
            "note": "Live AWS Bedrock integration verification with synthetic image",
        }
    )

    telemetry = TelemetryEmitter(emit_aws=True)
    analyzer = BedrockVisionAnalyzer(telemetry=telemetry)
    result = analyzer.analyze(req)

    assert result["provider"] == "aws-bedrock"
    assert result["draft_only"] is True
    assert result["usage"]["input_tokens"] > 0
    assert result["usage"]["output_tokens"] > 0
    assert len(result["items"]) >= 1
    assert result["telemetry"]["logs_sent"] is True
    assert result["telemetry"]["metrics_sent"] is True


def test_live_bedrock_guardrail_pii_anonymization() -> None:
    guardrail_id = os.getenv("BEDROCK_GUARDRAIL_ID", "").strip()
    if not guardrail_id:
        pytest.skip("BEDROCK_GUARDRAIL_ID must be set to verify live Guardrail PII policy.")

    analyzer = BedrockVisionAnalyzer(guardrail_id=guardrail_id)
    masked = analyzer.apply_text_guardrail(
        "Synthetic contact: jane.doe@example.com or 404-555-0199",
        source="OUTPUT",
    )
    assert masked["intervened"] is True
    joined = " ".join(masked["outputs"])
    assert "jane.doe@example.com" not in joined
    assert "{EMAIL}" in joined
    assert "{PHONE}" in joined

    blocked = analyzer.apply_text_guardrail("Synthetic SSN 123-45-6789", source="INPUT")
    assert blocked["intervened"] is True
