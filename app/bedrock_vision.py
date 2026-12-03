"""Amazon Bedrock Converse + Guardrails vision analyzer mirroring worker/src/vision.js."""

from __future__ import annotations

import base64
import binascii
import json
import os
import time
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

from app.schema import (
    BEDROCK_IMAGE_FORMATS,
    SYSTEM_PROMPT,
    VISION_SCHEMA,
    VISION_TOOL_NAME,
    ImagePayload,
    VisionRequest,
    build_user_instructions,
)
from app.telemetry import TelemetryEmitter, VisionTelemetryEvent, estimate_cost_usd

DEFAULT_MODEL_ID = "us.anthropic.claude-sonnet-4-6"
DEFAULT_FALLBACK_MODEL_ID = "global.anthropic.claude-haiku-4-5-20251001-v1:0"

RETRYABLE_ERROR_CODES = frozenset(
    {
        "ResourceNotFoundException",
        "ModelNotReadyException",
        "ThrottlingException",
        "ServiceUnavailableException",
    }
)


class BedrockVisionError(Exception):
    """Typed HTTP-mapped error matching the Cloudflare Worker VisionCallError contract."""

    def __init__(self, status: int, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.reason = reason
        self.detail = detail


def _decode_image_block(img: ImagePayload) -> dict[str, Any]:
    try:
        raw_bytes = base64.b64decode(img.data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BedrockVisionError(400, "invalid_image", "Image payload is not valid base64") from exc
    if not raw_bytes:
        raise BedrockVisionError(400, "invalid_image", "Image payload decoded to empty bytes")
    return {
        "image": {
            "format": BEDROCK_IMAGE_FORMATS[img.media_type],
            "source": {"bytes": raw_bytes},
        }
    }


def build_converse_kwargs(
    req: VisionRequest,
    *,
    model_id: str,
    guardrail_id: str | None = None,
    guardrail_version: str = "1",
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Build boto3 bedrock-runtime.converse() arguments for LociVision sweep or dual mode."""
    content: list[dict[str, Any]] = []
    if req.mode == "dual" and req.closeup is not None:
        content.append({"text": "Image 1 (close-up):"})
        content.append(_decode_image_block(req.closeup))
        content.append({"text": "Image 2 (context, gridded):"})
    else:
        content.append({"text": "Image 1 (gridded):"})

    content.append(_decode_image_block(req.image))
    content.append({"text": build_user_instructions(req)})

    kwargs: dict[str, Any] = {
        "modelId": model_id,
        "system": [{"text": SYSTEM_PROMPT}],
        "messages": [{"role": "user", "content": content}],
        "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0.0},
        "toolConfig": {
            "tools": [
                {
                    "toolSpec": {
                        "name": VISION_TOOL_NAME,
                        "description": "Submit a structured draft inventory record for human review.",
                        "inputSchema": {"json": VISION_SCHEMA},
                    }
                }
            ],
            "toolChoice": {"tool": {"name": VISION_TOOL_NAME}},
        },
    }

    if guardrail_id:
        kwargs["guardrailConfig"] = {
            "guardrailIdentifier": guardrail_id,
            "guardrailVersion": guardrail_version,
            "trace": "enabled",
        }

    return kwargs


def _extract_structured_payload(response: dict[str, Any]) -> dict[str, Any]:
    """Extract schema-compliant JSON from Bedrock Converse toolUse or fallback text block."""
    message = response.get("output", {}).get("message", {})
    blocks = message.get("content", [])
    for block in blocks:
        tool_use = block.get("toolUse")
        if tool_use and tool_use.get("name") == VISION_TOOL_NAME:
            payload = tool_use.get("input")
            if isinstance(payload, dict):
                return payload
    for block in blocks:
        text = block.get("text")
        if isinstance(text, str) and text.strip():
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise BedrockVisionError(502, "invalid_output", "Bedrock returned malformed JSON") from exc
            if isinstance(parsed, dict):
                return parsed
    raise BedrockVisionError(502, "invalid_output", "Bedrock returned no structured toolUse or text output")


class BedrockVisionAnalyzer:
    """Enterprise vision analyzer powered by Amazon Bedrock Converse, Guardrails, and CloudWatch."""

    def __init__(
        self,
        *,
        region_name: str | None = None,
        model_id: str | None = None,
        fallback_model_id: str | None = None,
        guardrail_id: str | None = None,
        guardrail_version: str | None = None,
        runtime_client: Any = None,
        telemetry: TelemetryEmitter | None = None,
    ) -> None:
        self.region_name = region_name or os.getenv("AWS_REGION", "us-east-1")
        self.model_id = model_id or os.getenv("BEDROCK_MODEL_ID", DEFAULT_MODEL_ID)
        self.fallback_model_id = fallback_model_id or os.getenv("BEDROCK_FALLBACK_MODEL_ID", DEFAULT_FALLBACK_MODEL_ID)
        self.guardrail_id = (
            guardrail_id if guardrail_id is not None else os.getenv("BEDROCK_GUARDRAIL_ID", "").strip() or None
        )
        self.guardrail_version = guardrail_version or os.getenv("BEDROCK_GUARDRAIL_VERSION", "1")
        self._client = runtime_client
        self.telemetry = telemetry or TelemetryEmitter(region_name=self.region_name, emit_aws=False)

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = boto3.client("bedrock-runtime", region_name=self.region_name)
        return self._client

    def _model_candidates(self) -> list[str]:
        candidates = [self.model_id]
        if self.fallback_model_id and self.fallback_model_id != self.model_id:
            candidates.append(self.fallback_model_id)
        return candidates

    def analyze(self, req: VisionRequest) -> dict[str, Any]:
        """Run vision inference with optional Guardrails and emit CloudWatch telemetry."""
        started = time.monotonic()
        client = self._get_client()
        candidates = self._model_candidates()

        last_exc: Exception | None = None
        used_model = candidates[0]
        response: dict[str, Any] | None = None

        for idx, candidate in enumerate(candidates):
            used_model = candidate
            kwargs = build_converse_kwargs(
                req,
                model_id=candidate,
                guardrail_id=self.guardrail_id,
                guardrail_version=self.guardrail_version,
            )
            try:
                response = client.converse(**kwargs)
                break
            except NoCredentialsError as exc:
                self._emit_error(used_model, req.mode, started, "no_credentials")
                raise BedrockVisionError(503, "no_credentials", "AWS credentials are not configured") from exc
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "ClientError")
                last_exc = exc
                if code == "AccessDeniedException":
                    self._emit_error(used_model, req.mode, started, "access_denied")
                    raise BedrockVisionError(503, "access_denied", f"Bedrock access denied: {code}") from exc
                if code in RETRYABLE_ERROR_CODES and idx + 1 < len(candidates):
                    continue
                self._emit_error(used_model, req.mode, started, f"bedrock_{code}")
                raise BedrockVisionError(502, "api_error", f"Bedrock ClientError: {code}") from exc
            except BotoCoreError as exc:
                self._emit_error(used_model, req.mode, started, "botocore_error")
                raise BedrockVisionError(502, "api_error", f"Bedrock connection error: {exc}") from exc

        if response is None:
            self._emit_error(used_model, req.mode, started, "api_error")
            raise BedrockVisionError(502, "api_error", f"Bedrock call failed: {last_exc}")

        elapsed_ms = int((time.monotonic() - started) * 1000)
        usage = response.get("usage", {})
        input_tokens = int(usage.get("inputTokens", 0))
        output_tokens = int(usage.get("outputTokens", 0))
        bedrock_latency_ms = int(response.get("metrics", {}).get("latencyMs", elapsed_ms))
        stop_reason = str(response.get("stopReason", ""))
        cost_usd = estimate_cost_usd(used_model, input_tokens, output_tokens)

        if stop_reason in {"guardrail_intervened", "content_filtered"}:
            self.telemetry.emit(
                VisionTelemetryEvent(
                    model_id=used_model,
                    mode=req.mode,
                    status="blocked",
                    elapsed_ms=elapsed_ms,
                    bedrock_latency_ms=bedrock_latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=cost_usd,
                    guardrail_intervened=True,
                    error_reason=stop_reason,
                )
            )
            raise BedrockVisionError(
                422,
                stop_reason,
                f"Amazon Bedrock halted inference ({stop_reason}); draft was not produced",
            )

        parsed = _extract_structured_payload(response)
        telemetry_status = self.telemetry.emit(
            VisionTelemetryEvent(
                model_id=used_model,
                mode=req.mode,
                status="ok",
                elapsed_ms=elapsed_ms,
                bedrock_latency_ms=bedrock_latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                estimated_cost_usd=cost_usd,
                guardrail_intervened=False,
            )
        )

        return {
            "provider": "aws-bedrock",
            "model": used_model,
            "draft_only": True,
            "human_review_required": True,
            "guardrail_applied": bool(self.guardrail_id),
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "estimated_cost_usd": cost_usd,
            },
            "elapsed_ms": elapsed_ms,
            "bedrock_latency_ms": bedrock_latency_ms,
            "telemetry": telemetry_status,
            "scene_summary_zh": parsed.get("scene_summary_zh", "") if isinstance(parsed.get("scene_summary_zh"), str) else "",
            "scene_summary_en": parsed.get("scene_summary_en", "") if isinstance(parsed.get("scene_summary_en"), str) else "",
            "items": parsed.get("items", []) if isinstance(parsed.get("items"), list) else [],
            "existing_items": parsed.get("existing_items", []) if isinstance(parsed.get("existing_items"), list) else [],
        }

    def apply_text_guardrail(self, text: str, *, source: str = "INPUT") -> dict[str, Any]:
        """Evaluate text directly against the configured Bedrock Guardrail (e.g., PII redaction)."""
        if not self.guardrail_id:
            raise BedrockVisionError(503, "no_guardrail", "BEDROCK_GUARDRAIL_ID is not configured")
        res = self._get_client().apply_guardrail(
            guardrailIdentifier=self.guardrail_id,
            guardrailVersion=self.guardrail_version,
            source=source,
            content=[{"text": {"text": text}}],
        )
        action = res.get("action", "NONE")
        outputs = [item.get("text", "") for item in res.get("outputs", []) if "text" in item]
        return {
            "action": action,
            "intervened": action == "GUARDRAIL_INTERVENED",
            "outputs": outputs,
            "assessments": res.get("assessments", []),
        }

    def _emit_error(self, model_id: str, mode: str, started: float, reason: str) -> None:
        self.telemetry.emit(
            VisionTelemetryEvent(
                model_id=model_id,
                mode=mode,
                status="error",
                elapsed_ms=int((time.monotonic() - started) * 1000),
                bedrock_latency_ms=0,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                guardrail_intervened=False,
                error_reason=reason,
            )
        )
