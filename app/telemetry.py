"""CloudWatch Logs and Metrics observability helper for Bedrock vision calls."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)

# Reference USD per 1M tokens for observability cost estimation (override per deployment).
DEFAULT_PRICE_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    "sonnet": (3.00, 15.00),
    "haiku": (0.80, 4.00),
    "opus": (15.00, 75.00),
}


def estimate_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD inference cost from token counts for operational monitoring."""
    lower = model_id.lower()
    in_rate, out_rate = DEFAULT_PRICE_PER_1M_TOKENS["sonnet"]
    for family, rates in DEFAULT_PRICE_PER_1M_TOKENS.items():
        if family in lower:
            in_rate, out_rate = rates
            break
    cost = (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000
    return round(cost, 6)


@dataclass(slots=True)
class VisionTelemetryEvent:
    model_id: str
    mode: str
    status: str
    elapsed_ms: int
    bedrock_latency_ms: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    guardrail_intervened: bool
    error_reason: str | None = None


class TelemetryEmitter:
    """Publishes structured logs to CloudWatch Logs and latency/cost metrics to CloudWatch."""

    def __init__(
        self,
        *,
        region_name: str | None = None,
        namespace: str | None = None,
        log_group: str | None = None,
        log_stream: str = "api-vision",
        emit_aws: bool = False,
        logs_client: Any = None,
        cw_client: Any = None,
    ) -> None:
        self.region_name = region_name or os.getenv("AWS_REGION", "us-east-1")
        self.namespace = namespace or os.getenv("CLOUDWATCH_NAMESPACE", "LociVision/Bedrock")
        self.log_group = log_group or os.getenv("CLOUDWATCH_LOG_GROUP", "/locivision/bedrock-vision")
        self.log_stream = log_stream
        self.emit_aws = emit_aws
        self._logs = logs_client
        self._cw = cw_client
        self._stream_initialized = False
        self.events: list[VisionTelemetryEvent] = []

    def _get_logs_client(self) -> Any:
        if self._logs is None:
            self._logs = boto3.client("logs", region_name=self.region_name)
        return self._logs

    def _get_cw_client(self) -> Any:
        if self._cw is None:
            self._cw = boto3.client("cloudwatch", region_name=self.region_name)
        return self._cw

    def _ensure_log_stream(self) -> None:
        if self._stream_initialized:
            return
        logs = self._get_logs_client()
        for fn, kwargs in (
            (logs.create_log_group, {"logGroupName": self.log_group}),
            (logs.create_log_stream, {"logGroupName": self.log_group, "logStreamName": self.log_stream}),
        ):
            try:
                fn(**kwargs)
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") != "ResourceAlreadyExistsException":
                    raise
        self._stream_initialized = True

    def emit(self, event: VisionTelemetryEvent) -> dict[str, bool]:
        """Record an event in memory and optionally ship logs + metrics to CloudWatch."""
        self.events.append(event)
        if not self.emit_aws:
            return {"logs_sent": False, "metrics_sent": False}

        logs_sent = False
        metrics_sent = False
        ts_ms = int(time.time() * 1000)

        try:
            self._ensure_log_stream()
            self._get_logs_client().put_log_events(
                logGroupName=self.log_group,
                logStreamName=self.log_stream,
                logEvents=[{"timestamp": ts_ms, "message": json.dumps(asdict(event))}],
            )
            logs_sent = True
        except (ClientError, BotoCoreError) as exc:
            logger.warning("CloudWatch Logs emit skipped: %s", exc)

        try:
            dimensions = [
                {"Name": "ModelId", "Value": event.model_id},
                {"Name": "Mode", "Value": event.mode},
            ]
            self._get_cw_client().put_metric_data(
                Namespace=self.namespace,
                MetricData=[
                    {
                        "MetricName": "VisionLatencyMs",
                        "Dimensions": dimensions,
                        "Value": float(event.elapsed_ms),
                        "Unit": "Milliseconds",
                    },
                    {
                        "MetricName": "InputTokens",
                        "Dimensions": dimensions,
                        "Value": float(event.input_tokens),
                        "Unit": "Count",
                    },
                    {
                        "MetricName": "OutputTokens",
                        "Dimensions": dimensions,
                        "Value": float(event.output_tokens),
                        "Unit": "Count",
                    },
                    {
                        "MetricName": "EstimatedCostUsd",
                        "Dimensions": dimensions,
                        "Value": float(event.estimated_cost_usd),
                        "Unit": "None",
                    },
                    {
                        "MetricName": "GuardrailIntervention",
                        "Dimensions": dimensions,
                        "Value": 1.0 if event.guardrail_intervened else 0.0,
                        "Unit": "Count",
                    },
                    {
                        "MetricName": "VisionError",
                        "Dimensions": dimensions,
                        "Value": 0.0 if event.status == "ok" else 1.0,
                        "Unit": "Count",
                    },
                ],
            )
            metrics_sent = True
        except (ClientError, BotoCoreError) as exc:
            logger.warning("CloudWatch PutMetricData skipped: %s", exc)

        return {"logs_sent": logs_sent, "metrics_sent": metrics_sent}
