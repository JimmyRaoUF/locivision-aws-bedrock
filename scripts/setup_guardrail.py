"""Idempotent helper to create/locate the LociVision Amazon Bedrock Guardrail."""

from __future__ import annotations

import os
import sys

import boto3

GUARDRAIL_NAME = "locivision-pii-and-safety"


def ensure_guardrail(region_name: str | None = None) -> tuple[str, str]:
    region = region_name or os.getenv("AWS_REGION", "us-east-1")
    client = boto3.client("bedrock", region_name=region)

    existing = client.list_guardrails().get("guardrails", [])
    for item in existing:
        if item.get("name") == GUARDRAIL_NAME:
            gid = item["id"]
            version = str(item.get("version", "1"))
            if version == "DRAFT":
                ver_resp = client.create_guardrail_version(
                    guardrailIdentifier=gid,
                    description="Initial published guardrail version for LociVision",
                )
                version = str(ver_resp["version"])
            return gid, version

    created = client.create_guardrail(
        name=GUARDRAIL_NAME,
        description="Redacts or blocks sensitive PII and unsafe content in LociVision Bedrock workflows.",
        sensitiveInformationPolicyConfig={
            "piiEntitiesConfig": [
                {"type": "EMAIL", "action": "ANONYMIZE"},
                {"type": "PHONE", "action": "ANONYMIZE"},
                {"type": "ADDRESS", "action": "ANONYMIZE"},
                {"type": "US_SOCIAL_SECURITY_NUMBER", "action": "BLOCK"},
                {"type": "CREDIT_DEBIT_CARD_NUMBER", "action": "BLOCK"},
                {"type": "AWS_ACCESS_KEY", "action": "BLOCK"},
            ]
        },
        contentPolicyConfig={
            "filtersConfig": [
                {"type": "HATE", "inputStrength": "HIGH", "outputStrength": "HIGH"},
                {"type": "VIOLENCE", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
                {"type": "MISCONDUCT", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
                {"type": "PROMPT_ATTACK", "inputStrength": "HIGH", "outputStrength": "NONE"},
            ]
        },
        blockedInputMessaging="Input blocked by LociVision Bedrock Guardrail policy.",
        blockedOutputsMessaging="Output blocked by LociVision Bedrock Guardrail policy.",
    )
    gid = created["guardrailId"]
    ver_resp = client.create_guardrail_version(
        guardrailIdentifier=gid,
        description="Published v1 guardrail for LociVision Bedrock integration",
    )
    return gid, str(ver_resp["version"])


if __name__ == "__main__":
    guardrail_id, version = ensure_guardrail()
    print(f"BEDROCK_GUARDRAIL_ID={guardrail_id}")
    print(f"BEDROCK_GUARDRAIL_VERSION={version}")
    sys.exit(0)
