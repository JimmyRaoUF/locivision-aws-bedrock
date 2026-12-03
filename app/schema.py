"""Shared vision schema, system prompt, and request models aligned with vision.js."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

CATEGORIES: tuple[str, ...] = (
    "tools",
    "electronics",
    "batteries",
    "kitchen_food",
    "medicine_health",
    "baby_kids",
    "clothing_textiles",
    "party_gifts",
    "cleaning_household",
    "documents_cards_keys",
    "outdoor_sports",
    "toys_games",
    "bird_pet",
    "office_craft",
    "personal_care",
    "home_hardware",
    "other",
)

GRID_CELLS: tuple[str, ...] = (
    "A1", "B1", "C1", "D1",
    "A2", "B2", "C2", "D2",
    "A3", "B3", "C3", "D3",
    "A4", "B4", "C4", "D4",
)

# Mirrors VISION_SCHEMA in cloudflare-worker/worker/src/vision.js
VISION_TOOL_NAME = "submit_inventory_draft"

VISION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "scene_summary_zh": {"type": "string"},
        "scene_summary_en": {"type": "string"},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name_zh": {"type": "string"},
                    "name_en": {"type": "string"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "brand": {"type": ["string", "null"]},
                    "model": {"type": ["string", "null"]},
                    "ocr_text": {"type": ["string", "null"]},
                    "visual_features": {"type": "string"},
                    "quantity": {"type": ["string", "null"]},
                    "grid_cells": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(GRID_CELLS)},
                    },
                    "bbox_px": {
                        "anyOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "x0": {"type": "integer"},
                                    "y0": {"type": "integer"},
                                    "x1": {"type": "integer"},
                                    "y1": {"type": "integer"},
                                },
                                "required": ["x0", "y0", "x1", "y1"],
                                "additionalProperties": False,
                            },
                            {"type": "null"},
                        ]
                    },
                    "spatial_relation_zh": {"type": "string"},
                    "spatial_relation_en": {"type": "string"},
                    "container_path": {"type": "array", "items": {"type": "string"}},
                    "layer": {"type": "string", "enum": ["top", "middle", "bottom"]},
                    "occluded": {"type": "boolean"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "matches_existing_item_id": {"type": ["string", "null"]},
                    "is_target": {"type": "boolean"},
                },
                "required": [
                    "name_zh", "name_en", "aliases", "category", "brand", "model",
                    "ocr_text", "visual_features", "quantity", "grid_cells", "bbox_px",
                    "spatial_relation_zh", "spatial_relation_en", "container_path",
                    "layer", "occluded", "confidence", "matches_existing_item_id", "is_target",
                ],
                "additionalProperties": False,
            },
        },
        "existing_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "visibility": {
                        "type": "string",
                        "enum": ["visible", "covered_by_new", "not_visible", "likely_removed"],
                    },
                    "reason_zh": {"type": "string"},
                    "reason_en": {"type": "string"},
                    "grid_cells": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(GRID_CELLS)},
                    },
                },
                "required": ["item_id", "visibility", "reason_zh", "reason_en", "grid_cells"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["scene_summary_zh", "scene_summary_en", "items", "existing_items"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = "\n\n".join(
    [
        "You are LociVision, the memory-palace assistant of a home. Your answers propose draft inventory records for human review, so be concrete, faithful to what you see, and never invent brands, quantities, dates, or places.",
        "# Task: photo inventory (Claude Vision)",
        "- The gridded image carries a Set-of-Mark grid: 4 columns A-D (left to right) x 4 rows 1-4 (top to bottom); cell ids are column letter + row number (B3 = 2nd column, 3rd row).",
        "- In dual mode, Image 1 (close-up) is NOT gridded: use it only to identify the target object (is_target=true); take grid_cells, bbox_px, and spatial relation from Image 2 (context, gridded).",
        "- List EVERY clearly visible physical item or container, with short Chinese name_zh, descriptive English name_en, 4-12 Chinese+English search aliases, exact legible ocr_text (or null), tight bbox_px in the gridded image's pixel coordinates, grid_cells, spatial_relation_zh/en, container_path, layer, occluded, and confidence.",
        "- For already-recorded items listed with handles (E1, E2, ...), use those exact handles ONLY in matches_existing_item_id and existing_items[].item_id; in prose, call items by name.",
        f"- Call the `{VISION_TOOL_NAME}` tool once with the JSON object matching the schema.",
    ]
)

IMAGE_MEDIA_TYPES = Literal["image/jpeg", "image/png", "image/webp"]
BEDROCK_IMAGE_FORMATS: dict[str, str] = {
    "image/jpeg": "jpeg",
    "image/png": "png",
    "image/webp": "webp",
}


class ImagePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    media_type: IMAGE_MEDIA_TYPES
    data: str = Field(..., min_length=1)

    @field_validator("data")
    @classmethod
    def reject_data_url_prefix(cls, value: str) -> str:
        stripped = value.strip()
        if stripped.startswith("data:"):
            raise ValueError("image.data must be raw base64 without a data: URL prefix")
        return stripped


class LandmarkContext(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., min_length=1)
    name_zh: str = Field(..., min_length=1)
    name_en: str = Field(..., min_length=1)
    floor_name: str = ""


class ExistingItemHint(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name_zh: str
    name_en: str
    status: str = "active"
    grid_cells: list[str] = Field(default_factory=list)
    spatial_relation_zh: str = ""


class VisionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: Literal["sweep", "dual"] = "sweep"
    image: ImagePayload
    closeup: ImagePayload | None = None
    image_width: int = Field(..., gt=0, le=16384)
    image_height: int = Field(..., gt=0, le=16384)
    landmark: LandmarkContext
    existing: list[ExistingItemHint] = Field(default_factory=list)
    note: str = ""


def build_user_instructions(req: VisionRequest) -> str:
    """Format landmark context and existing item handles identically to vision.js."""
    lm = req.landmark
    lines = [
        f"Landmark: {lm.id} | {lm.name_zh} | {lm.name_en} (floor: {lm.floor_name or '-'})",
        f"The gridded image is {req.image_width} x {req.image_height} px; bbox_px uses those pixels.",
    ]
    if req.mode == "dual":
        lines.append(
            "Mode: dual. Image 1 (close-up) shows the ONE object the owner just placed here (return it with is_target=true). "
            "Image 2 (context, gridded) shows where it went; also list other visible objects with is_target=false."
        )
    else:
        lines.append("Mode: sweep. Image 1 (gridded) shows this landmark: list every visible item; is_target is false.")

    lines.append("Already recorded at this landmark (handle | name_zh | name_en | status | cells | relation):")
    if not req.existing:
        lines.append("(none recorded yet - return an empty existing_items list)")
    else:
        for idx, item in enumerate(req.existing, start=1):
            handle = f"E{idx}"
            cells = ",".join(item.grid_cells) if item.grid_cells else "-"
            relation = item.spatial_relation_zh or "-"
            lines.append(
                f"- {handle} | {item.name_zh} | {item.name_en} | status {item.status} | cells {cells} | {relation}"
            )
    if req.note:
        lines.append(f"Owner's note for this photo: {req.note}")
    lines.append(f"Return the structured draft by calling `{VISION_TOOL_NAME}`.")
    return "\n".join(lines)
