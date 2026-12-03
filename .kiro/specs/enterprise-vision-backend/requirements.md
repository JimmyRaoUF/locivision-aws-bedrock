# Requirements Document

## Introduction

The enterprise vision backend (V2) ports the LociVision structured inventory extractor from the V1 Cloudflare-Worker edge demo onto Amazon Bedrock, Amazon Bedrock Guardrails, Amazon CloudWatch, and an in-memory Qdrant vector store. It exposes a FastAPI service with three endpoints: a health probe, a vision inference endpoint, and a semantic item-search endpoint. All inference results are marked as draft-only and require human review before use. The service operates exclusively on synthetic demo fixtures and must never store or transmit personal data.

## Glossary

- **System**: The LociVision enterprise vision backend FastAPI service (V2).
- **Analyzer**: The `BedrockVisionAnalyzer` component responsible for assembling Bedrock Converse requests and processing responses.
- **Bedrock_Runtime**: The Amazon Bedrock Runtime service invoked via `bedrock-runtime.converse()`.
- **Guardrail**: An Amazon Bedrock Guardrail resource configured for PII detection, anonymization, and content blocking.
- **Telemetry_Emitter**: The `TelemetryEmitter` component that records `VisionTelemetryEvent` instances and optionally ships them to CloudWatch.
- **Vector_Store**: The `SyntheticInventoryVectorStore` component backed by an in-memory Qdrant collection using cosine similarity.
- **Embedder**: The `SentenceTransformerEmbedder` wrapping `sentence-transformers/all-MiniLM-L6-v2` for dense text encoding.
- **Vision_Request**: An API request to `POST /api/vision` carrying a `VisionRequest` payload.
- **Search_Request**: An API request to `POST /api/search` carrying a `SearchRequest` payload.
- **Sweep_Mode**: Vision inference mode in which a single gridded image is analyzed and all visible items are catalogued.
- **Dual_Mode**: Vision inference mode in which a close-up image (target identification) and a gridded context image are both provided.
- **VISION_SCHEMA**: The JSON Schema enforced via Bedrock `toolConfig` / `toolChoice` for the `submit_inventory_draft` tool call.
- **E_Handle**: A positional reference label (E1, E2, …) assigned to already-recorded items in the user instructions and matched in `existing_items[].item_id`.
- **Draft_Record**: An inventory record returned by the System that is explicitly flagged `draft_only=true` and `human_review_required=true`.
- **Synthetic_Data**: Fixture images and inventory items that contain no real personal information, real household data, or real credentials.
- **CloudWatch_Logs**: The Amazon CloudWatch Logs service, log group `/locivision/bedrock-vision`, stream `api-vision`.
- **CloudWatch_Metrics**: The Amazon CloudWatch Metrics service, namespace `LociVision/Bedrock`.
- **INCOSE**: Systems-engineering quality standard used to evaluate requirement completeness, clarity, and testability.

---

## Requirements

### Requirement 1: Vision Inference — Sweep Mode

**User Story:** As a home-inventory operator, I want to submit a single gridded shelf photo and receive a structured list of every visible item, so that I can build an accurate inventory record without manual entry.

#### Acceptance Criteria

1. WHEN a `Vision_Request` with `mode="sweep"` and a valid `image` payload is received, THE System SHALL invoke `Bedrock_Runtime.converse()` with exactly one image block derived from `image` and a text block containing the formatted landmark context and E-handle list.
2. WHEN a `Vision_Request` with `mode="sweep"` is received, THE System SHALL set `toolConfig.toolChoice` to `{"tool": {"name": "submit_inventory_draft"}}` so that the model is forced to call `VISION_SCHEMA`.
3. WHEN `Bedrock_Runtime` returns a `toolUse` block whose `name` equals `"submit_inventory_draft"`, THE System SHALL extract the `input` dict as the structured payload without further JSON parsing.
4. WHEN `Bedrock_Runtime` returns no `toolUse` block but includes a non-empty text block, THE System SHALL attempt to parse that text as JSON and use the resulting dict as the structured payload.
5. IF `Bedrock_Runtime` returns no `toolUse` block and no parseable text block, THEN THE System SHALL raise a 502 error with `reason="invalid_output"`.
6. IF `Bedrock_Runtime` returns a text block that is not valid JSON, THEN THE System SHALL raise a 502 error with `reason="invalid_output"`.
7. WHEN a successful structured payload is extracted, THE System SHALL return a response containing `provider="aws-bedrock"`, `draft_only=true`, `human_review_required=true`, `items`, `existing_items`, `scene_summary_zh`, `scene_summary_en`, `usage`, `elapsed_ms`, and `bedrock_latency_ms`.
8. THE System SHALL set `inferenceConfig.temperature` to `0.0` for all Bedrock Converse calls to maximise output determinism.

---

### Requirement 2: Vision Inference — Dual Mode

**User Story:** As a home-inventory operator, I want to submit both a close-up photo of a newly placed item and a full-shelf gridded context photo, so that the target item is accurately identified and located within the shelf layout.

#### Acceptance Criteria

1. WHEN a `Vision_Request` with `mode="dual"` and a valid `closeup` payload is received, THE System SHALL prepend an image block for `closeup` before the image block for `image` in the Bedrock Converse user message.
2. WHEN a `Vision_Request` with `mode="dual"` is received, THE System SHALL include the text label `"Image 1 (close-up):"` before the close-up image block and `"Image 2 (context, gridded):"` before the context image block.
3. WHEN a `Vision_Request` with `mode="sweep"` is received, THE System SHALL include the text label `"Image 1 (gridded):"` before the single image block.
4. WHEN formatted user instructions are assembled for `mode="dual"`, THE System SHALL include the directive that the close-up shows the single placed object (returned with `is_target=true`) and the context image provides grid coordinates.
5. IF a `Vision_Request` has `mode="dual"` but `closeup` is `null`, THE System SHALL treat the request identically to `mode="sweep"` and include only the single gridded image block.

---

### Requirement 3: Model Fallback on Retryable Errors

**User Story:** As a platform engineer, I want the backend to automatically retry with a fallback model when the primary model is temporarily unavailable, so that transient Bedrock capacity issues do not cause user-visible failures.

#### Acceptance Criteria

1. WHEN `Bedrock_Runtime.converse()` raises a `ClientError` with code `ThrottlingException`, `ModelNotReadyException`, `ResourceNotFoundException`, or `ServiceUnavailableException` and a fallback model is configured, THE System SHALL retry the identical request using the fallback model.
2. WHEN the fallback model attempt succeeds, THE System SHALL include the fallback model's identifier in the response field `model`.
3. IF both the primary model and the fallback model raise retryable errors, THEN THE System SHALL raise a 502 error with `reason="api_error"`.
4. WHEN `Bedrock_Runtime.converse()` raises `NoCredentialsError`, THE System SHALL raise a 503 error with `reason="no_credentials"` without attempting the fallback.
5. WHEN `Bedrock_Runtime.converse()` raises a `ClientError` with code `AccessDeniedException`, THE System SHALL raise a 503 error with `reason="access_denied"` without attempting the fallback.
6. WHEN `Bedrock_Runtime.converse()` raises any `BotoCoreError` not classified above, THE System SHALL raise a 502 error with `reason="api_error"`.

---

### Requirement 4: Bedrock Guardrails — Converse Integration

**User Story:** As a data-governance officer, I want every Bedrock Converse call to pass through a configured Guardrail, so that PII and policy-violating content are blocked before any structured inventory record is produced.

#### Acceptance Criteria

1. WHEN `BEDROCK_GUARDRAIL_ID` is set, THE System SHALL include `guardrailConfig` with `guardrailIdentifier`, `guardrailVersion`, and `trace="enabled"` in every `Bedrock_Runtime.converse()` call.
2. WHEN `Bedrock_Runtime` returns a response with `stopReason="guardrail_intervened"` or `stopReason="content_filtered"`, THE System SHALL raise a 422 error whose `reason` matches the `stopReason` value.
3. WHEN a Guardrail intervention raises a 422 error, THE System SHALL emit a `VisionTelemetryEvent` with `guardrail_intervened=true` and `status="blocked"` before raising.
4. WHILE `BEDROCK_GUARDRAIL_ID` is not set, THE System SHALL omit `guardrailConfig` from Bedrock Converse calls and proceed without Guardrail enforcement.

---

### Requirement 5: Bedrock Guardrails — Standalone Text Evaluation

**User Story:** As a data-governance officer, I want to submit arbitrary text for Guardrail evaluation outside the vision pipeline, so that I can redact PII from operator notes before they are stored or displayed.

#### Acceptance Criteria

1. WHEN `apply_text_guardrail` is called with a text string and `source="INPUT"` or `source="OUTPUT"`, THE System SHALL invoke `Bedrock_Runtime.apply_guardrail()` with the configured `guardrailIdentifier`, `guardrailVersion`, `source`, and a `content` list containing the text.
2. WHEN `apply_guardrail` returns `action="GUARDRAIL_INTERVENED"`, THE System SHALL return a response with `intervened=true`, the `outputs` list, and the `assessments` list.
3. WHEN `apply_guardrail` returns any action other than `"GUARDRAIL_INTERVENED"`, THE System SHALL return a response with `intervened=false`.
4. IF `apply_text_guardrail` is called and `BEDROCK_GUARDRAIL_ID` is not configured, THEN THE System SHALL raise a 503 error with `reason="no_guardrail"`.

---

### Requirement 6: CloudWatch Observability — Event Recording

**User Story:** As a platform engineer, I want every Bedrock vision call to produce a structured telemetry event, so that I can audit latency, token usage, estimated cost, and Guardrail interventions without instrumenting application code separately.

#### Acceptance Criteria

1. WHEN a Bedrock Converse call completes (success or error), THE System SHALL append a `VisionTelemetryEvent` to the in-memory event buffer regardless of whether CloudWatch emission is enabled.
2. THE System SHALL populate `VisionTelemetryEvent` with `model_id`, `mode`, `status` (`"ok"`, `"blocked"`, or `"error"`), `elapsed_ms`, `bedrock_latency_ms`, `input_tokens`, `output_tokens`, `estimated_cost_usd`, `guardrail_intervened`, and `error_reason`.
3. WHEN `input_tokens` or `output_tokens` values reported by Bedrock are absent, THE System SHALL default them to `0` in the telemetry event.
4. THE System SHALL calculate `estimated_cost_usd` by looking up per-1M-token rates for the model family (`sonnet`, `haiku`, or `opus`) matched case-insensitively against the model identifier, and round the result to six decimal places.
5. WHEN neither `sonnet`, `haiku`, nor `opus` is found in the model identifier, THE System SHALL apply the `sonnet` rate as the default.

---

### Requirement 7: CloudWatch Observability — AWS Emission

**User Story:** As a platform engineer, I want telemetry events shipped to CloudWatch Logs and CloudWatch Metrics when emission is enabled, so that I can build dashboards and alarms in the AWS console.

#### Acceptance Criteria

1. WHEN `emit_aws=true` and a `VisionTelemetryEvent` is emitted, THE System SHALL publish the event serialized as JSON to `CloudWatch_Logs` log group `/locivision/bedrock-vision`, stream `api-vision`.
2. WHEN `emit_aws=true` and a `VisionTelemetryEvent` is emitted, THE System SHALL publish six metrics to `CloudWatch_Metrics` namespace `LociVision/Bedrock`: `VisionLatencyMs`, `InputTokens`, `OutputTokens`, `EstimatedCostUsd`, `GuardrailIntervention`, and `VisionError`, each dimensioned by `ModelId` and `Mode`.
3. WHEN the target CloudWatch log group or stream does not exist, THE System SHALL create them before publishing the first event, and SHALL treat a `ResourceAlreadyExistsException` response as a non-error condition.
4. IF a CloudWatch Logs `put_log_events` call raises a `ClientError` or `BotoCoreError`, THEN THE System SHALL log a warning and return `logs_sent=false` without raising.
5. IF a CloudWatch Metrics `put_metric_data` call raises a `ClientError` or `BotoCoreError`, THEN THE System SHALL log a warning and return `metrics_sent=false` without raising.
6. WHEN `emit_aws=false`, THE System SHALL return `{"logs_sent": false, "metrics_sent": false}` without making any CloudWatch API calls.

---

### Requirement 8: In-Memory Vector Store — Indexing

**User Story:** As a home-inventory operator, I want inventory items to be indexed for semantic search, so that I can find items by natural-language description rather than exact name matching.

#### Acceptance Criteria

1. WHEN `index_items` is called with a non-empty list of item dicts, THE System SHALL encode each item as a concatenated document of `name_zh`, `name_en`, `category`, `brand`, `model`, `ocr_text`, `landmark_name_en`, and `aliases` joined by `" | "`, omitting blank or null fields.
2. WHEN `index_items` is called, THE System SHALL upsert the resulting vectors into the in-memory Qdrant collection using cosine distance.
3. WHEN the Qdrant collection does not yet exist, THE System SHALL create it with `VectorParams` matching the embedder's declared vector size before upserting.
4. WHEN `index_items` completes successfully, THE System SHALL return the count of upserted points.
5. WHEN `index_items` is called with an empty list, THE System SHALL return `0` without making any Qdrant API calls.
6. THE System SHALL use `sentence-transformers/all-MiniLM-L6-v2` as the default embedding model, overridable via the `EMBEDDING_MODEL_ID` environment variable.

---

### Requirement 9: In-Memory Vector Store — Search

**User Story:** As a home-inventory operator, I want to query the vector store with a natural-language phrase and receive the most semantically similar items, so that I can locate items even when I don't remember their exact names.

#### Acceptance Criteria

1. WHEN `search` is called with a non-empty query string, THE System SHALL embed the query using the same `Embedder` used during indexing and execute a Top-K cosine similarity query against the Qdrant collection.
2. WHEN `search` is called with a `category` filter, THE System SHALL apply a Qdrant `FieldCondition` matching that category value and exclude items in other categories from results.
3. WHEN `search` returns results, THE System SHALL return a list of `InventorySearchHit` records each containing `item_id`, `score`, `name_zh`, `name_en`, `category`, and `landmark_name_en`, ordered by descending score.
4. WHEN `search` is called with an empty or whitespace-only query string, THE System SHALL return an empty list without querying Qdrant.
5. WHEN `search` is called before any items have been indexed, THE System SHALL return an empty list.

---

### Requirement 10: FastAPI Health Endpoint

**User Story:** As a platform engineer, I want a lightweight health check endpoint that reports service configuration, so that load balancers and monitoring tools can verify the service is running and correctly configured.

#### Acceptance Criteria

1. WHEN a `GET /api/health` request is received, THE System SHALL return HTTP 200 with a JSON body containing `ok=true`, `provider="aws-bedrock"`, `region`, `model_id`, `guardrail_configured`, and `observability_namespace`.
2. WHEN `BEDROCK_GUARDRAIL_ID` is set to a non-empty value, THE System SHALL return `guardrail_configured=true` in the health response.
3. WHEN `BEDROCK_GUARDRAIL_ID` is absent or empty, THE System SHALL return `guardrail_configured=false` in the health response.

---

### Requirement 11: FastAPI Vision Endpoint

**User Story:** As a home-inventory operator, I want a REST endpoint to submit vision requests and receive structured Draft_Records, so that the frontend can invoke Bedrock vision inference over HTTP without embedding AWS credentials.

#### Acceptance Criteria

1. WHEN a `POST /api/vision` request with a valid `VisionRequest` JSON body is received, THE System SHALL delegate to `Analyzer.analyze()` and return the resulting dict as an HTTP 200 JSON response.
2. WHEN `Analyzer.analyze()` raises a `BedrockVisionError`, THE System SHALL map `BedrockVisionError.status` to the HTTP response status code and return a JSON body containing `error`, `reason`, `draft_only=true`, and `human_review_required=true`.
3. THE System SHALL enforce that every successful `POST /api/vision` response body contains `draft_only=true` and `human_review_required=true`.

---

### Requirement 12: FastAPI Search Endpoint

**User Story:** As a home-inventory operator, I want a REST endpoint that accepts a natural-language query and optional item data to index, so that the frontend can find semantically similar inventory items in a single request.

#### Acceptance Criteria

1. WHEN a `POST /api/search` request is received with a `query` and a non-empty `items` list, THE System SHALL call `Vector_Store.index_items()` with those items before executing the search.
2. WHEN a `POST /api/search` request is received, THE System SHALL call `Vector_Store.search()` with the provided `query`, `top_k`, and `category` values and return an HTTP 200 JSON response containing `query`, `top_k`, and `hits`.
3. THE System SHALL enforce that the `top_k` field in a `Search_Request` is an integer between 1 and 20 inclusive, and SHALL reject values outside that range with an HTTP 422 validation error.
4. THE System SHALL enforce that the `query` field in a `Search_Request` is a non-empty string, and SHALL reject an empty string with an HTTP 422 validation error.

---

### Requirement 13: Schema Validation — ImagePayload

**User Story:** As a backend developer, I want strict validation on image payloads, so that malformed or mislabelled base64 data is rejected before it reaches Bedrock and wastes inference budget.

#### Acceptance Criteria

1. THE System SHALL accept `image.media_type` values of `"image/jpeg"`, `"image/png"`, and `"image/webp"` only, and SHALL reject any other value with an HTTP 422 validation error.
2. IF `image.data` starts with the prefix `"data:"`, THEN THE System SHALL reject the payload with a validation error message containing the phrase `"data: URL prefix"`.
3. THE System SHALL require `image.data` to be a non-empty string, and SHALL reject an empty value with an HTTP 422 validation error.
4. WHEN a valid `image.data` is decoded from base64, THE System SHALL pass the raw bytes directly to the Bedrock image block; THE System SHALL NOT re-encode or transform the bytes.
5. IF `image.data` is not valid base64, THEN THE Analyzer SHALL raise a 400 error with `reason="invalid_image"`.
6. IF `image.data` decodes to zero bytes, THEN THE Analyzer SHALL raise a 400 error with `reason="invalid_image"`.

---

### Requirement 14: Schema Validation — VisionRequest Fields

**User Story:** As a backend developer, I want all VisionRequest fields validated on receipt, so that inference calls are never made with structurally invalid input.

#### Acceptance Criteria

1. THE System SHALL require `image_width` to be a positive integer no greater than 16384, and SHALL reject values outside that range with an HTTP 422 validation error.
2. THE System SHALL require `image_height` to be a positive integer no greater than 16384, and SHALL reject values outside that range with an HTTP 422 validation error.
3. THE System SHALL require `landmark.id`, `landmark.name_zh`, and `landmark.name_en` to be non-empty strings, and SHALL reject empty values with an HTTP 422 validation error.
4. THE System SHALL accept `mode` values of `"sweep"` and `"dual"` only, and SHALL reject any other value with an HTTP 422 validation error.
5. WHEN `existing` items are provided, THE System SHALL assign sequential E-handle labels (E1, E2, …) in the formatted user instructions, in the order the items appear in the list.

---

### Requirement 15: VISION_SCHEMA Enforcement

**User Story:** As a data-governance officer, I want the Bedrock tool call to enforce the full item schema, so that every draft record has well-typed fields that downstream human reviewers can rely on.

#### Acceptance Criteria

1. THE System SHALL include the full `VISION_SCHEMA` as `toolConfig.tools[0].toolSpec.inputSchema.json` in every Bedrock Converse call.
2. THE System SHALL enforce that item `category` is one of the 17 defined values: `tools`, `electronics`, `batteries`, `kitchen_food`, `medicine_health`, `baby_kids`, `clothing_textiles`, `party_gifts`, `cleaning_household`, `documents_cards_keys`, `outdoor_sports`, `toys_games`, `bird_pet`, `office_craft`, `personal_care`, `home_hardware`, `other`.
3. THE System SHALL enforce that item `grid_cells` values are drawn from the 16 valid cell identifiers `A1`–`D4` (4 columns A–D × 4 rows 1–4).
4. THE System SHALL enforce that item `layer` is one of `"top"`, `"middle"`, or `"bottom"`.
5. THE System SHALL enforce that item `confidence` is one of `"high"`, `"medium"`, or `"low"`.
6. THE System SHALL enforce that `existing_items[].visibility` is one of `"visible"`, `"covered_by_new"`, `"not_visible"`, or `"likely_removed"`.
7. THE System SHALL require each item in `items` to include the fields `name_zh`, `name_en`, `aliases`, `category`, `brand`, `model`, `ocr_text`, `visual_features`, `quantity`, `grid_cells`, `bbox_px`, `spatial_relation_zh`, `spatial_relation_en`, `container_path`, `layer`, `occluded`, `confidence`, `matches_existing_item_id`, and `is_target`.

---

### Requirement 16: Human-Review Gate

**User Story:** As a data-governance officer, I want every inference response to be explicitly flagged as a draft requiring human review, so that no inventory record can be treated as authoritative without a human check.

#### Acceptance Criteria

1. THE System SHALL include `draft_only=true` in every successful `POST /api/vision` response body, with no exception path that omits this field.
2. THE System SHALL include `human_review_required=true` in every successful `POST /api/vision` response body, with no exception path that omits this field.
3. WHEN `Analyzer.analyze()` raises a `BedrockVisionError` and the vision endpoint returns an error response, THE System SHALL also include `draft_only=true` and `human_review_required=true` in the error response body.
4. THE System SHALL include `guardrail_applied=true` in the successful response body when `BEDROCK_GUARDRAIL_ID` is configured, and `guardrail_applied=false` otherwise.

---

### Requirement 17: Synthetic Data Boundary

**User Story:** As a data-privacy officer, I want the backend to operate exclusively on synthetic fixtures and never store or process personal data, so that the demo environment carries no data-protection obligations.

#### Acceptance Criteria

1. THE System SHALL NOT persist any image payloads, inventory item text, or operator notes to disk, a database, or any external storage service.
2. THE System SHALL NOT include real personal names, real email addresses, real phone numbers, real postal addresses, or real AWS account identifiers in any test fixture, seed data, or configuration template.
3. THE System SHALL use only Synthetic_Data in all automated tests, including integration tests executed against live AWS services.
4. WHERE Bedrock Guardrails PII anonymization is active, THE System SHALL treat all PII tokens returned by the Guardrail (such as `{EMAIL}` and `{PHONE}`) as proof of intervention and SHALL NOT log the original un-anonymized text.

---

### Requirement 18: Offline Testability

**User Story:** As a backend developer, I want the entire unit test suite to run without AWS credentials or charges, so that I can verify correctness in CI and on developer machines without cloud access.

#### Acceptance Criteria

1. THE System SHALL provide unit tests that stub all Bedrock Runtime calls using `botocore.stub.Stubber`, requiring no live AWS credentials to pass.
2. THE System SHALL provide unit tests for the vector store that use an in-memory `QdrantClient(":memory:")` instance, requiring no external Qdrant service to pass.
3. THE System SHALL provide unit tests for the FastAPI endpoints using `fastapi.testclient.TestClient`, requiring no running HTTP server to pass.
4. WHEN the environment variable `RUN_AWS_INTEGRATION` is not set to `"1"`, THE System SHALL skip all integration tests that make live AWS calls.
5. THE System SHALL allow the `Embedder` to be replaced with a deterministic in-memory stub via constructor injection, so that vector store unit tests do not require a GPU or network model download.
6. THE System SHALL allow `BedrockVisionAnalyzer` to accept an injected `runtime_client`, `TelemetryEmitter` with injected `logs_client` and `cw_client`, and `SyntheticInventoryVectorStore` with an injected `embedder` and `client`, so that all external dependencies can be replaced in tests without monkeypatching module globals.
