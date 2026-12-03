# Design Document

## Overview

The enterprise vision backend (V2) is a FastAPI service that ports the LociVision structured inventory extractor from the V1 Cloudflare-Worker edge demo onto AWS managed services. It provides three REST endpoints: a health probe, a Bedrock-powered vision inference endpoint, and an in-memory semantic item-search endpoint. All inference results are marked as draft-only and require human review. The service operates exclusively on synthetic demo fixtures and never stores personal data.

The design is organized into three layers: an HTTP layer (FastAPI routes), an inference layer (Bedrock Converse, Guardrails, schema enforcement, telemetry), and a retrieval layer (Qdrant in-memory vector store with sentence-transformers embeddings).

---

## Architecture

### V1 (Edge Demo) vs V2 (Enterprise AWS Bedrock)

| Dimension | V1 — Cloudflare Worker Edge Demo | V2 — Enterprise AWS Bedrock Backend |
|---|---|---|
| **Role** | Public interactive demo with zero personal data; Pyodide + Worker proxy | Cloud-governed enterprise AI backend inside an AWS account boundary |
| **Model inference path** | Direct Anthropic Messages API (`api.anthropic.com`) with `output_config.format` | Amazon Bedrock Runtime `converse()` (`us.anthropic.claude-sonnet-4-6`, fallback `global.anthropic.claude-haiku-4-5-20251001-v1:0`) |
| **Schema enforcement** | `output_config.format` referencing `VISION_SCHEMA` | Bedrock `toolConfig` + `toolChoice` forcing the `submit_inventory_draft` tool call; `additionalProperties: false` throughout the JSON Schema |
| **Safety and PII governance** | Prompt-level rules + Cloudflare KV per-IP rate limiting | Native Bedrock Guardrails (`guardrailConfig` on every `converse()` call + `apply_guardrail()` standalone PII redaction) |
| **Observability** | Cloudflare Worker invocation logs | CloudWatch Logs (`/locivision/bedrock-vision` log group) + CloudWatch Metrics (latency, tokens, estimated USD cost, guardrail interventions) under `LociVision/Bedrock` namespace |
| **Vector retrieval** | In-browser search over synthetic seed data | In-memory Qdrant (`QdrantClient(":memory:")`) + Hugging Face `sentence-transformers/all-MiniLM-L6-v2` with cosine similarity and category filters |

### Component Diagram

```mermaid
graph TD
    subgraph HTTP["HTTP Layer — main.py"]
        H[GET /api/health]
        V[POST /api/vision]
        S[POST /api/search]
    end

    subgraph Inference["Inference Layer"]
        BVA[BedrockVisionAnalyzer\nbedrock_vision.py]
        SCH[schema.py\nVISION_SCHEMA\nbuild_user_instructions\nVisionRequest / ImagePayload]
        TEL[TelemetryEmitter\ntelemetry.py]
    end

    subgraph Retrieval["Retrieval Layer"]
        VEC[SyntheticInventoryVectorStore\nvector_store.py]
        EMB[SentenceTransformerEmbedder\nall-MiniLM-L6-v2]
        QDR[(Qdrant :memory:)]
    end

    subgraph AWS["AWS Services"]
        BDR[Bedrock Runtime\nconverse / apply_guardrail]
        GRD[Bedrock Guardrails]
        CWL[CloudWatch Logs]
        CWM[CloudWatch Metrics]
    end

    H --> BVA
    V --> BVA
    S --> VEC
    BVA --> SCH
    BVA --> TEL
    BVA --> BDR
    BDR --> GRD
    TEL --> CWL
    TEL --> CWM
    VEC --> EMB
    VEC --> QDR
```

---

## Components and Interfaces

### HTTP Layer (`app/main.py`)

`GET /api/health` — Returns `{ok, provider, region, model_id, guardrail_configured, observability_namespace}`. Both `BedrockVisionAnalyzer` and `SyntheticInventoryVectorStore` are cached with `@lru_cache(maxsize=1)` so initialization happens once per process lifetime.

`POST /api/vision` — Accepts a `VisionRequest` JSON body, delegates to `BedrockVisionAnalyzer.analyze()`, and returns the resulting dict on success. On `BedrockVisionError`, maps `exc.status` to the HTTP status code and returns `{error, reason, draft_only=true, human_review_required=true}`.

`POST /api/search` — Accepts a `SearchRequest` body. If `items` is non-empty, calls `Vector_Store.index_items()` first. Then calls `Vector_Store.search(query, top_k, category)` and returns `{query, top_k, hits}`.

### Inference Layer (`app/bedrock_vision.py`, `app/schema.py`, `app/telemetry.py`)

**`BedrockVisionAnalyzer`** is the central inference orchestrator. It holds:
- `model_id` (default `us.anthropic.claude-sonnet-4-6`, overridable via `BEDROCK_MODEL_ID`)
- `fallback_model_id` (default `global.anthropic.claude-haiku-4-5-20251001-v1:0`, overridable via `BEDROCK_FALLBACK_MODEL_ID`)
- `guardrail_id` / `guardrail_version` (from `BEDROCK_GUARDRAIL_ID` / `BEDROCK_GUARDRAIL_VERSION`)
- An injected or lazily-created `boto3` `bedrock-runtime` client
- A `TelemetryEmitter` instance

All external dependencies accept constructor injection, enabling offline unit tests without monkeypatching module globals (Requirement 18.6).

**`build_converse_kwargs(req, *, model_id, guardrail_id, guardrail_version)`** — Pure function that assembles the full `boto3` kwargs dict. Its behavior differs by mode:

- *sweep mode*: content = `[{"text": "Image 1 (gridded):"}, image_block, instructions_text]`
- *dual mode with closeup*: content = `[{"text": "Image 1 (close-up):"}, closeup_block, {"text": "Image 2 (context, gridded):"}, image_block, instructions_text]`
- *dual mode without closeup*: treated identically to sweep mode

**`_extract_structured_payload(response)`** — Pure extraction function that inspects the Bedrock response:
1. Iterates `output.message.content` for a `toolUse` block whose `name == "submit_inventory_draft"` and returns its `input` dict.
2. Falls back to the first non-empty `text` block and attempts `json.loads()`.
3. Raises `BedrockVisionError(502, "invalid_output", …)` if neither path succeeds.

**`BedrockVisionError`** — Typed exception carrying `status` (HTTP status code), `reason` (machine-readable string), and `detail` (human-readable message). Error codes:

| Status | Reason | Trigger |
|---|---|---|
| 400 | `invalid_image` | Base64 decode failure or empty bytes |
| 422 | `guardrail_intervened` | `stopReason == "guardrail_intervened"` |
| 422 | `content_filtered` | `stopReason == "content_filtered"` |
| 503 | `no_credentials` | `NoCredentialsError` from botocore |
| 503 | `access_denied` | `ClientError` with `AccessDeniedException` |
| 503 | `no_guardrail` | `apply_text_guardrail` called without configured guardrail |
| 502 | `api_error` | Exhausted all model candidates, or unclassified `BotoCoreError` |
| 502 | `invalid_output` | No toolUse and no parseable JSON text in response |

### Retrieval Layer (`app/vector_store.py`)

**`TextEmbedder` Protocol** — Defines the interface: a `vector_size: int` property and an `embed(texts: Sequence[str]) -> list[list[float]]` method. Any class satisfying this Protocol can be injected, enabling deterministic test-time embedders without real model downloads.

**`SentenceTransformerEmbedder`** — Wraps `sentence-transformers/all-MiniLM-L6-v2` (overridable via `EMBEDDING_MODEL_ID`). Both the model and its dimension are lazy-loaded on first call to `embed()` or `vector_size`.

**`SyntheticInventoryVectorStore`** — Manages an in-memory Qdrant collection. The collection is created lazily on the first `index_items()` call, with `VectorParams(size=embedder.vector_size, distance=COSINE)`. The `_collection_ready` flag short-circuits subsequent collection-existence checks.

---

## Bedrock Converse `toolConfig` Schema Enforcement

Every call to `Bedrock_Runtime.converse()` includes the following `toolConfig` structure:

```python
"toolConfig": {
    "tools": [
        {
            "toolSpec": {
                "name": "submit_inventory_draft",
                "description": "Submit a structured draft inventory record for human review.",
                "inputSchema": {"json": VISION_SCHEMA},
            }
        }
    ],
    "toolChoice": {"tool": {"name": "submit_inventory_draft"}},
}
```

Setting `toolChoice` to `{"tool": {"name": "submit_inventory_draft"}}` forces the model to respond by calling this tool, preventing free-text replies that would require JSON parsing (Requirement 1.2). The `toolUse` extraction path in `_extract_structured_payload()` is the primary path; free-text JSON parsing is a defensive fallback for edge-case model behavior.

**`VISION_SCHEMA` constraints enforced at the Bedrock tool boundary:**
- `category`: enum of 17 values (Requirement 15.2)
- `grid_cells` items: enum of 16 values `A1`–`D4` (Requirement 15.3)
- `layer`: `"top" | "middle" | "bottom"` (Requirement 15.4)
- `confidence`: `"high" | "medium" | "low"` (Requirement 15.5)
- `existing_items[].visibility`: `"visible" | "covered_by_new" | "not_visible" | "likely_removed"` (Requirement 15.6)
- `bbox_px`: `{x0, y0, x1, y1}` object or `null`
- `additionalProperties: false` throughout — extra model-generated keys are rejected

**Model fallback chain:**

```
primary_model (candidates[0])
  → retryable ClientError? → fallback_model (candidates[1])
      → still fails? → BedrockVisionError(502, "api_error")
```

Retryable error codes: `ResourceNotFoundException`, `ModelNotReadyException`, `ThrottlingException`, `ServiceUnavailableException`. Non-retryable errors (`NoCredentialsError`, `AccessDeniedException`) bypass the fallback and raise immediately (Requirements 3.4, 3.5).

The fallback model identifier is included in the response's `model` field so callers can detect which model served the request (Requirement 3.2).

---

## Bedrock Guardrails — PII / Content Filtering

### Path A — Inline `guardrailConfig` on `converse()`

When `BEDROCK_GUARDRAIL_ID` is set, `build_converse_kwargs()` appends:

```python
"guardrailConfig": {
    "guardrailIdentifier": guardrail_id,
    "guardrailVersion": guardrail_version,   # default "1"
    "trace": "enabled",
}
```

to every `converse()` call (Requirement 4.1). When absent, `guardrailConfig` is omitted entirely (Requirement 4.4).

If the response `stopReason` is `"guardrail_intervened"` or `"content_filtered"`, `analyze()`:
1. Emits a `VisionTelemetryEvent` with `guardrail_intervened=True` and `status="blocked"` (Requirement 4.3).
2. Raises `BedrockVisionError(422, stop_reason, …)` (Requirement 4.2).

The vision endpoint maps this to an HTTP 422 response containing `draft_only=true` and `human_review_required=true` (Requirement 16.3).

### Path B — Standalone `apply_text_guardrail(text, *, source)`

Provides on-demand PII evaluation outside the vision pipeline (Requirement 5):

```
apply_guardrail(guardrailIdentifier, guardrailVersion, source, content=[{text}])
  → action == "GUARDRAIL_INTERVENED"
      → {intervened=True, outputs=[redacted_text], assessments=[...]}
  → any other action
      → {intervened=False, ...}
  → guardrail_id not set
      → BedrockVisionError(503, "no_guardrail")
```

`outputs` contains the anonymized text with PII tokens like `{EMAIL}`, `{PHONE}` substituted in place of the original values. The original un-anonymized text is never logged (Requirement 17.4).

---

## CloudWatch Observability

### `VisionTelemetryEvent` Fields

| Field | Type | Source |
|---|---|---|
| `model_id` | `str` | Model used for the actual call (may be fallback) |
| `mode` | `str` | `"sweep"` or `"dual"` from the request |
| `status` | `str` | `"ok"`, `"blocked"`, or `"error"` |
| `elapsed_ms` | `int` | Wall-clock time from `analyze()` entry to exit |
| `bedrock_latency_ms` | `int` | `response["metrics"]["latencyMs"]`; falls back to `elapsed_ms` |
| `input_tokens` | `int` | `response["usage"]["inputTokens"]`; defaults to `0` if absent |
| `output_tokens` | `int` | `response["usage"]["outputTokens"]`; defaults to `0` if absent |
| `estimated_cost_usd` | `float` | Computed by `estimate_cost_usd()`, rounded to 6 decimal places |
| `guardrail_intervened` | `bool` | `True` only on guardrail/content-filter stop reasons |
| `error_reason` | `str \| None` | Machine-readable error code when `status != "ok"` |

### Emission Paths

**In-memory buffer** — `self.events.append(event)` is called unconditionally at the start of every `emit()` call regardless of `emit_aws` (Requirement 6.1). Unit tests rely on this for assertion.

**CloudWatch Logs** (when `emit_aws=True`) — `_ensure_log_stream()` calls `create_log_group` and `create_log_stream`, treating `ResourceAlreadyExistsException` as a no-op. Then `put_log_events` publishes the JSON-serialized event to log group `/locivision/bedrock-vision` (env `CLOUDWATCH_LOG_GROUP`), stream `api-vision` (Requirement 7.1, 7.3).

**CloudWatch Metrics** (when `emit_aws=True`) — Six metrics under namespace `LociVision/Bedrock` (env `CLOUDWATCH_NAMESPACE`), each dimensioned by `[ModelId, Mode]` (Requirement 7.2):

| MetricName | Unit |
|---|---|
| `VisionLatencyMs` | Milliseconds |
| `InputTokens` | Count |
| `OutputTokens` | Count |
| `EstimatedCostUsd` | None |
| `GuardrailIntervention` | Count |
| `VisionError` | Count |

Both CloudWatch calls are wrapped in independent `try/except (ClientError, BotoCoreError)` blocks. Failures log a warning and return `logs_sent=False` or `metrics_sent=False` without raising (Requirements 7.4, 7.5).

### Cost Estimation

`estimate_cost_usd(model_id, input_tokens, output_tokens)` looks up per-1M-token rates by matching the model identifier (lowercased) against family name substrings:

| Family substring | Input ($/1M) | Output ($/1M) |
|---|---|---|
| `sonnet` (default) | $3.00 | $15.00 |
| `haiku` | $0.80 | $4.00 |
| `opus` | $15.00 | $75.00 |

If none match, `sonnet` rates apply (Requirement 6.5). Both token counts are floored at 0 before the calculation (Requirement 6.3).

---

## In-Memory Qdrant + sentence-transformers Top-K Retrieval

### Indexing Pipeline

```
index_items(items)
  │
  ├─ guard: empty list → return 0
  │
  ├─ _ensure_collection()
  │    └─ create_collection(VectorParams(size=embedder.vector_size, distance=COSINE))
  │       if not already exists
  │
  ├─ _item_to_document(item) for each item
  │    └─ joins non-blank fields: name_zh | name_en | category | brand | model
  │                                | ocr_text | landmark_name_en | aliases
  │
  ├─ embedder.embed(docs)   → list[list[float]]
  │
  └─ client.upsert(PointStruct(id=idx+1, vector=vec, payload={...}))
       └─ payload: {item_id, name_zh, name_en, category, landmark_name_en}
```

Point IDs are `idx + 1` (1-based). `item_id` in payload is `str(item["id"])` or `"item-{idx+1}"` if absent.

### Search Pipeline

```
search(query, *, top_k, category)
  │
  ├─ guard: not query.strip() or not _collection_ready → return []
  │
  ├─ embed([query]) → query_vec
  │
  ├─ optional: FieldCondition(key="category", match=MatchValue(value=category))
  │
  └─ query_points(collection, query=query_vec, limit=top_k, filter=..., with_payload=True)
       └─ map to list[InventorySearchHit]
            (item_id, score, name_zh, name_en, category, landmark_name_en)
```

Results are ordered by descending cosine score as returned by Qdrant. `top_k` is bounded 1–20 by the `SearchRequest` Pydantic validator (Requirement 12.3).

### Dependency Injection for Offline Testing

`SyntheticInventoryVectorStore.__init__` accepts `embedder` and `client` keyword arguments. Injecting a `_DeterministicConceptEmbedder` (a pure Python class satisfying `TextEmbedder`) and `QdrantClient(":memory:")` makes the full vector store stack testable without network access, GPU, or model downloads (Requirement 18.2, 18.5).

---

## Data Models

### `ImagePayload` (`app/schema.py`)

```
media_type : Literal["image/jpeg", "image/png", "image/webp"]
data       : str (min_length=1)
             field_validator: reject strings starting with "data:"
             (the validator strips whitespace before checking)
```

The `data` field must be raw base64. The `data:` URL prefix check aligns with the V1 Worker contract (Requirement 13.2). Actual base64 validity and zero-byte checks happen in `_decode_image_block()` at call time (Requirement 13.5, 13.6).

### `LandmarkContext`

```
id         : str (min_length=1)
name_zh    : str (min_length=1)
name_en    : str (min_length=1)
floor_name : str (default "")
```

Extra fields are ignored (`extra="ignore"`) to allow forward-compatibility with extended landmark payloads.

### `ExistingItemHint`

```
name_zh             : str
name_en             : str
status              : str (default "active")
grid_cells          : list[str] (default [])
spatial_relation_zh : str (default "")
```

### `VisionRequest`

```
mode         : Literal["sweep", "dual"] (default "sweep")
image        : ImagePayload
closeup      : ImagePayload | None (default None)
image_width  : int (gt=0, le=16384)
image_height : int (gt=0, le=16384)
landmark     : LandmarkContext
existing     : list[ExistingItemHint] (default [])
note         : str (default "")
```

E-handle labels (`E1`, `E2`, …) are assigned in `build_user_instructions()` by enumerating `req.existing` from index 1. The labels appear in the user instruction text block and must match `existing_items[].item_id` values returned by the model (Requirement 14.5).

### `VisionResponse` (dict returned by `analyze()`)

```
provider              : str  ("aws-bedrock")
model                 : str  (actual model used, may be fallback)
draft_only            : bool (always True)
human_review_required : bool (always True)
guardrail_applied     : bool (True iff guardrail_id is configured)
usage                 : {input_tokens, output_tokens, estimated_cost_usd}
elapsed_ms            : int
bedrock_latency_ms    : int
telemetry             : {logs_sent, metrics_sent}
scene_summary_zh      : str
scene_summary_en      : str
items                 : list[dict]
existing_items        : list[dict]
```

### `SearchRequest` (`app/main.py`)

```
query    : str (min_length=1)
top_k    : int (ge=1, le=20, default=3)
category : str | None (default None)
items    : list[dict] (default [])
```

### `InventorySearchHit` (`app/vector_store.py`)

```
item_id          : str
score            : float
name_zh          : str
name_en          : str
category         : str
landmark_name_en : str
```

Frozen dataclass, returned by `search()` and serialized via `dataclasses.asdict()` in the search endpoint.

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Human-Review Gate Invariant

*For any* valid `VisionRequest` and any stubbed Bedrock client that returns a well-formed `toolUse` response, `analyze()` SHALL return a dict where `draft_only is True` and `human_review_required is True`, with no input combination producing a response that omits or falsifies either field.

**Validates: Requirements 1.7, 11.3, 16.1, 16.2**

---

### Property 2: `data:` URL Prefix Rejection

*For any* string that starts with the prefix `"data:"` (after stripping leading whitespace), constructing an `ImagePayload` via `model_validate` SHALL raise a `ValueError`. Conversely, for any string that does not start with `"data:"`, the validator SHALL not raise for that reason.

**Validates: Requirements 13.2**

---

### Property 3: Search Results Are Top-K Ordered by Score

*For any* non-empty set of indexed items and any non-whitespace query string, `search(query, top_k=k)` SHALL return at most `k` hits and the hits SHALL be ordered by `score` in descending order (i.e., `hits[i].score >= hits[i+1].score` for all consecutive pairs).

**Validates: Requirements 9.1, 9.3**

---

### Property 4: Search Category Filter Excludes Other Categories

*For any* non-empty set of indexed items containing at least two distinct categories and any non-whitespace query string, `search(query, top_k=k, category=C)` SHALL return only hits where `hit.category == C`.

**Validates: Requirements 9.2**

---

### Property 5: Zero Token Cost Is Zero

*For any* model identifier string, `estimate_cost_usd(model_id, 0, 0)` SHALL return exactly `0.0`.

**Validates: Requirements 6.4**

---

### Property 6: Telemetry Emit Always Appends

*For any* `VisionTelemetryEvent` and any `TelemetryEmitter` (regardless of `emit_aws` flag), calling `emitter.emit(event)` SHALL append `event` to `emitter.events`, increasing `len(emitter.events)` by exactly 1.

**Validates: Requirements 6.1**

---

### Property 7: `guardrailConfig` Presence Tracks Configuration

*For any* `VisionRequest`, `build_converse_kwargs()` called with a non-empty `guardrail_id` SHALL include `guardrailConfig` with `trace="enabled"` in the returned dict. Called with `guardrail_id=None` or `guardrail_id=""`, it SHALL NOT include any `guardrailConfig` key.

**Validates: Requirements 4.1, 4.4**

---

### Property 8: Retryable Error Triggers Fallback Model

*For any* `VisionRequest` and any retryable error code in `{ThrottlingException, ModelNotReadyException, ResourceNotFoundException, ServiceUnavailableException}`, when the primary model raises that error and the fallback model returns a valid response, `analyze()` SHALL succeed and SHALL return the fallback model's identifier in the `model` field.

**Validates: Requirements 3.1, 3.2**

---

### Property 9: Sweep Mode Converse Kwargs Invariants

*For any* sweep-mode `VisionRequest`, `build_converse_kwargs()` SHALL produce kwargs where:
- `inferenceConfig["temperature"] == 0.0`
- `toolConfig["toolChoice"] == {"tool": {"name": "submit_inventory_draft"}}`
- Exactly one block in `messages[0]["content"]` is an image block (i.e., contains the key `"image"`)

**Validates: Requirements 1.1, 1.2, 1.8**

---

### Property 10: Whitespace-Only Query Returns Empty List

*For any* string composed entirely of whitespace characters (spaces, tabs, newlines), `search(query)` SHALL return an empty list without querying Qdrant, regardless of what items have been indexed.

**Validates: Requirements 9.4**

---

### Property 11: Cost Estimation Is Non-Negative

*For any* model identifier string and any non-negative integer token counts `(input_tokens, output_tokens)`, `estimate_cost_usd(model_id, input_tokens, output_tokens)` SHALL return a non-negative `float`. When either token count is positive, the result SHALL be strictly positive.

**Validates: Requirements 6.4, 6.5**

---

## Error Handling

### Image Validation Errors (400)

`_decode_image_block()` decodes the `ImagePayload.data` field using `base64.b64decode(validate=True)`. Two conditions raise `BedrockVisionError(400, "invalid_image")`:
- `binascii.Error` or `ValueError` from invalid base64 characters
- Decoded bytes have zero length

These are raised before the Bedrock call, consuming no inference budget.

### Guardrail Intervention (422)

After a successful `converse()` response, `analyze()` checks `stopReason` before attempting payload extraction. A guardrail or content-filter stop reason emits a blocked telemetry event and raises `BedrockVisionError(422, stop_reason)`. The FastAPI endpoint wraps this in a JSON error body that still carries `draft_only=true` and `human_review_required=true`.

### Bedrock API Errors (502 / 503)

The model candidate loop iterates candidates in order. `NoCredentialsError` and `AccessDeniedException` raise immediately (503) without consuming fallback attempts, since they indicate a configuration problem rather than transient capacity. All other `ClientError` codes that are not in `RETRYABLE_ERROR_CODES` also raise immediately (502). Once all candidates are exhausted, `BedrockVisionError(502, "api_error")` is raised with the last exception chained.

Unclassified `BotoCoreError` (non-`ClientError` boto exceptions such as connection timeouts) raise 502 immediately without retry.

### Schema Extraction Errors (502)

`_extract_structured_payload()` raises `BedrockVisionError(502, "invalid_output")` when neither a valid `toolUse` block nor parseable JSON text is present. Because `toolChoice` forces the model to call the tool, reaching the text-fallback path in production indicates an unexpected model behavior.

### CloudWatch Emission Failures (non-raising)

CloudWatch errors are caught per-path (`put_log_events`, `put_metric_data`) and downgraded to `logger.warning()`. The `emit()` return value reflects which paths succeeded (`logs_sent`, `metrics_sent`), but failures never propagate to callers.

### Pydantic Validation Errors (422 from FastAPI)

FastAPI automatically converts `ValidationError` from `VisionRequest` and `SearchRequest` into HTTP 422 responses. This covers: unsupported `media_type`, `data:` URL prefix, missing required fields, `image_width`/`image_height` out of range, invalid `mode`, `query` empty, `top_k` out of range.

---

## Testing Strategy

The test suite uses a dual approach: example-based unit tests for concrete behaviors and property-based tests for universal invariants.

### Property-Based Testing

Property-based testing is appropriate here because:
- The core functions (`build_converse_kwargs`, `_extract_structured_payload`, `estimate_cost_usd`, `_item_to_document`, `search`) are pure or near-pure with clear input/output contracts.
- The input spaces (request fields, model identifiers, item dicts, query strings) are large and varied.
- Many correctness properties hold universally (draft_only gate, guardrailConfig toggling, top-k ordering, cost sign).

**Library:** [`hypothesis`](https://hypothesis.readthedocs.io/) for Python. Each property test runs a minimum of 100 examples.

Tag format: `# Feature: enterprise-vision-backend, Property {N}: {short title}`

Properties to implement as property-based tests (from the Correctness Properties section above):

| Property | Target function / component |
|---|---|
| P1 — Human-review gate | `BedrockVisionAnalyzer.analyze()` with `Stubber` |
| P2 — `data:` prefix rejection | `ImagePayload` via `model_validate` |
| P3 — Top-K ordered by score | `SyntheticInventoryVectorStore.search()` |
| P4 — Category filter exclusivity | `SyntheticInventoryVectorStore.search()` |
| P5 — Zero-token cost is zero | `estimate_cost_usd()` |
| P6 — Emit always appends | `TelemetryEmitter.emit()` |
| P7 — `guardrailConfig` tracks config | `build_converse_kwargs()` |
| P8 — Retryable error fallback | `BedrockVisionAnalyzer.analyze()` with `Stubber` |
| P9 — Sweep kwargs invariants | `build_converse_kwargs()` |
| P10 — Whitespace query → empty | `SyntheticInventoryVectorStore.search()` |
| P11 — Cost non-negative | `estimate_cost_usd()` |

### Unit Tests (Example-Based)

- **`test_vision_unit.py`**: Covers success path with `Stubber`, dual-mode kwargs construction, guardrail intervention (422), PII redaction via `apply_text_guardrail`, FastAPI health and vision endpoint round-trip, `data:` URL rejection.
- **`test_vector_store_unit.py`**: Covers in-memory Qdrant top-K and category filter, `SentenceTransformerEmbedder` integration via monkeypatched `SentenceTransformer`, FastAPI search endpoint round-trip.

### Integration Tests

- **`test_bedrock_integration.py`**: Marked `@pytest.mark.integration`, skipped unless `RUN_AWS_INTEGRATION=1`. Tests live Bedrock Converse with the synthetic fixture PNG, verifies CloudWatch Logs/Metrics emission, and verifies live Guardrail PII anonymization. Uses only `Synthetic_Data` (Requirement 17.3).

### Offline Test Guarantees

All unit tests run without AWS credentials or external network access (Requirement 18):
- Bedrock Runtime: `botocore.stub.Stubber`
- CloudWatch Logs/Metrics: `Stubber` on injected `logs_client` and `cw_client`
- Qdrant: `QdrantClient(":memory:")`
- Embedder: `_DeterministicConceptEmbedder` (pure Python, no model download)
- FastAPI: `fastapi.testclient.TestClient`
