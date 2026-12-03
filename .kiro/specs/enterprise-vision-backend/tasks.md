# Implementation Plan: Enterprise Vision Backend

## Overview

The core implementation already exists across `app/schema.py`, `app/bedrock_vision.py`, `app/telemetry.py`, `app/vector_store.py`, and `app/main.py`. The existing example-based unit test suite covers the happy path, guardrail intervention, model fallback, PII redaction, and FastAPI round-trips. This plan focuses on hardening that implementation by adding property-based tests (Hypothesis) for every correctness property stated in the design, filling gaps in endpoint contract coverage, and providing a safeguard that prevents accidental live AWS calls in the unit suite.

## Tasks

- [ ] 1. Schema and Validation Hardening
  - [ ] 1.1 Write property-based tests for VISION_SCHEMA invariants
    - Add `tests/test_schema_properties.py`
    - Use `hypothesis` with `st.fixed_dictionaries` / `st.from_schema` to generate item dicts
    - Assert every generated item that satisfies `VISION_SCHEMA` contains all 20 required fields listed in `app/schema.py`
    - Assert that adding an extra key to an item dict causes the Bedrock `toolConfig` schema to reject it (`"additionalProperties": false`)
    - Assert `category` values outside the 17-value enum are invalid under `VISION_SCHEMA`
    - Assert `grid_cells` values outside the 16-cell enum are invalid under `VISION_SCHEMA`
    - _Requirements: 15.1, 15.2, 15.3, 15.7_
    - _Design section: "Bedrock Converse toolConfig Schema Enforcement"_

  - [ ]* 1.2 Write property-based tests for `ImagePayload` validation
    - File: `tests/test_schema_properties.py`
    - **Property 2: `data:` URL Prefix Rejection** — for any string starting with `"data:"` (after whitespace strip), `ImagePayload.model_validate({"media_type": "image/png", "data": s})` must raise `ValueError`; for any string not starting with `"data:"`, it must not raise for that reason
    - Assert all three media types in `IMAGE_MEDIA_TYPES` are accepted; any other string is rejected
    - Assert round-trip: encode random bytes to base64, construct `ImagePayload`, decode `data` → original bytes
    - _Requirements: 13.1, 13.2, 13.3_
    - _Design section: "Data Models — ImagePayload"_

  - [ ]* 1.3 Write property-based test for `build_user_instructions`
    - File: `tests/test_schema_properties.py`
    - For any `VisionRequest`, output must contain `landmark.id`, `landmark.name_zh`, `landmark.name_en`
    - For `mode="dual"`, output must contain the word `"dual"` (case-insensitive)
    - For each `ExistingItemHint` in `existing`, output must contain the corresponding `E{idx}` handle
    - _Requirements: 2.4, 14.3, 14.5_
    - _Design section: "Components and Interfaces — HTTP Layer"_

- [ ] 2. Bedrock Converse `toolConfig` Enforcement Tests
  - [ ] 2.1 Write property-based test for `toolChoice` invariant in `build_converse_kwargs`
    - File: `tests/test_bedrock_properties.py`
    - **Property 9 (partial): `toolChoice` invariant** — for any valid `VisionRequest` and any non-empty `model_id` string, `build_converse_kwargs()` returns a dict where `kwargs["toolConfig"]["toolChoice"] == {"tool": {"name": "submit_inventory_draft"}}`
    - Also assert `kwargs["inferenceConfig"]["temperature"] == 0.0` (Property 9 invariant)
    - _Requirements: 1.2, 1.8_
    - _Design section: "Bedrock Converse toolConfig Schema Enforcement", Property 9_

  - [ ]* 2.2 Write property-based test for `guardrailConfig` presence tracking
    - File: `tests/test_bedrock_properties.py`
    - **Property 7: `guardrailConfig` Tracks Configuration** — for any non-empty `guardrail_id`, kwargs includes `guardrailConfig` with `trace="enabled"`; for `guardrail_id=None` or `""`, kwargs has no `guardrailConfig` key
    - _Requirements: 4.1, 4.4_
    - _Design section: "Bedrock Guardrails — PII / Content Filtering", Property 7_

  - [ ]* 2.3 Write property-based test for image block count per mode
    - File: `tests/test_bedrock_properties.py`
    - **Property 9 (image block count)** — sweep mode produces exactly 1 image block in `messages[0]["content"]`; dual mode with a valid `closeup` produces exactly 2 image blocks
    - _Requirements: 1.1, 2.1, 2.3_
    - _Design section: "Components and Interfaces — Inference Layer", Property 9_

- [ ] 3. Telemetry Correctness Properties
  - [ ] 3.1 Write property-based tests for `estimate_cost_usd`
    - File: `tests/test_telemetry_properties.py`
    - **Property 5: Zero Token Cost Is Zero** — `estimate_cost_usd(any_model_id, 0, 0) == 0.0`
    - **Property 11: Cost Estimation Is Non-Negative** — for any model identifier and non-negative integer token counts, result is `>= 0.0`; when either count is positive, result is `> 0.0`
    - Assert monotonicity: increasing `input_tokens` or `output_tokens` never decreases the returned cost
    - _Requirements: 6.4, 6.5_
    - _Design section: "CloudWatch Observability — Cost Estimation", Properties 5 and 11_

  - [ ]* 3.2 Write property-based test for `TelemetryEmitter.emit()` append invariant
    - File: `tests/test_telemetry_properties.py`
    - **Property 6: Telemetry Emit Always Appends** — for any `VisionTelemetryEvent` and any `TelemetryEmitter` (both `emit_aws=True` and `emit_aws=False`), calling `emitter.emit(event)` increases `len(emitter.events)` by exactly 1; use `emit_aws=False` to avoid real AWS calls
    - _Requirements: 6.1_
    - _Design section: "CloudWatch Observability — Emission Paths", Property 6_

  - [ ] 3.3 Verify existing Stubber test covers all 6 CloudWatch metric names
    - File: `tests/test_vision_unit.py`, function `test_analyze_success_with_botocore_stubber_and_cloudwatch_telemetry`
    - Inspect the `MetricData` list captured by the `cw_stub` response
    - Assert the set of `MetricName` values equals `{"VisionLatencyMs", "InputTokens", "OutputTokens", "EstimatedCostUsd", "GuardrailIntervention", "VisionError"}`
    - Add or update the assertion in the existing test; do not duplicate the Stubber setup
    - _Requirements: 7.2_
    - _Design section: "CloudWatch Observability — CloudWatch Metrics"_

- [ ] 4. Qdrant Vector Store Property Tests
  - [ ] 4.1 Write property-based test for Top-K ordering
    - File: `tests/test_vector_store_properties.py`
    - **Property 3: Search Results Are Top-K Ordered by Score** — for any non-empty list of items (using `_DeterministicConceptEmbedder` from `test_vector_store_unit.py`) and any non-whitespace query string, `search(query, top_k=k)` returns at most `k` hits and `hits[i].score >= hits[i+1].score` for all consecutive pairs
    - Use `hypothesis` `st.lists` over the `SYNTHETIC_ITEMS` fixture with `min_size=1`
    - _Requirements: 9.1, 9.3_
    - _Design section: "In-Memory Qdrant + sentence-transformers Top-K Retrieval — Search Pipeline", Property 3_

  - [ ]* 4.2 Write property-based test for category filter exclusivity
    - File: `tests/test_vector_store_properties.py`
    - **Property 4: Search Category Filter Excludes Other Categories** — for any item list containing at least two distinct categories and any non-whitespace query, `search(query, category=C)` returns only hits where `hit.category == C`
    - _Requirements: 9.2_
    - _Design section: "In-Memory Qdrant + sentence-transformers Top-K Retrieval — Search Pipeline", Property 4_

  - [ ]* 4.3 Write property-based test for whitespace-only query guard
    - File: `tests/test_vector_store_properties.py`
    - **Property 10: Whitespace-Only Query Returns Empty List** — for any string composed entirely of whitespace characters (`st.text(alphabet=" \t\n", min_size=1)`), `search(query)` returns `[]` without querying Qdrant, regardless of what items have been indexed
    - _Requirements: 9.4_
    - _Design section: "In-Memory Qdrant + sentence-transformers Top-K Retrieval — Search Pipeline", Property 10_

  - [ ]* 4.4 Write property-based test for empty `index_items` guard
    - File: `tests/test_vector_store_properties.py`
    - Assert `index_items([])` returns `0` for any `SyntheticInventoryVectorStore` instance
    - Assert that after calling only `index_items([])`, `search("any query")` returns `[]` (collection not ready)
    - _Requirements: 8.5, 9.5_
    - _Design section: "In-Memory Qdrant + sentence-transformers Top-K Retrieval — Indexing Pipeline"_

- [ ] 5. FastAPI Endpoint Contract Tests
  - [ ] 5.1 Verify `/api/health` guardrail_configured field
    - File: `tests/test_vision_unit.py`
    - Add a parametrized test: when `BedrockVisionAnalyzer` is constructed with `guardrail_id="gr-test"`, health response has `guardrail_configured=True`; with `guardrail_id=None`, it has `guardrail_configured=False`
    - Use `monkeypatch` to swap `get_analyzer` as the existing test does
    - _Requirements: 10.1, 10.2, 10.3_
    - _Design section: "Components and Interfaces — HTTP Layer"_

  - [ ] 5.2 Verify `/api/vision` returns HTTP 422 on guardrail intervention
    - File: `tests/test_vision_unit.py`
    - Use `Stubber` to return a response with `stopReason="guardrail_intervened"` (the stub payload already exists in `test_analyze_halts_with_422_when_guardrail_intervenes` — add a matching FastAPI-level assertion)
    - Assert HTTP status code is 422, response body has `reason="guardrail_intervened"`, `draft_only=True`, `human_review_required=True`
    - _Requirements: 4.2, 11.2, 16.3_
    - _Design section: "Error Handling — Guardrail Intervention (422)"_

  - [ ] 5.3 Verify `/api/search` enforces `top_k` range
    - File: `tests/test_vector_store_unit.py`
    - Assert `POST /api/search` with `{"query": "test", "top_k": 0, "items": []}` returns HTTP 422
    - Assert `POST /api/search` with `{"query": "test", "top_k": 21, "items": []}` returns HTTP 422
    - Assert `POST /api/search` with `{"query": "test", "top_k": 20, "items": []}` returns HTTP 200
    - _Requirements: 12.3, 12.4_
    - _Design section: "Data Models — SearchRequest"_

  - [ ] 5.4 Verify `/api/vision` propagates `BedrockVisionError.status` and error body fields
    - File: `tests/test_vision_unit.py`
    - Use `Stubber` to trigger `NoCredentialsError` (503) and an `invalid_output` scenario (502)
    - For each: assert HTTP status matches `BedrockVisionError.status`, body contains `draft_only=True`, `human_review_required=True`, and `reason`
    - _Requirements: 11.2, 11.3, 16.3_
    - _Design section: "Error Handling", "Components and Interfaces — HTTP Layer"_

- [ ] 6. Checkpoint — Offline suite gate
  - Ensure all tests pass with `pytest -m "not integration" -v --tb=short`. Ask the user if any failures arise.

- [ ] 7. Integration Verification (live AWS, manual)
  - [ ] 7.1 Run live Bedrock converse test
    - Execute `RUN_AWS_INTEGRATION=1 pytest -m integration -v -k test_live_bedrock_converse_and_cloudwatch_telemetry`
    - Assert `result["items"]` is non-empty, `result["telemetry"]["logs_sent"] is True`, `result["telemetry"]["metrics_sent"] is True`
    - File under test: `tests/test_bedrock_integration.py::test_live_bedrock_converse_and_cloudwatch_telemetry`
    - _Requirements: 1.7, 7.1, 7.2_
    - _Design section: "Testing Strategy — Integration Tests"_

  - [ ] 7.2 Run live Guardrail PII anonymization test
    - Execute `RUN_AWS_INTEGRATION=1 BEDROCK_GUARDRAIL_ID=<id> pytest -m integration -v -k test_live_bedrock_guardrail_pii_anonymization`
    - Assert `{EMAIL}` and `{PHONE}` tokens appear in output; assert original address is absent
    - File under test: `tests/test_bedrock_integration.py::test_live_bedrock_guardrail_pii_anonymization`
    - _Requirements: 5.1, 5.2, 17.4_
    - _Design section: "Bedrock Guardrails — PII / Content Filtering"_

  - [ ] 7.3 Verify IAM policy completeness
    - Read `iam_policy_minimal.json` and assert it grants all of: `bedrock:InvokeModel`, `bedrock:ApplyGuardrail`, `logs:CreateLogGroup`, `logs:CreateLogStream`, `logs:PutLogEvents`, `cloudwatch:PutMetricData`
    - Add a unit-level test in `tests/test_iam_policy.py` that loads the JSON file and checks the `Action` list
    - _Requirements: 7.1, 7.2, 4.1, 5.1_
    - _Design section: "Components and Interfaces — AWS Services"_

- [ ] 8. Offline Test Suite Guard
  - [ ] 8.1 Confirm offline suite produces zero live AWS calls
    - Run `pytest -m "not integration" -v` and confirm no `botocore` network calls are made outside `Stubber` scope
    - Verify via the guard fixture introduced in 8.2
    - _Requirements: 18.1, 18.4_
    - _Design section: "Testing Strategy — Offline Test Guarantees"_

  - [ ] 8.2 Add `conftest.py` guard fixture to intercept unguarded `boto3.client` calls
    - Create `tests/conftest.py`
    - Add a session-scoped autouse fixture `no_live_boto3` that monkeypatches `boto3.client` to raise `RuntimeError("boto3.client called without Stubber — live AWS call blocked in unit tests")` for any client type
    - Gate the fixture so it is active only when the `integration` pytest mark is NOT selected (check `request.config.getoption("-m")` or use a custom `pytest.ini` marker guard)
    - Existing Stubber-based tests must continue to pass because they inject pre-constructed clients directly into constructors and never call `boto3.client` after the patch is active
    - _Requirements: 18.1, 18.6_
    - _Design section: "Testing Strategy — Offline Test Guarantees"_

- [ ] 9. Final Checkpoint — Full suite green
  - Run `pytest -m "not integration" -v --tb=short` with the new guard fixture active.
  - Confirm zero failures and zero unexpected skips. Ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Property-based tests use the `hypothesis` library; run at least 100 examples per property (`@settings(max_examples=100)`)
- The `_DeterministicConceptEmbedder` defined in `tests/test_vector_store_unit.py` should be extracted to a shared fixture or helper module so property test files can import it without duplication
- Each property test file should include the tag comment `# Feature: enterprise-vision-backend, Property N: <title>` above each `@given` test function, matching the property numbers in `design.md`
- Integration tests (Group 7) require `RUN_AWS_INTEGRATION=1` and valid AWS credentials; they are never run in CI
- The `conftest.py` guard (Task 8.2) must not break the existing test files; verify by running the full offline suite after adding it

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2", "1.3", "2.1"] },
    { "id": 2, "tasks": ["2.2", "2.3", "3.1"] },
    { "id": 3, "tasks": ["3.2", "3.3", "4.1"] },
    { "id": 4, "tasks": ["4.2", "4.3", "4.4"] },
    { "id": 5, "tasks": ["5.1", "5.2", "5.3", "5.4"] },
    { "id": 6, "tasks": ["8.2"] },
    { "id": 7, "tasks": ["8.1", "6"] },
    { "id": 8, "tasks": ["7.1", "7.2", "7.3"] },
    { "id": 9, "tasks": ["9"] }
  ]
}
```
