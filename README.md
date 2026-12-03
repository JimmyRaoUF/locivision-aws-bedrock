# LociVision AWS Bedrock Backend (V2 Enterprise Architecture)

Enterprise Python backend porting LociVision's structured Claude Vision inventory extractor from the V1 Cloudflare edge demo onto **Amazon Bedrock**, **Amazon Bedrock Guardrails**, **Amazon CloudWatch**, and **Qdrant + `sentence-transformers`** semantic retrieval — operating exclusively on **synthetic demo fixtures** and enforcing LociVision's draft-only human-review rule.

## Dual Architecture: V1 (Public Edge Demo) vs. V2 (Enterprise AWS Bedrock)

| Dimension | V1 (`cloudflare-worker/` Live Demo) | V2 (`aws-bedrock-backend/` Enterprise Repo) |
| --- | --- | --- |
| Role | Public interactive static demo (zero personal data, Pyodide + Worker proxy) | Cloud-governed enterprise AI backend inside an AWS account boundary |
| Model Inference | Direct Anthropic Messages API (`api.anthropic.com`) | **Amazon Bedrock** Runtime `converse()` (`us.anthropic.claude-sonnet-4-6`, fallback `global.anthropic.claude-haiku-4-5-20251001-v1:0`) |
| Schema Enforcement | `output_config.format` (`VISION_SCHEMA`) | Bedrock `toolConfig` + `toolChoice` (`submit_inventory_draft`) + human-review gate |
| Safety & PII Governance | Prompt-level rules + Cloudflare KV per-IP rate limit | Native **Bedrock Guardrails** (`guardrailConfig` + `ApplyGuardrail` PII anonymization/blocking) |
| Observability | Cloudflare Worker invocation logs | **CloudWatch Logs** (JSON telemetry) + **CloudWatch Metrics** (latency, tokens, estimated USD cost, interventions) |
| Vector Retrieval | In-browser search over synthetic seed | **Qdrant** Top-K cosine similarity + Hugging Face **`sentence-transformers`** embeddings with category filters |

## Privacy & Synthetic-Data Boundary

- The primary `home-memory-palace` repository remains **private** because its `main` branch contains personal notes and photos.
- This standalone repository (`locivision-aws-bedrock`) contains **zero** personal history, secrets, or real household data; all fixtures (`tests/fixtures/synthetic_shelf_grid.png`) and test items are 100% synthetic.

## Local Setup (Never Commit `.env` or AWS Credentials)

1. Attach `iam_policy_minimal.json` to a CLI-only IAM user (`bedrock:*`, `aws-marketplace:Subscribe` / `ViewSubscriptions`, `logs:*`, `cloudwatch:PutMetricData`).
2. Set a monthly billing budget cap (e.g., $10) in AWS Budgets.
3. In the AWS Console (**Amazon Bedrock** -> Playgrounds, `us-east-1`), complete the one-time Anthropic First-Time Use (FTU) form.
4. Configure local credentials and create the Guardrail:

```bash
aws configure
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_guardrail.py
cp .env.example .env  # fill BEDROCK_GUARDRAIL_ID and BEDROCK_GUARDRAIL_VERSION
```

## Verification

Offline unit suite (`botocore.stub.Stubber`, in-memory `QdrantClient(":memory:")`, and FastAPI `TestClient`, zero AWS charges):

```bash
.venv/bin/pytest -m "not integration" -v
```

Live AWS verification against Amazon Bedrock (`us.anthropic.claude-sonnet-4-6`), Bedrock Guardrails, and CloudWatch Logs/Metrics:

```bash
RUN_AWS_INTEGRATION=1 BEDROCK_GUARDRAIL_ID=<id> BEDROCK_GUARDRAIL_VERSION=1 .venv/bin/pytest -m integration -v
```
