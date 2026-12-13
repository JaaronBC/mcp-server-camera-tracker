# Offline Multimodal Image Payload Forensic Audit (2026-12-13)

- Evaluation status: **Paused** (`48`-attempt matched Tracking Agent evaluation not executed).
- Provider-call status: **Zero additional provider calls** for this audit.
- Production impact: **None** (evaluation-only analysis and harness-only classification fix).

---

## Phase 1 — Image construction verification

Evidence source:

- `scripts/bounded_direct_multimodal_endpoint_compat_eval.py`

Verified constants and construction:

- Base64 image literal: `RED_SQUARE_IMAGE_BASE64`
- Data URL: `RED_SQUARE_DATA_URL = data:image/png;base64,<base64>`

Offline byte-level verification (from harness constant):

- Raw decoded bytes length: `70`
- SHA-256 (raw): `a8a7f86f59c3d7715bc7c06d4a41c49b2721e58cd2631b19e3ab54d98145ab45`
- MD5 (raw): `b94bdc97b084b1241edbe651f939e958`
- Base64 decode → encode → decode byte equivalence: `True`
- SHA/MD5 pre/post decode-equivalent: `True`
- PNG signature valid: `True`
- Parsed dimensions from PNG header: `1 x 1`
- Pillow openability: `True` (`format=PNG`, `mode=RGB`, `size=(1, 1)`)
- Double-encoding evidence: **none** (attempting second decode on raw bytes fails as expected)
- Data URL prefix correctness: `data:image/png;base64,` confirmed.

Cross-endpoint image byte equivalence (built payloads from `_build_request`):

- `responses` (`input_image` data URL) decoded bytes hash = source hash.
- `chat.completions` (`image_url.url` data URL) decoded bytes hash = source hash.
- `messages` (`source.data` base64) decoded bytes hash = source hash.

Conclusion (Phase 1): **No image-byte construction defect identified.**

---

## Phase 2 — Endpoint serialization audit

Evidence sources:

- Harness serializers in `scripts/bounded_direct_multimodal_endpoint_compat_eval.py`:
  - `_build_responses_payload`
  - `_build_messages_payload`
  - `_build_chat_payload`
- Archived attempt artifacts:
  - `docs/experiments/bounded_direct_multimodal_endpoint_compat_eval_20261213_054706/raw/attempt_rows.json`
  - `docs/experiments/bounded_direct_multimodal_endpoint_compat_eval_20261213_054214/raw/attempt_rows.jsonl`

Serialized representations audited:

1. **Nano Responses** (`/responses`)
   - Content shape: `[{"type":"input_text"}, {"type":"input_image","image_url":"data:image/png;base64,..."}]`
   - JSON mode for image+json: `text.format.type=json_object`
   - Strict mode: `text.format.type=json_schema` with strict schema object.

2. **Claude Messages** (`/messages`)
   - Content shape: `[{"type":"text"}, {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}]`
   - Header includes `anthropic-version: 2023-06-01`.
   - No unsupported strict-schema parameter injected into `messages` payload.

3. **Successful Gemini Responses**
   - Same `responses` image transport (`input_image` with identical data URL bytes).
   - `b5` (`image_json_object`) and `b6` (`image_strict_schema`) succeed (`HTTP 200`, classified success).

4. **Successful Gemma Chat**
   - `chat.completions` with `image_url.url` data URL and `response_format.type=json_object`.
   - Successful `HTTP 200` on `c_json_1` / `c_json_2`.

Archived error details (exact classes):

- Nano Responses image probes: `HTTP 400`, `invalid_request_error`, message includes
  - `The image data you provided does not represent a valid image`
  - parameter context: `input`
- Claude Messages image probes: `HTTP 400`, `invalid_request_error`, message includes
  - `Could not process image`
  - detail: `error_code=media_processing_failed`
  - path: `messages.0.content.1`

Important artifact limitation:

- Compatibility runs archive `request_representation` metadata, not full raw outbound request JSON blobs.
- Full payload equality checks were reconstructed deterministically from the exact harness builder functions.

Conclusion (Phase 2):

- **No concrete harness serialization defect was proven** in image bytes, MIME placement, base64 placement, or endpoint content structure.
- Failures are consistent with model-route/gateway-side image processing on specific deployments.

---

## Phase 3 — Classification correction

Finding:

- Plain-text probes that did **not** request JSON were being labeled `json_generation_failure` because JSON parsing was applied unconditionally to extracted text.

Evidence examples from archived rows (pre-fix behavior):

- `a1_nano_responses_text`: `HTTP 200`, extracted text (`"Blue"`/`"Yellow"`), classified `json_generation_failure`.
- `d_diag_gpt-4.1-nano_responses_text_control`: `HTTP 200`, extracted text, classified `json_generation_failure`.
- `b4_gemini_responses_image_understanding`: `HTTP 200`, visual correctness `true`, classified `json_generation_failure`.

Correction applied (evaluation-only harness):

- File: `scripts/bounded_direct_multimodal_endpoint_compat_eval.py`
- Added `_compute_contract_validation(spec, extracted)`.
- JSON/schema validation now runs only when `spec.expect_json == True`.

Interpretation rules now preserved:

- Plain text probe success is no longer treated as JSON-generation failure.
- Image+JSON request rejected before inference is not used as evidence that the model cannot generate JSON.

Historical Nano Chat JSON capability preserved:

- From `docs/experiments/gpt41nano_feasibility_eval_20261212_221048/artifacts/call_rows.jsonl`:
  - Phase `phase2_compatibility`, call `json_generation`, `response_format={"type":"json_object"}`
  - `provider.completion=true`, `raw_response.json_parse_success=true`.

---

## Phase 4 — Offline regression tests

Added tests (no provider calls):

- `tests/test_bounded_direct_multimodal_endpoint_compat_eval.py`

Coverage added:

- Image encoding and decode/encode roundtrip integrity.
- Pillow openability and dimensions for the embedded PNG.
- Equivalent decoded image bytes across `responses`, `chat.completions`, and `messages` representations.
- Endpoint-specific payload structure checks (including `messages` image source fields and `responses` `input_image` shape).
- Correct classification behavior for plain text probes with `expect_json=False`.

Execution:

- `python -m pytest -q tests/test_bounded_direct_multimodal_endpoint_compat_eval.py`
- Result: `4 passed`.

---

## Phase 5 — Final recommendation

### A-E classification (independent)

- **GPT-4.1-nano (Responses image probes): D**
  - Correct request representation and valid image bytes established offline.
  - Archived provider/gateway returned image-processing rejection (`HTTP 400 invalid image`) on image attempts.
  - No conclusive evidence yet that deployment permanently lacks vision support; unresolved provider-side image processing failure remains.

- **Claude Haiku 5.5 (Messages image probes): D**
  - Correct Anthropic-style base64 image representation established offline.
  - Archived provider/gateway returned `media_processing_failed` at image content path.
  - No concrete harness serialization defect identified; unresolved provider-side image processing failure remains.

### Shortlist and pause decision

- Keep matched `48`-attempt evaluation **paused** pending this report review.
- Since no concrete image-serialization defect or documented alternate gateway representation was identified, retain the current four-model shortlist for now.

### Optional approval-gated four-attempt diagnostic (not executed)

If explicitly approved, run at most four corrected confirmation attempts:

1. Nano Responses image understanding.
2. Nano Responses image + JSON.
3. Claude Messages image understanding.
4. Claude Messages image + JSON.

Stop rule: stop a candidate immediately if its corrected image request fails.
