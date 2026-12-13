from __future__ import annotations

import base64
import hashlib
import io

import pytest

from scripts.bounded_direct_multimodal_endpoint_compat_eval import (
    ProbeSpec,
    RED_SQUARE_DATA_URL,
    RED_SQUARE_IMAGE_BASE64,
    _build_request,
    _classification,
    _compute_contract_validation,
)


def _decode_data_url_payload(data_url: str) -> bytes:
    prefix, encoded = data_url.split(",", 1)
    assert prefix == "data:image/png;base64"
    return base64.b64decode(encoded, validate=True)


def test_image_payload_roundtrip_integrity_and_pillow_open() -> None:
    raw_bytes = base64.b64decode(RED_SQUARE_IMAGE_BASE64, validate=True)
    roundtrip = base64.b64decode(base64.b64encode(raw_bytes), validate=True)

    assert raw_bytes == roundtrip
    assert hashlib.sha256(raw_bytes).hexdigest() == hashlib.sha256(roundtrip).hexdigest()
    assert RED_SQUARE_DATA_URL.startswith("data:image/png;base64,")

    image = pytest.importorskip("PIL.Image")
    opened = image.open(io.BytesIO(raw_bytes))
    opened.load()
    assert opened.format == "PNG"
    assert opened.size == (1, 1)


def test_equivalent_image_bytes_across_endpoint_representations() -> None:
    source_bytes = base64.b64decode(RED_SQUARE_IMAGE_BASE64, validate=True)

    responses_spec = ProbeSpec("stage", "nano_img", "gpt-4.1-nano", "responses", "image_understanding", True, False, False)
    chat_spec = ProbeSpec("stage", "gemma_img", "gemma-4-12B-it", "chat", "image_json_object", True, True, False)
    messages_spec = ProbeSpec("stage", "haiku_img", "claude-haiku-5.5", "messages", "image_understanding", True, False, False)

    _, responses_payload, _, _ = _build_request(responses_spec)
    _, chat_payload, _, _ = _build_request(chat_spec)
    _, messages_payload, _, _ = _build_request(messages_spec)

    responses_bytes = _decode_data_url_payload(responses_payload["input"][0]["content"][1]["image_url"])
    chat_bytes = _decode_data_url_payload(chat_payload["messages"][0]["content"][1]["image_url"]["url"])
    messages_bytes = base64.b64decode(messages_payload["messages"][0]["content"][1]["source"]["data"], validate=True)

    assert responses_bytes == source_bytes
    assert chat_bytes == source_bytes
    assert messages_bytes == source_bytes


def test_endpoint_specific_payload_shapes() -> None:
    nano_spec = ProbeSpec("stage", "nano_json", "gpt-4.1-nano", "responses", "image_json_object", True, True, False)
    haiku_spec = ProbeSpec("stage", "haiku_img", "claude-haiku-5.5", "messages", "image_understanding", True, False, False)

    nano_endpoint, nano_payload, _, _ = _build_request(nano_spec)
    haiku_endpoint, haiku_payload, haiku_headers, _ = _build_request(haiku_spec)

    assert nano_endpoint == "/responses"
    assert nano_payload["input"][0]["content"][0]["type"] == "input_text"
    assert nano_payload["input"][0]["content"][1]["type"] == "input_image"
    assert isinstance(nano_payload["input"][0]["content"][1]["image_url"], str)
    assert nano_payload["text"]["format"]["type"] == "json_object"

    assert haiku_endpoint == "/messages"
    assert haiku_headers["anthropic-version"] == "2023-06-01"
    assert haiku_payload["messages"][0]["content"][1]["type"] == "image"
    assert haiku_payload["messages"][0]["content"][1]["source"]["type"] == "base64"
    assert haiku_payload["messages"][0]["content"][1]["source"]["media_type"] == "image/png"


def test_plain_text_probe_not_classified_as_json_failure() -> None:
    spec = ProbeSpec("stage", "nano_text", "gpt-4.1-nano", "responses", "text_basic", False, False, False)
    extracted = "Yellow"

    json_valid, schema_valid, json_validation_error = _compute_contract_validation(spec, extracted)
    assert json_valid is None
    assert schema_valid is None
    assert json_validation_error is None

    cls = _classification(
        http_status=200,
        timeout=False,
        truncation=False,
        extracted=extracted,
        visual_correct=None,
        json_valid=json_valid,
        schema_valid=schema_valid,
        raw_error_text=None,
        strict_schema=False,
    )
    assert cls == "success"
