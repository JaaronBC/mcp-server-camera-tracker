from __future__ import annotations

from scripts.gpt41nano_feasibility_eval import _evaluate_basic_text_probe, _extract_assistant_text


def test_extract_assistant_text_from_string_content() -> None:
    content = "  hello from nano  "
    assert _extract_assistant_text(content) == "hello from nano"


def test_extract_assistant_text_from_list_content_parts() -> None:
    content = [
        {"type": "text", "text": "first part"},
        {"type": "text", "text": "second part"},
    ]
    assert _extract_assistant_text(content) == "first part\nsecond part"


def test_basic_text_probe_is_independent_of_json_or_contract() -> None:
    call_row = {
        "provider": {"completion": True},
        "raw_response": {
            "assistant_text_extracted": "plain text that is not strict decision JSON"
        },
        "result": {
            "error_code": "vlm_invalid_json_response",
            "contract_valid": False,
        },
    }

    assert _evaluate_basic_text_probe(call_row) is True


def test_basic_text_probe_fails_when_extracted_text_missing() -> None:
    call_row = {
        "provider": {"completion": True},
        "raw_response": {"assistant_text_extracted": None},
    }

    assert _evaluate_basic_text_probe(call_row) is False
