from __future__ import annotations

import runpy
from pathlib import Path

import pytest

MODULE = runpy.run_path(str(Path(__file__).parents[1] / "scripts/run_model_annotation.py"))


def test_blinding_excludes_gold_method_human_and_verifier_fields():
    row = {
        "question": "Where was Alice born?",
        "answer_claim": "Paris",
        "retrieved_evidence": ["Alice was born in Paris."],
        "gold_answer": "Paris",
        "method": "gcro",
        "human_supported": True,
        "entailment_score": 0.99,
    }
    assert MODULE["annotation_input"](row, "reliability") == {
        key: row[key] for key in ("question", "answer_claim", "retrieved_evidence")
    }


def test_credentials_are_not_shell_evaluated(tmp_path):
    marker = tmp_path / "should_not_exist"
    config = tmp_path / ".env"
    config.write_text(
        f'base_url_OpenAI="https://api.example.invalid/v1"\n'
        f'api_key_OpenAI="$(touch {marker})"\nmodel_name=other-model\n'
    )
    endpoint, secret = MODULE["read_credentials"](config)
    assert endpoint == "https://api.example.invalid/v1/chat/completions"
    assert secret.startswith("$(touch")
    assert not marker.exists()
    assert MODULE["MODEL"] == "deepseek-v4-pro"


def test_credential_error_does_not_echo_secret_or_url(tmp_path):
    config = tmp_path / ".env"
    config.write_text("base_url_OpenAI=https://secret@host.invalid\napi_key_OpenAI=TOPSECRET")
    with pytest.raises(ValueError) as failure:
        MODULE["read_credentials"](config)
    assert "TOPSECRET" not in str(failure.value)
    assert "secret@" not in str(failure.value)


def test_ambiguous_labels_remain_null_and_integer_boolean_is_rejected():
    MODULE["validate_label"]({"supported": None, "reason": "Uninterpretable"}, "reliability")
    with pytest.raises(ValueError):
        MODULE["validate_label"]({"supported": 1, "reason": "Unsupported format"}, "reliability")
