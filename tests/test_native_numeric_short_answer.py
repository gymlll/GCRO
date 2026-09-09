"""A native numeric answer keeps its exact JSON token without another model call."""

import pytest

from deployments.official_baselines import gcro_official_runtime as runtime


@pytest.mark.parametrize("number", [
    "2011", "-0", "0", "9007199254740993", "2011.0", "1e3", "-2.50E-3", "1e9999",
])
def test_native_json_number_preserves_the_original_lexeme(number):
    assert runtime.parse_short_answer_json('{"answer": ' + number + "}") == number


@pytest.mark.parametrize("answer", ["Paris", "no", "2011", "  7.00  "])
def test_native_string_answer_is_unchanged(answer):
    import json

    assert runtime.parse_short_answer_json(json.dumps({"answer": answer})) == answer.strip()


@pytest.mark.parametrize("raw", [
    '{"answer": true}', '{"answer": false}', '{"answer": null}',
    '{"answer": NaN}', '{"answer": Infinity}', '{"answer": -Infinity}',
    '{"answer": []}', '{"answer": {}}', '{"answer": ""}', '{"answer": "  "}',
    '{"answer": 2011, "reason": "year"}', '{"year": 2011}',
    '{"answer": 01}', '{"answer": +1}', '{"answer": 1.}', '{"answer": 2011',
    '2011', 'The answer is 2011.',
])
def test_non_answer_and_invalid_json_are_still_rejected(raw):
    with pytest.raises(runtime.RuntimeConfigurationError):
        runtime.parse_short_answer_json(raw)


def test_numeric_code_fence_uses_the_same_existing_envelope_policy():
    assert runtime.parse_short_answer_json('```json\n{"answer": 2011}\n```') == "2011"
