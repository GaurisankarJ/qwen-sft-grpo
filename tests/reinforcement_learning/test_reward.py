import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reinforcement_learning import reward  # noqa: E402


class FakeTokenizer:
    eos_token = "<eos>"


def _valid_response_body(answer: str = "\\boxed{42}") -> str:
    return (
        "<think>reasoning</think>"
        "<search>q</search><result>r</result>"
        f"<answer>{answer}</answer>"
    )


def test_validate_format_success():
    ok, reason = reward.validate_format(_valid_response_body())
    assert ok is True
    assert reason == "format is correct"


def test_validate_format_fails_when_think_not_paired():
    ok, reason = reward.validate_format("<think><answer>\\boxed{1}</answer>")
    assert ok is False
    assert "not paired" in reason


def test_validate_format_fails_when_boxed_missing():
    ok, reason = reward.validate_format(
        "<think>x</think><answer>plain answer</answer>"
    )
    assert ok is False
    assert "\\boxed{}" in reason


def test_extract_answer_returns_none_when_tag_missing():
    assert reward.extract_answer("no answer tag") is None


def test_extract_answer_returns_inner_content():
    assert reward.extract_answer("<answer>hello</answer>") == "hello"


def test_remove_boxed_supports_space_variant():
    assert reward.remove_boxed("\\boxed 123") == "123"


def test_remove_boxed_brace_variant():
    assert reward.remove_boxed("\\boxed{123}") == "123"


def test_last_boxed_only_string_returns_last_boxed():
    s = "x \\boxed{1} y \\boxed{2}"
    assert reward.last_boxed_only_string(s) == "\\boxed{2}"


def test_normalize_answer_removes_articles_punc_and_case():
    assert reward.normalize_answer("The, Quick! Fox") == "quick fox"


def test_get_f1_score_exact_match_is_one():
    assert reward.get_f1_score("Paris", "paris") == pytest.approx(1.0)


def test_get_f1_score_yes_no_mismatch_is_zero():
    assert reward.get_f1_score("yes", "no") == 0


def test_compute_score_bad_format_returns_zero():
    tokenizer = FakeTokenizer()
    solution = "<|im_start|>assistant\ninvalid format"
    score, reason = reward.compute_score(tokenizer, solution, "42")
    assert score == 0
    assert "bad format" in reason


def test_compute_score_over_length_when_eos_missing():
    tokenizer = FakeTokenizer()
    response = _valid_response_body("\\boxed{42}")
    solution = f"<|im_start|>assistant\n{response}"
    score, reason = reward.compute_score(tokenizer, solution, "42")
    assert score == 0
    assert reason == "over length"


def test_compute_score_correct_answer_returns_positive_f1():
    tokenizer = FakeTokenizer()
    response = _valid_response_body("\\boxed{42}") + tokenizer.eos_token
    solution = f"<|im_start|>assistant\n{response}"
    score, reason = reward.compute_score(tokenizer, solution, "42")
    assert score > 0
    assert "correct answer" in reason


def test_compute_score_wrong_answer_with_good_format_returns_small_reward():
    tokenizer = FakeTokenizer()
    response = _valid_response_body("\\boxed{99}") + tokenizer.eos_token
    solution = f"<|im_start|>assistant\n{response}"
    score, reason = reward.compute_score(tokenizer, solution, "42")
    assert score == pytest.approx(0.1)
    assert "wrong answer but good format" in reason


def test_compute_score_find_box_error_branch(monkeypatch):
    tokenizer = FakeTokenizer()
    response = _valid_response_body("\\boxed{42}") + tokenizer.eos_token
    solution = f"<|im_start|>assistant\n{response}"

    def raise_err(_):
        raise RuntimeError("boom")

    monkeypatch.setattr(reward, "remove_boxed", raise_err)
    score, reason = reward.compute_score(tokenizer, solution, "42")
    assert score == 0
    assert "find box error" in reason


def test_compute_score_missing_assistant_response_returns_zero():
    tokenizer = FakeTokenizer()
    score, reason = reward.compute_score(tokenizer, "no assistant marker", "42")
    assert score == 0
    assert reason == "missing assistant response"
