import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "quality", Path(__file__).parents[1]/"scripts/teacher_reasoning_quality.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)


def response(counts):
    return dict(choices=[dict(index=i, finish_reason="stop",
        message=dict(content='{"arm":{}}', reasoning=str(n)+'.')) for i, n in enumerate(counts)],
        usage=dict(completion_tokens_details=dict(reasoning_tokens=sum(counts))))


def test_valid_json_and_stop_do_not_override_exhausted_thinking():
    result = quality.reasoning_quality(response([5999, 5999]),
        dict(n=2, thinking_token_budget=6000), lambda text: int(text.rstrip('.')))
    assert not result["eligible"]
    assert all("reasoning_near_budget" in r["flags"] for r in result["choices"])


def test_one_capped_sample_quarantines_the_pair():
    result = quality.reasoning_quality(response([5999, 1200]),
        dict(n=2, thinking_token_budget=6000), lambda text: int(text.rstrip('.')))
    assert not result["eligible"]
    assert result["choices"][1]["eligible"]
    assert quality.reasoning_quality(response([2100, 1200]),
        dict(n=2, thinking_token_budget=6000),
        lambda text: int(text.rstrip('.')))["eligible"]


def test_missing_telemetry_fails_closed_for_training():
    result = response([1000, 1200])
    del result["usage"]
    assert not quality.reasoning_quality(result, dict(n=2, thinking_token_budget=6000),
                                         lambda text: int(text.rstrip('.')))["eligible"]


def test_unpunctuated_prose_is_a_review_warning_without_exhaustion_evidence():
    result = response([1000])
    result['choices'][0]['message']['reasoning'] = 'The object appears to be behind the'
    verdict = quality.reasoning_quality(result, dict(n=1, thinking_token_budget=6000),
                                        lambda _: 1000)
    assert verdict['eligible']
    assert 'possible_mid_sentence_cutoff_review' in verdict['choices'][0]['warnings']


@pytest.mark.parametrize("tail", [
    'Action: x: -1, y: 0, z: -14, roll: 0, pitch: 0, yaw: 0, gripper: 0',
    'Let me do: x: +10, y: -8, z: 0, roll: 0, pitch: 0, yaw: 0, gripper: 0',
    'Action: x: +3, y: -10, z: 0, roll: 0, pitch: 0, yaw: 0, gripper: 0',
    'Move: x: -2, y: -12, z: 0, gripper: 0',
])
def test_complete_numeric_action_list_is_not_mid_sentence_prose(tail):
    result = response([1899])
    result['choices'][0]['message']['reasoning'] = 'Let me descend.\n' + tail + '\n'
    verdict = quality.reasoning_quality(result, dict(n=1, thinking_token_budget=6000),
                                        lambda _: 1899)
    assert verdict['eligible']


def test_larger_budget_still_rejects_forced_thinking_stop():
    verdict = quality.reasoning_quality(response([7999, 7000]),
        dict(n=2, thinking_token_budget=8000), lambda text: int(text.rstrip('.')))
    assert not verdict['eligible']
    assert verdict['choices'][1]['eligible']


def instruct_pair():
    action = ('```json\n{"arm":{"x":0,"y":0,"z":-2,"roll":0,"pitch":0,"yaw":0},'
              '"gripper":{"width":0}}\n```')
    return dict(model="qwen-instruct", choices=[
        dict(index=i, finish_reason="stop", message=dict(content=action)) for i in range(2)
    ])


def instruct_quality(body, **request_changes):
    request = dict(model="qwen-instruct", n=2, max_tokens=512)
    request.update(request_changes)
    return quality.completion_quality(body, request,
        lambda _: pytest.fail("Non-thinking profile must not count fake reasoning"),
        profile="qwen3_vl_instruct")


def test_nonthinking_qwen_accepts_normal_content_without_reasoning_telemetry():
    verdict = instruct_quality(instruct_pair())
    assert verdict["eligible"]
    assert [row["retokenized_reasoning_tokens"] for row in verdict["choices"]] == [0, 0]
    assert verdict["profile"] == "qwen3_vl_instruct"


def test_qwen_quality_does_not_relax_default_pear_budget_guards():
    body = instruct_pair()
    verdict = quality.completion_quality(body, dict(n=2, thinking_token_budget=6000), lambda _: 0)
    assert not verdict["eligible"]
    assert "missing_reasoning_token_telemetry" in verdict["flags"]
    assert all("missing_or_conflicting_reasoning" in row["flags"] for row in verdict["choices"])
    capped = quality.completion_quality(response([5999, 5999]),
        dict(n=2, thinking_token_budget=6000), lambda text: int(text.rstrip('.')))
    assert not capped["eligible"]
    assert "aggregate_reasoning_near_budget" in capped["flags"]


@pytest.mark.parametrize("change", [
    dict(finish_reason="length"), dict(finish_reason="content_filter"),
    dict(message=dict(content="")), dict(message=dict(content=None)),
    dict(message=dict(content="```json\n{}\n```", reasoning="a hidden thought")),
    dict(message=dict(content="```json\n{}\n```", reasoning_content="legacy thought")),
    dict(message=dict(content="<think>clipped</think>\n```json\n{}\n```")),
])
def test_one_bad_instruct_sample_rejects_the_entire_pair(change):
    body = instruct_pair()
    body["choices"][0].update(change)
    verdict = instruct_quality(body)
    assert not verdict["eligible"]
    assert verdict["choices"][1]["eligible"]


@pytest.mark.parametrize("changes", [
    dict(thinking_token_budget=6000),
    dict(chat_template_kwargs=dict(reasoning_effort="medium")),
    dict(reasoning_effort="medium"),
    dict(chat_template_kwargs={}),
])
def test_qwen_cannot_silently_use_pear_thinking_settings(changes):
    verdict = instruct_quality(instruct_pair(), **changes)
    assert not verdict["eligible"]
    assert "unexpected_reasoning_parameters" in verdict["flags"]


@pytest.mark.parametrize("choices", [[], None, {}, instruct_pair()["choices"][:1]])
def test_missing_or_wrong_instruct_sample_count_is_rejected(choices):
    verdict = instruct_quality(dict(model="qwen-instruct", choices=choices))
    assert not verdict["eligible"] and "wrong_choice_count" in verdict["flags"]


@pytest.mark.parametrize("indexes", [[0, 0], [1, 0], [1, 2], [None, 1]])
def test_cached_qwen_pairs_must_keep_exact_sample_indexes(indexes):
    body = instruct_pair()
    for choice, index in zip(body["choices"], indexes, strict=True):
        choice["index"] = index
    assert not instruct_quality(body)["eligible"]


def test_cached_qwen_response_must_match_requested_model():
    body = instruct_pair()
    body["model"] = "another-teacher"
    assert not instruct_quality(body)["eligible"]


@pytest.mark.parametrize("malformed", [None, "wrong type", [], dict(index=0, message=None)])
def test_malformed_instruct_choice_is_ineligible_without_crashing(malformed):
    body = instruct_pair()
    body["choices"][0] = malformed
    assert not instruct_quality(body)["eligible"]


def test_unknown_completion_profile_fails_closed():
    with pytest.raises(ValueError, match="Unknown teacher completion profile"):
        quality.completion_quality(instruct_pair(), dict(n=2), lambda _: 0, profile="typo")
