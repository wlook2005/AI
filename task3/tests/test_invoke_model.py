"""Unit tests for task3_invoke_model.predict_by_Langchain.

The real model is never contacted: a fake ``Runnable`` is injected via the
``model`` argument so the LangChain pipe (prompt | model | parser) executes
end to end without any network access.
"""
import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda

import task3_invoke_model


def fake_model(response_content, recorder=None):
    """Build a fake chat-model Runnable that returns a fixed AIMessage.

    If ``recorder`` (a list) is given, the received ``ChatPromptValue`` is
    appended to it so tests can assert what the prompt looked like.
    """

    def _invoke(prompt_value):
        if recorder is not None:
            recorder.append(prompt_value)
        return AIMessage(content=response_content)

    return RunnableLambda(_invoke)


def test_returns_translated_symptom_string():
    model = fake_model('{"symptom": "{\'\u5496\u55fd\': \'1\'}"}')
    result = task3_invoke_model.predict_by_Langchain(user_input="\u533b\u751f:\u54b3\u55fd", model=model)
    assert result == "{'\u5496\u55fd': '\u6709\u6b64\u75c7\u72b6'}"


def test_translates_all_digit_labels():
    # 0 -> \u65e0\u6b64\u75c7\u72b6, 1 -> \u6709\u6b64\u75c7\u72b6, 2 -> \u65e0\u6cd5\u786e\u5b9a
    model = fake_model('{"symptom": "{\'a\': \'0\', \'b\': \'1\', \'c\': \'2\'}"}')
    result = task3_invoke_model.predict_by_Langchain(user_input="x", model=model)
    assert result == "{'a': '\u65e0\u6b64\u75c7\u72b6', 'b': '\u6709\u6b64\u75c7\u72b6', 'c': '\u65e0\u6cd5\u786e\u5b9a'}"


def test_empty_symptom_mapping():
    model = fake_model('{"symptom": "{}"}')
    result = task3_invoke_model.predict_by_Langchain(user_input="x", model=model)
    assert result == "{}"


def test_prompt_contains_system_role_and_user_input():
    recorder = []
    model = fake_model('{"symptom": "{}"}', recorder=recorder)
    task3_invoke_model.predict_by_Langchain(user_input="\u55d3\u5b50\u7ea2\u6709\u70b9\u54b3\u55fd", model=model)

    assert len(recorder) == 1
    prompt_value = recorder[0]
    assert isinstance(prompt_value, ChatPromptValue)
    messages = prompt_value.to_messages()
    # System prompt first, user text last.
    assert messages[0].type == "system"
    assert "\u75c7\u72b6\u8bc6\u522b" in messages[0].content
    assert messages[-1].type == "human"
    assert messages[-1].content == "\u55d3\u5b50\u7ea2\u6709\u70b9\u54b3\u55fd"


def test_invalid_json_raises():
    model = fake_model("not-json-at-all")
    with pytest.raises(json.JSONDecodeError):
        task3_invoke_model.predict_by_Langchain(user_input="x", model=model)


def test_missing_symptom_key_raises_key_error():
    model = fake_model('{"other": "value"}')
    with pytest.raises(KeyError):
        task3_invoke_model.predict_by_Langchain(user_input="x", model=model)


def test_module_level_model_is_configured():
    # Sanity check on the default client configuration used when no model is
    # explicitly passed.
    assert task3_invoke_model.base_url.endswith("/v1")
    assert task3_invoke_model.model.model_name == "Qwen2.5-0.5B-Instruct"
