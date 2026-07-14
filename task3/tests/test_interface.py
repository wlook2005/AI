"""Unit tests for the Flask endpoint in task3_interface.

``predict_by_Langchain`` is patched so the route is exercised without touching
the model or the network.
"""
from unittest import mock

import pytest

import task3_interface


@pytest.fixture
def client():
    # TESTING left False so the app converts unhandled exceptions into 500
    # responses (production behaviour) instead of re-raising them.
    return task3_interface.app.test_client()


def test_get_symptom_returns_prediction(client):
    with mock.patch.object(
        task3_interface, "predict_by_Langchain", return_value="{'\u54b3\u55fd': '1'}"
    ) as predict:
        resp = client.post("/get_symptom", json={"user_input": "\u533b\u751f:\u6709\u70b9\u54b3\u55fd"})

    assert resp.status_code == 200
    assert resp.get_json() == {"symptom": "{'\u54b3\u55fd': '1'}"}
    predict.assert_called_once_with(user_input="\u533b\u751f:\u6709\u70b9\u54b3\u55fd")


def test_get_symptom_missing_user_input_raises_key_error(client):
    # The handler indexes data['user_input']; a missing key surfaces as a 500.
    with mock.patch.object(task3_interface, "predict_by_Langchain") as predict:
        resp = client.post("/get_symptom", json={"wrong_key": "x"})

    assert resp.status_code == 500
    predict.assert_not_called()


def test_get_symptom_rejects_get_method(client):
    resp = client.get("/get_symptom")
    assert resp.status_code == 405


def test_app_run_not_invoked_on_import():
    # Importing the module must not start the server (guarded by __main__).
    assert task3_interface.__name__ == "task3_interface"
    assert callable(task3_interface.get_dialogue_label)
