import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app import api  # noqa: E402
from concrete_strength.registry import load_bundle  # noqa: E402

from .test_training import UCI_MIX  # noqa: E402


@pytest.fixture
def client(uci_bundle, models_dir, monkeypatch):
    def from_test_models(dataset):
        return load_bundle(dataset, models_dir)

    monkeypatch.setattr(api, "_bundle", from_test_models)
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_model_card(client):
    card = client.get("/models/uci").json()
    assert [f["name"] for f in card["features"]] == list(UCI_MIX)


def test_predict(client, uci_bundle):
    response = client.post("/predict/uci", json={"instances": [UCI_MIX, UCI_MIX]})
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 2
    expected = uci_bundle.predict([UCI_MIX]).prediction[0]
    assert body["predictions"][0]["strength_mpa"] == pytest.approx(expected)


def test_predict_rejects_bad_input(client):
    assert client.post("/predict/uci", json={"instances": [{"cement": 300}]}).status_code == 422
    assert client.post("/predict/uci", json={"instances": []}).status_code == 422
    assert client.post("/predict/mars", json={"instances": [UCI_MIX]}).status_code == 404


def test_untrained_model_returns_503(client):
    # Only the UCI model was trained into the test models directory.
    assert client.post("/predict/uhpc", json={"instances": [{}]}).status_code == 503
