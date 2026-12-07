import pytest
from fastapi.testclient import TestClient

from saeatlas.api import create_app
from saeatlas.cli import main as cli_main


def make_atlas():
    feats = []
    for i, (dens, tokn) in enumerate([(0.2, " the"), (0.0, " dead"), (0.01, " Paris"), (0.05, " 1990")]):
        feats.append(
            {
                "id": i,
                "density": dens,
                "max_act": 10.0 - i,
                "token_concentration": i / 4,
                "top_token": tokn,
                "logits_up": [tokn, " x", " y", " z", " a", " b", " c", " d"],
                "logits_down": [" q"] * 8,
                "examples": [{"max_act": 1.0, "tokens": ["a", tokn], "acts": [0.0, 1.0], "focus": 1}],
            }
        )
    return {"meta": {"model": "gpt2", "layer": 6}, "n_tokens": 1000, "features": feats}


@pytest.fixture()
def client():
    calls = []

    def fake_steer(feature, prompt, alpha, tokens, seed):
        calls.append(alpha)
        return f"<{feature}:{alpha}>"

    c = TestClient(create_app(atlas=make_atlas(), steerer=fake_steer))
    c.calls = calls
    return c


def test_meta(client):
    m = client.get("/api/meta").json()
    assert m["n_features"] == 4 and m["alive"] == 3 and m["n_tokens"] == 1000


def test_list_excludes_dead_and_sorts(client):
    r = client.get("/api/features", params={"sort": "density"}).json()
    assert r["total"] == 3
    assert [f["id"] for f in r["items"]] == [0, 3, 2]
    r = client.get("/api/features", params={"sort": "concentration"}).json()
    assert [f["id"] for f in r["items"]] == [3, 2, 0]


def test_search_and_paging(client):
    r = client.get("/api/features", params={"q": "paris"}).json()
    assert [f["id"] for f in r["items"]] == [2]
    r = client.get("/api/features", params={"limit": 1, "offset": 1}).json()
    assert r["total"] == 3 and len(r["items"]) == 1


def test_bad_params(client):
    assert client.get("/api/features", params={"sort": "nope"}).status_code == 400
    assert client.get("/api/features", params={"limit": 0}).status_code == 422
    assert client.get("/api/features/99").status_code == 404
    assert client.get("/api/features/-1").status_code == 404


def test_feature_detail(client):
    f = client.get("/api/features/2").json()
    assert f["top_token"] == " Paris" and f["examples"][0]["focus"] == 1


def test_steer(client):
    r = client.post("/api/steer", json={"feature": 2, "prompt": "Hi", "alpha": 15}).json()
    assert r["baseline"] == "<2:0.0>" and r["steered"] == "<2:15.0>"
    assert client.post("/api/steer", json={"feature": 9, "prompt": "Hi"}).status_code == 404
    assert client.post("/api/steer", json={"feature": 1, "prompt": ""}).status_code == 422


def test_steer_without_sae_is_503():
    c = TestClient(create_app(atlas=make_atlas(), sae_path="missing.pt"))
    assert c.post("/api/steer", json={"feature": 0, "prompt": "Hi"}).status_code == 503


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Feature Atlas" in r.text


def test_cli_rejects_unknown_command():
    with pytest.raises(SystemExit):
        cli_main(["bogus"])
