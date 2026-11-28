import numpy as np
import pytest
import torch
from PIL import Image

fastapi = pytest.importorskip("fastapi")  # demo-only dependency (requirements-demo.txt); absent on Colab
from fastapi.testclient import TestClient  # noqa: E402

from src.demo.predict import Demo  # noqa: E402
from src.demo.server import create_app, png_data_url  # noqa: E402
from tests.test_bundle import Echo, demo_settings, exported  # noqa: F401,E402  (fixture)
from tests.test_retrieval_index import rag_config, trained_run  # noqa: F401,E402  (fixture)


@pytest.fixture
def served(exported) -> tuple[TestClient, Demo]:
    bundle, index_dir, settings, _ = exported
    demo = Demo(bundle, index_dir, settings, device=torch.device("cpu"), use_llm=False)
    return TestClient(create_app(demo)), demo


@pytest.fixture
def client(served) -> TestClient:
    return served[0]


def test_page_and_static_files_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "/static/app.js" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").headers["content-type"].startswith("text/css")
    assert client.get("/static/server.py").status_code == 404  # only the page's own files


def test_tiles_questions_and_images(client):
    meta = client.get("/api/meta").json()
    assert meta["llm"] is False and meta["splits"] == ["test", "test_phili"] and len(meta["key_results"]) == 4
    tiles = client.get("/api/tiles").json()
    assert tiles and {t["split"] for t in tiles} == {"test", "test_phili"}
    img_id = tiles[0]["img_id"]
    questions = client.get(f"/api/tiles/{img_id}/questions").json()
    assert questions[0]["showcase"]
    assert client.get(f"/api/images/tile/{img_id}").headers["content-type"] == "image/png"
    assert client.get("/api/tiles/999999/questions").status_code == 404
    assert client.get("/api/images/tile/999999").status_code == 404
    assert client.get("/api/images/thumb/999999").status_code == 404


def test_ask_returns_everything_the_page_shows(served):
    client, demo = served
    tiles = client.get("/api/tiles").json()
    img_id = tiles[0]["img_id"]
    questions = client.get(f"/api/tiles/{img_id}/questions").json()
    showcase, live = [q for q in questions if q["showcase"]][:2]
    del demo.cache[(img_id, live["question"])]  # the fake bundle precomputes every question: force one live
    cached = client.post("/api/ask", json={"row": showcase["row"]}).json()
    assert cached["precomputed"] and cached["occlusion_image"].startswith("data:image/png;base64,")
    assert {p["who"] for p in cached["parts"]} <= {"code", "llm", "template"}
    assert " ".join(p["text"] for p in cached["parts"]) and cached["neighbours"][0]["rank"] == 1
    assert all(n["agrees"] == (n["answer"] == cached["answer"]) for n in cached["neighbours"])
    fresh = client.post("/api/ask", json={"row": live["row"]}).json()
    assert not fresh["precomputed"] and set(fresh["seconds"]) == {"answer and search", "occlusion map", "explanation"}
    assert (fresh["count_range"] is None) == (fresh["qtype"] != "count")
    assert client.post("/api/ask", json={"row": -1}).status_code == 404


def test_interpret_matches_exact_questions_offline(client):
    tiles = client.get("/api/tiles").json()
    img_id = tiles[0]["img_id"]
    question = client.get(f"/api/tiles/{img_id}/questions").json()[1]
    exact = client.post("/api/interpret", json={"img_id": img_id, "text": question["question"].lower()}).json()
    assert (exact["row"], exact["how"]) == (question["row"], "exact")
    free = client.post("/api/interpret", json={"img_id": img_id, "text": "anything green here?"}).json()
    assert free["row"] is None and free["how"] == "unavailable"


def test_png_data_url_round_trips():
    url = png_data_url(Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)))
    assert url.startswith("data:image/png;base64,") and len(url) > 40
