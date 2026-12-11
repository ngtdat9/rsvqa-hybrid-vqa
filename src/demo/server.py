"""The Week 7 demo as a small local web app: a FastAPI server over ``predict.py`` and a static page.

    python -m src.demo.server [--config configs/hr_config.yaml] [--bundle DIR] [--index DIR] [--no-llm] [--port 7860]
                              [--host 127.0.0.1]

Serves http://127.0.0.1:7860 to this machine only (the Hugging Face Space passes --host 0.0.0.0). The page (``src/demo/static/``) is plain HTML, CSS
and JavaScript with no build step. Showcase questions come precomputed from the bundle; other questions
run live here (about 5 s on an M1). With GROQ_API_KEY set, live questions get the LLM's neighbour
paragraph and free-form questions can be mapped; without it, both fall back as the page says.
"""
from __future__ import annotations

import argparse
import base64
import io
import threading
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from src.demo.predict import Demo, DemoAnswer, heatmap_overlay
from src.demo.rewrite import map_question

STATIC = Path(__file__).parent / "static"
STATIC_FILES = {"app.css": "text/css", "app.js": "text/javascript"}
KEY_RESULTS = [
    {"value": "90.2%", "label": "test accuracy"},
    {"value": "76.9%", "label": "Philadelphia, unseen city"},
    {"value": "+40.8 pts", "label": "above zero-shot CLIP"},
    {"value": "2.4–4×", "label": "more often wrong when warned"},
]


class AskRequest(BaseModel):
    row: int


class InterpretRequest(BaseModel):
    img_id: int
    text: str


def png_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def answer_json(demo: Demo, answer: DemoAnswer) -> dict[str, Any]:
    """Everything the page shows for one answer. Text stays text: the page never inserts it as HTML."""
    overlay = heatmap_overlay(demo.tile(answer.img_id), answer.occlusion, demo.config["demo_heatmap_alpha"])
    return {
        "img_id": answer.img_id, "split": answer.split, "question": answer.question, "qtype": answer.qtype,
        "answer": answer.answer, "confidence": answer.confidence,
        "warning": answer.warning, "strip": answer.strip, "agree": answer.agree,
        "count_range": list(answer.count_range) if answer.count_range else None,
        "min_agree": demo.config["rag_warning_min_agree"],
        "parts": [{"who": who, "text": text} for who, text in answer.parts],
        "neighbours": [{"rank": n.rank, "img_id": n.img_id, "question": n.question, "answer": n.answer,
                        "agrees": n.answer == answer.answer, "has_thumb": n.thumb is not None}
                       for n in answer.neighbours],
        "precomputed": answer.precomputed, "seconds": answer.seconds,
        "occlusion_image": png_data_url(overlay),
    }


def create_app(demo: Demo) -> FastAPI:
    app = FastAPI(title="Aerial VQA demo", docs_url=None, redoc_url=None, openapi_url=None)
    tiles = demo.tiles()  # computed once: it reads every tile to find no-data strips
    tile_ids = {t["img_id"] for t in tiles}
    lock = threading.Lock()  # one model, one question at a time

    def known_tile(img_id: int) -> None:
        if img_id not in tile_ids:
            raise HTTPException(404, "not a demo tile")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/static/{name}")
    def static(name: str) -> FileResponse:
        if name not in STATIC_FILES:
            raise HTTPException(404)
        return FileResponse(STATIC / name, media_type=STATIC_FILES[name])

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {"llm": demo.client is not None, "key_results": KEY_RESULTS,
                "splits": sorted({t["split"] for t in tiles}, key=["test", "test_phili"].index)}

    @app.get("/api/tiles")
    def list_tiles() -> list[dict[str, Any]]:
        return [{"img_id": t["img_id"], "split": t["split"], "strip": t["strip"]} for t in tiles]

    @app.get("/api/tiles/{img_id}/questions")
    def questions(img_id: int) -> list[dict[str, Any]]:
        known_tile(img_id)
        return demo.questions(img_id)

    @app.get("/api/images/tile/{img_id}")
    def tile_image(img_id: int) -> FileResponse:
        known_tile(img_id)
        return FileResponse(demo.bundle_dir / "tiles" / f"{img_id}.png", media_type="image/png")

    @app.get("/api/images/thumb/{img_id}")
    def thumb_image(img_id: int) -> FileResponse:
        path = demo.thumb(img_id)
        if path is None:
            raise HTTPException(404, "no thumbnail")
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/api/ask")
    def ask(request: AskRequest) -> dict[str, Any]:
        if not 0 <= request.row < len(demo.records):
            raise HTTPException(404, "no such question")
        with lock:
            answer = demo.ask(request.row)
        return answer_json(demo, answer)

    @app.post("/api/interpret")
    def interpret(request: InterpretRequest) -> dict[str, Any]:
        known_tile(request.img_id)
        mapping = map_question(request.text, demo.questions(request.img_id), demo.client,
                               demo.config["demo_rewrite_max_chars"])
        return {"row": mapping.row, "question": mapping.question, "how": mapping.how, "detail": mapping.detail}

    return app


def _main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/hr_config.yaml"))
    parser.add_argument("--bundle", type=Path, help="default: the config's demo_bundle_dir")
    parser.add_argument("--index", type=Path, help="default: the config's demo_index_dir")
    parser.add_argument("--no-llm", action="store_true", help="template paragraphs, exact free-form matches only")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container (Hugging Face Space)")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    demo = Demo(args.bundle or Path(config["demo_bundle_dir"]), args.index or Path(config["demo_index_dir"]),
                config, use_llm=not args.no_llm)
    print(f"Loaded {len(demo.tiles())} tiles on {demo.device.type}; LLM: {'on' if demo.client else 'off (template)'}")
    print(f"Open http://127.0.0.1:{args.port}")
    uvicorn.run(create_app(demo), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    _main()
