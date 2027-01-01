"""Web demo:  uvicorn web.server:app   then open http://127.0.0.1:8000"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as Slow
from pathlib import Path

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import sketch, text
from src.contour import load_outline

HERE = Path(__file__).resolve().parent
PRESETS = ("heart", "star", "fish", "cat", "moon")
torch.set_num_threads(1)
pool = ThreadPoolExecutor(4)
app = FastAPI(title="Fourier circles vs neural network")
app.mount("/presets", StaticFiles(directory=HERE / "presets"))
health = {"at": 0.0}


class Request(BaseModel):
    preset: str | None = None
    stroke: list[tuple[float, float]] | None = Field(None, max_length=4000)
    prompt: str | None = Field(None, min_length=1, max_length=80)


def clean(error) -> str:
    message = f"{type(error).__name__}: {error}"
    key = os.environ.get("GEMINI_API_KEY")
    return (message.replace(key, "***") if key else message)[:300]


@app.get("/api/health")
def api_health():
    """Looks up the model, which checks key and connection without generating."""
    if time.time() - health["at"] > 60:
        try:
            if not os.environ.get("GEMINI_API_KEY"):
                raise RuntimeError("GEMINI_API_KEY is not set")
            from google import genai
            with genai.Client() as client:
                client.models.get(model=text.MODEL)
            health.update(ok=True, detail=f"{text.MODEL} reachable")
        except Exception as error:
            health.update(ok=False, detail=clean(error))
        health["at"] = time.time()
    return {"ok": health["ok"], "detail": health["detail"]}


def gemini(subject):
    """Yields log messages, then returns the outline."""
    problem = ""
    for attempt in range(1, 4):
        yield {"log": f"Attempt {attempt}/3: sending “{subject}” to {text.MODEL}"}
        note = f"\nYour last answer was rejected: {problem}." if problem else ""
        job, start = pool.submit(text.ask_gemini, f"Subject: {subject}{note}"), time.time()
        while True:
            try:
                reply = job.result(timeout=3)
                break
            except Slow:
                yield {"log": f"Still waiting for Gemini ({time.time() - start:.0f}s)"}
        yield {"log": f"Reply received: {len(reply)} characters. Checking the outline"}
        try:
            svg = text.to_svg(text.extract_path(reply))
            text.check_outline(svg)
        except ValueError as error:
            problem = str(error)
            yield {"log": f"Rejected: {problem}"}
            continue
        path = HERE / "last_prompt.svg"
        path.write_text(svg, encoding="utf-8")
        return load_outline(path, sketch.N)
    raise ValueError("Gemini sent 3 unusable outlines. Nothing else will run; try a simpler subject.")


def run(req: Request):
    try:
        if req.prompt:
            points = yield from gemini(req.prompt)
        elif req.stroke:
            yield {"log": f"Reading your drawing ({len(req.stroke)} points)"}
            points = sketch.prepare(req.stroke)
        elif req.preset in PRESETS:
            yield {"log": f"Loading preset: {req.preset}"}
            points = load_outline(HERE / "presets" / f"{req.preset}.svg", sketch.N)
        else:
            raise ValueError("Pick a preset, draw a shape or type a prompt.")
        yield {"log": "Fourier transform: computing circles"}
        epi = sketch.Epicycles(points)
        net = sketch.LiveSiren(points, steps=2000)
        yield {"log": f"Training the neural network ({sketch.BUDGET} numbers, 2000 steps)"}
        snapshots = []
        for i in range(1, 51):
            net.step(40)
            snapshots.append({"step": net.done, "error": net.error(), "curve": net.curve().round(4).tolist()})
            if i % 10 == 0:
                yield {"log": f"Step {net.done}/2000, error {snapshots[-1]['error']:.4f}"}
        yield {"log": "Ready. Drawing now"}
        yield {"result": {
            "outline": points.round(4).tolist(), "budget": sketch.BUDGET, "snapshots": snapshots,
            "circles": [[int(f), float(c.real), float(c.imag)] for f, c in zip(epi.freqs[:100], epi.coeffs[:100])]}}
    except ValueError as error:
        yield {"error": str(error)}
    except Exception as error:
        if req.prompt:
            health.update(at=time.time(), ok=False, detail=clean(error))
        yield {"error": clean(error)}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


@app.post("/api/fit")
def api_fit(req: Request):
    return StreamingResponse((json.dumps(m) + "\n" for m in run(req)), media_type="application/x-ndjson")
