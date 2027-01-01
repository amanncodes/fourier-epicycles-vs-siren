"""Web demo:  uvicorn web.server:app   then open http://127.0.0.1:8000"""
import os
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import sketch, text
from src.contour import load_outline

HERE = Path(__file__).resolve().parent
PRESETS = ("heart", "star", "fish", "cat", "moon")
torch.set_num_threads(1)
app = FastAPI(title="Fourier epicycles vs SIREN")
busy = threading.Lock()  # one training run at a time


class Request(BaseModel):
    preset: str | None = None
    stroke: list[tuple[float, float]] | None = Field(None, max_length=4000)
    prompt: str | None = Field(None, min_length=1, max_length=80)


def fit(points, steps=2000, frames=50):
    epi = sketch.Epicycles(points)
    net = sketch.LiveSiren(points, steps=steps)
    snapshots = []
    for _ in range(frames):
        net.step(steps // frames)
        snapshots.append({"step": net.done, "error": net.error(), "curve": net.curve().round(4).tolist()})
    return {
        "outline": points.round(4).tolist(),
        "circles": [[int(f), float(c.real), float(c.imag)] for f, c in zip(epi.freqs[:100], epi.coeffs[:100])],
        "snapshots": snapshots,
        "budget": sketch.BUDGET,
    }


def outline_for(req: Request):
    if req.preset:
        if req.preset not in PRESETS:
            raise HTTPException(404, "No such preset.")
        return load_outline(HERE / "presets" / f"{req.preset}.svg", sketch.N)
    if req.stroke:
        try:
            return sketch.prepare(req.stroke)
        except ValueError as error:
            raise HTTPException(422, str(error))
    if req.prompt:
        if not os.environ.get("GEMINI_API_KEY"):
            raise HTTPException(503, "Set GEMINI_API_KEY and restart the server to use prompts.")
        try:
            svg = text.generate(req.prompt)
        except Exception as error:
            print(f"Gemini failed: {error}")
            raise HTTPException(502, "Gemini gave no usable outline. Try a simpler subject, or wait a minute.")
        path = HERE / "last_prompt.svg"
        path.write_text(svg, encoding="utf-8")
        return load_outline(path, sketch.N)
    raise HTTPException(422, "Pick a preset, draw a shape or type a prompt.")


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


@app.post("/api/fit")
def api_fit(req: Request):
    if not busy.acquire(blocking=False):
        raise HTTPException(429, "Still working on the last shape. Try again in a few seconds.")
    try:
        return fit(outline_for(req))
    finally:
        busy.release()
