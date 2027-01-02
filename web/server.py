"""Web demo:  uvicorn web.server:app   then open http://127.0.0.1:8000"""
import json
import os
import tempfile
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as Slow
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi import Request as Http
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import outline, text
from src.contour import load_outline
from web.tiny_siren import BUDGET, TinySiren

HERE = Path(__file__).resolve().parent
PRESETS = ("heart", "star", "fish", "cat", "moon")
pool = ThreadPoolExecutor(4)
app = FastAPI(title="Fourier circles vs neural network")
app.mount("/presets", StaticFiles(directory=HERE / "presets"))
app.mount("/static", StaticFiles(directory=HERE / "static"))
health = {"at": 0.0}
STEPS = int(os.environ.get("TRAIN_STEPS", "2000"))
training = threading.Semaphore(1)  # keeps memory low on small servers
hits = defaultdict(deque)


def allow(key: str, limit: int, seconds: int):
    """Sliding-window rate limit, held in memory."""
    now, q = time.time(), hits[key]
    while q and q[0] <= now - seconds:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(429, f"Limit reached. Try again in {int(q[0] + seconds - now) + 1}s.")
    q.append(now)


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
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt.svg"
            path.write_text(svg, encoding="utf-8")
            return load_outline(path, outline.N)
    raise ValueError("Gemini sent 3 unusable outlines. Nothing else will run; try a simpler subject.")


def run(req: Request):
    try:
        saved = HERE / "precomputed" / f"{req.preset}.json"
        if req.preset in PRESETS and saved.exists() and not (req.prompt or req.stroke):
            yield {"log": f"Loading saved result for preset: {req.preset}"}
            yield {"result": json.loads(saved.read_text())}
            return
        if req.prompt:
            points = yield from gemini(req.prompt)
        elif req.stroke:
            yield {"log": f"Reading your drawing ({len(req.stroke)} points)"}
            points = outline.prepare(req.stroke)
        elif req.preset in PRESETS:
            yield {"log": f"Loading preset: {req.preset}"}
            points = load_outline(HERE / "presets" / f"{req.preset}.svg", outline.N)
        else:
            raise ValueError("Pick a preset, draw a shape or type a prompt.")
        yield {"log": "Fourier transform: computing circles"}
        epi = outline.Epicycles(points)
        yield {"log": "Waiting for a free training slot"}
        with training:
            net = TinySiren(points, steps=STEPS)
            yield {"log": f"Training the neural network ({BUDGET} numbers, {STEPS} steps)"}
            snapshots = []
            for i in range(1, 51):
                net.step(STEPS // 50)
                snapshots.append({"step": net.done, "error": net.error(), "curve": net.curve().round(4).tolist()})
                if i % 10 == 0:
                    yield {"log": f"Step {net.done}/{STEPS}, error {snapshots[-1]['error']:.4f}"}
        yield {"log": "Ready. Drawing now"}
        yield {"result": {
            "outline": points.round(4).tolist(), "budget": BUDGET, "snapshots": snapshots,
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
def api_fit(req: Request, http: Http):
    ip = http.headers.get("x-forwarded-for", http.client.host).split(",")[0].strip()
    allow(f"fit:{ip}", 20, 60)
    if req.prompt:
        allow(f"gemini:{ip}", 5, 600)
        allow("gemini:all", int(os.environ.get("DAILY_PROMPTS", "100")), 86400)
    return StreamingResponse((json.dumps(m) + "\n" for m in run(req)), media_type="application/x-ndjson")
