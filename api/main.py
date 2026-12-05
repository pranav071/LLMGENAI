"""ModelLens AI backend. Run:  uvicorn api.main:app --reload   (OpenAPI docs at /docs)."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.routes import data, pipeline
from api.state import state
from modellens import __version__

app = FastAPI(
    title="ModelLens AI API",
    version=__version__,
    description="Task-aware, evidence-grounded AI model recommendation. In demo mode every model, "
                "source and label is SYNTHETIC.",
)
app.include_router(data.router)
app.include_router(pipeline.router)


@app.exception_handler(FileNotFoundError)
async def _missing(_: Request, exc: FileNotFoundError):
    return JSONResponse(status_code=503, content={"detail": f"data not available: {exc}"})


__all__ = ["app", "state"]
