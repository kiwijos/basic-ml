"""Main FastAPI application."""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from .api.routers import classification

# Create FastAPI app
app = FastAPI(
    title="ML API",
    description="REST API to demonstrate machine learning models with FastAPI.",
    version="1.0.0",
)

app.include_router(classification.api_router, prefix="/api")

# Root endpoint
@app.get("/")
def read_root() -> dict:
    """Root endpoint with API info."""
    return {
        "title": "ML API",
        "docs": "/docs"
    }


# Serve static frontend
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
