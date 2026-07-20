import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.routers import translate

logging.basicConfig(level=logging.INFO)

settings = get_settings()

app = FastAPI(
    title="Local LLM Translator",
    description="Translation API powered by a local LM Studio model (Qwen3-8B / Qwen3.5-9B).",
    version="1.0.0",
)

# Loosen for local dev; tighten before exposing this beyond localhost.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(translate.router)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "lmstudio_base_url": settings.lmstudio_base_url,
        "models": settings.model_map,
    }


# Serves static/index.html at "/" so you can test the API from a browser
# without any separate frontend tooling. Mounted last so it doesn't shadow
# the API routes registered above.
app.mount("/", StaticFiles(directory="static", html=True), name="static")

