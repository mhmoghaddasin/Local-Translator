import asyncio
import json
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app import llm_client
from app.config import get_settings
from app.languages import LANGUAGES
from app.schemas import (
    BatchTranslateItemResult,
    BatchTranslateRequest,
    BatchTranslateResponse,
    TranslateRequest,
    TranslateResponse,
)

router = APIRouter(prefix="/api", tags=["translate"])
settings = get_settings()
logger = logging.getLogger("translator.router")

# LM Studio runs one model at a time on typical single-GPU setups, so batch
# requests are processed with limited concurrency to avoid flooding it.
BATCH_CONCURRENCY = 3


@router.get("/models")
async def list_models():
    """Returns the model keys this API accepts, mapped to LM Studio model ids."""
    return {
        "available_models": settings.model_map,
        "default_model": settings.default_model_key,
    }


@router.get("/languages")
async def list_languages():
    """Returns the language list used to populate the UI dropdowns. The
    `name` field is what should be sent as target_language/source_language
    in translate requests — these are plain English names the LLM reliably
    recognizes, not raw ISO codes."""
    return {"languages": LANGUAGES}


@router.post("/translate", response_model=TranslateResponse)
async def translate(request: TranslateRequest) -> TranslateResponse:
    try:
        result = await llm_client.translate_text(
            text=request.text,
            target_language=request.target_language,
            source_language=request.source_language,
            model_key=request.model,
            temperature=request.temperature,
        )
    except ConnectionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not result["translated_text"]:
        raise HTTPException(
            status_code=502,
            detail="Model returned an empty translation. Try again or switch models.",
        )

    return TranslateResponse(
        translated_text=result["translated_text"],
        detected_source_language=result.get("detected_source_language"),
        model_used=result["model_used"],
        target_language=request.target_language,
        chunked=result.get("chunked", False),
        chunk_count=result.get("chunk_count", 1),
    )


@router.post("/translate/stream")
async def translate_stream(request: TranslateRequest):
    """Server-Sent Events endpoint. Emits {"delta": "..."} chunks as they
    arrive from LM Studio, then a final {"done": true} event."""

    async def event_generator():
        try:
            async for chunk in llm_client.stream_translate_text(
                text=request.text,
                target_language=request.target_language,
                source_language=request.source_language,
                model_key=request.model,
                temperature=request.temperature,
            ):
                yield f"data: {json.dumps({'delta': chunk})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except (ConnectionError, RuntimeError, ValueError) as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/translate/batch", response_model=BatchTranslateResponse)
async def translate_batch(request: BatchTranslateRequest) -> BatchTranslateResponse:
    semaphore = asyncio.Semaphore(BATCH_CONCURRENCY)
    model_id = settings.model_map.get(request.model or settings.default_model_key, "")

    async def translate_one(text: str) -> BatchTranslateItemResult:
        async with semaphore:
            try:
                result = await llm_client.translate_text(
                    text=text,
                    target_language=request.target_language,
                    source_language=request.source_language,
                    model_key=request.model,
                    temperature=request.temperature,
                )
                return BatchTranslateItemResult(
                    source_text=text,
                    translated_text=result["translated_text"],
                    detected_source_language=result.get("detected_source_language"),
                    chunked=result.get("chunked", False),
                    chunk_count=result.get("chunk_count", 1),
                )
            except (ConnectionError, RuntimeError, ValueError) as exc:
                logger.warning("Batch item failed: %s", exc)
                return BatchTranslateItemResult(source_text=text, error=str(exc))

    results = await asyncio.gather(*(translate_one(t) for t in request.texts))

    return BatchTranslateResponse(
        results=list(results),
        model_used=model_id,
        target_language=request.target_language,
    )
