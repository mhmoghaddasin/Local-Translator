from typing import Literal

from pydantic import BaseModel, Field

ModelKey = Literal["qwen3-8b", "qwen3.5-9b"]


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to translate")
    target_language: str = Field(
        ..., min_length=1, description="Destination language, e.g. 'French', 'Persian', 'ja'"
    )
    source_language: str | None = Field(
        default=None,
        description="Optional source language. If omitted, the model auto-detects it.",
    )
    model: ModelKey | None = Field(
        default=None,
        description="Which local model to use. Defaults to the server's configured default.",
    )
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "Where is the nearest train station?",
                "target_language": "German",
                "model": "qwen3-8b",
            }
        }
    }


class TranslateResponse(BaseModel):
    translated_text: str
    detected_source_language: str | None = None
    model_used: str
    target_language: str
    chunked: bool = False
    chunk_count: int = 1


class BatchTranslateRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=50)
    target_language: str = Field(..., min_length=1)
    source_language: str | None = None
    model: ModelKey | None = None
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "texts": ["Good morning", "See you tomorrow", "Thank you very much"],
                "target_language": "Spanish",
                "model": "qwen3-8b",
            }
        }
    }


class BatchTranslateItemResult(BaseModel):
    source_text: str
    translated_text: str | None = None
    detected_source_language: str | None = None
    chunked: bool = False
    chunk_count: int = 1
    error: str | None = None


class BatchTranslateResponse(BaseModel):
    results: list[BatchTranslateItemResult]
    model_used: str
    target_language: str
