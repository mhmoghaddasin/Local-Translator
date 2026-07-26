import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


class Settings:
    # LM Studio exposes an OpenAI-compatible server, default port 1234.
    # Change LMSTUDIO_BASE_URL in .env if your instance runs elsewhere
    # (e.g. a different machine on your LAN: http://192.168.1.50:1234/v1)
    lmstudio_base_url: str = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")

    # LM Studio's local server doesn't require a real key, but the OpenAI
    # SDK insists on a non-empty string being present.
    lmstudio_api_key: str = os.getenv("LMSTUDIO_API_KEY", "lm-studio")

    # Exact model identifiers as they appear in LM Studio's "My Models" /
    # server tab. These must match exactly or LM Studio will 404/500.
    model_qwen3_8b: str = os.getenv("MODEL_QWEN3_8B", "qwen/qwen3-8b")
    model_qwen35_9b: str = os.getenv("MODEL_QWEN35_9B", "qwen3.5-9b")

    # Which model to use when the client doesn't specify one explicitly
    default_model_key: str = os.getenv("DEFAULT_MODEL_KEY", "qwen3-8b")

    request_timeout_seconds: float = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "120"))

    # Chunking for large input text. Text longer than chunk_max_characters is
    # split into whole-sentence chunks (each up to this many characters) and
    # translated chunk-by-chunk, since a single request could otherwise
    # exceed the local model's context window. chunk_overlap_characters of
    # trailing text from each chunk is carried into the next as untranslated
    # reference context, to keep terminology/tone/pronouns consistent across
    # chunk boundaries.
    #
    # NOTE ON DEFAULTS: this default is deliberately conservative. Latin
    # scripts (English, French, ...) tokenize at roughly 3-4 characters per
    # token, but non-Latin scripts (Persian, Arabic, Chinese, etc.) can be
    # far less efficient on some tokenizers — as low as ~1 character per
    # token or worse. Combined with this app's system prompt (~3000
    # characters / ~750 tokens of fixed overhead on every request), a chunk
    # size tuned for English can overflow a model loaded with a small
    # context window (LM Studio's default is often 4096) once you translate
    # Persian/Arabic/Chinese text. If you've configured a larger context
    # length for your model in LM Studio (recommended — e.g. 8192+), you can
    # safely raise CHUNK_MAX_CHARACTERS for fewer, faster chunks.
    chunk_max_characters: int = int(os.getenv("CHUNK_MAX_CHARACTERS", "1200"))
    chunk_overlap_characters: int = int(os.getenv("CHUNK_OVERLAP_CHARACTERS", "120"))

    @property
    def model_map(self) -> dict[str, str]:
        """Maps a short, API-facing key to the exact LM Studio model id."""
        return {
            "qwen3-8b": self.model_qwen3_8b,
            "qwen3.5-9b": self.model_qwen35_9b,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
